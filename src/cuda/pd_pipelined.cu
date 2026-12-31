#include <array>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#ifdef CLUTTER_FILTER_BENCHMARK
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#endif

using data_type = cuDoubleComplex;

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
    }
}

void check(cusolverStatus_t status, const char* operation) {
    if (status != CUSOLVER_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": cuSOLVER status "
                                 + std::to_string(static_cast<int>(status)));
    }
}

std::size_t matrix_bytes(int rows, int cols) {
    if (static_cast<std::size_t>(rows)
        > std::numeric_limits<std::size_t>::max() / sizeof(data_type) / cols) {
        throw std::overflow_error("Complex matrix size exceeds size_t");
    }
    return static_cast<std::size_t>(rows) * cols * sizeof(data_type);
}

// One thread per pixel. D is column-major with leading dimension m.
__global__ void PD_sum(const data_type* D, double* PD, int m, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= m) return;

    double sum = 0.0;
    for (int j = 0; j < k; j++) {
        data_type val = D[static_cast<std::size_t>(j) * m + i];
        sum += (val.x * val.x) + (val.y * val.y);
    }

    PD[i] = sum;
}

}  // namespace

// Serialize calls on each instance and keep its CUDA device current.
class ClutterFilterContext {
    private:
        // Both libraries and PD_sum use this stream.
        cublasHandle_t cublasH = nullptr;
        cusolverDnHandle_t solverH = nullptr;
        cudaStream_t stream = nullptr;
        cudaEvent_t gram_start = nullptr;
        cudaEvent_t gram_end = nullptr;
        cudaEvent_t eigh_end = nullptr;

        struct Slot {
            data_type* host_input = nullptr;
            double* host_output = nullptr;
            int* host_info = nullptr;
            cudaEvent_t input_ready = nullptr;
            cudaEvent_t done = nullptr;
            bool pending = false;
        };

        std::array<Slot, 2> slots;
        cudaStream_t upload_stream = nullptr;
        data_type* d_A_second = nullptr;
        int pipeline_kept = 0;
        int pipeline_noise = 0;
        bool pipeline_ready = false;

        enum class State { empty, ready, processed };
        State state = State::empty;
        int m = 0, n = 0, lda = 0, ldc = 0;

        data_type* d_A = nullptr;
        data_type* d_C = nullptr;
        data_type* d_D = nullptr;
        int d_D_capacity = 0;  // Number of columns currently allocated.
        double* d_PD = nullptr;

        static constexpr cublasFillMode_t uplo = CUBLAS_FILL_MODE_LOWER;
        static constexpr cublasOperation_t transa = CUBLAS_OP_C;
        static constexpr cusolverEigMode_t jobz = CUSOLVER_EIG_MODE_VECTOR;

        double* d_W = nullptr;
        data_type* d_work = nullptr;
        int* d_info = nullptr;
        int lwork = 0;

        void prepare_dimensions(int rows, int cols) {
            if (rows != m || cols != n) {
                destroy();
            }
            if (stream) return;

            const auto a_bytes = matrix_bytes(rows, cols);
            const auto c_bytes = matrix_bytes(cols, cols);
            m = rows;
            n = cols;
            lda = m;
            ldc = n;

            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags");
            check(cudaEventCreate(&gram_start), "cudaEventCreate(gram_start)");
            check(cudaEventCreate(&gram_end), "cudaEventCreate(gram_end)");
            check(cudaEventCreate(&eigh_end), "cudaEventCreate(eigh_end)");
            check(cublasCreate(&cublasH), "cublasCreate");
            check(cusolverDnCreate(&solverH), "cusolverDnCreate");
            check(cublasSetStream(cublasH, stream), "cublasSetStream");
            check(cusolverDnSetStream(solverH, stream), "cusolverDnSetStream");

            check(cudaMalloc(reinterpret_cast<void**>(&d_A), a_bytes), "cudaMalloc(d_A)");
            check(cudaMalloc(reinterpret_cast<void**>(&d_C), c_bytes), "cudaMalloc(d_C)");
            check(cudaMalloc(reinterpret_cast<void**>(&d_PD), m * sizeof(double)),
                  "cudaMalloc(d_PD)");
            check(cudaMalloc(reinterpret_cast<void**>(&d_W), n * sizeof(double)),
                  "cudaMalloc(d_W)");
            check(cudaMalloc(reinterpret_cast<void**>(&d_info), sizeof(int)),
                  "cudaMalloc(d_info)");

            check(cusolverDnZheevd_bufferSize(
                solverH, jobz, uplo,
                n, d_C, ldc,
                d_W, &lwork
            ), "cusolverDnZheevd_bufferSize");

            if (lwork > 0) {
                check(cudaMalloc(reinterpret_cast<void**>(&d_work), matrix_bytes(lwork, 1)),
                      "cudaMalloc(d_work)");
            }
        }

        int kept_modes(int tissue_modes, int noise_modes) const {
            if (tissue_modes < 0 || noise_modes < 0 ||
                tissue_modes > n || noise_modes > n - tissue_modes) {
                throw std::invalid_argument("Mode counts must be nonnegative and sum to at most n");
            }
            return n - noise_modes - tissue_modes;
        }

        void reserve_projection(int k) {
            // Allocate MM2 storage on first use, then grow only as needed.
            if (k > d_D_capacity) {
                if (d_D != nullptr) {
                    check(cudaFree(d_D), "cudaFree(d_D)");
                    d_D = nullptr;
                    d_D_capacity = 0;
                }
                check(cudaMalloc(reinterpret_cast<void**>(&d_D), matrix_bytes(m, k)),
                      "cudaMalloc(d_D)");
                d_D_capacity = k;
            }
        }

        void enqueue_solve(const data_type* input, bool time_gram = false) {
            const data_type alpha = make_cuDoubleComplex(1.0, 0.0);
            const data_type beta = make_cuDoubleComplex(0.0, 0.0);

            // MM1: C = A^H A. GEMM writes the full n-by-n Gram matrix.
            check(cublasZgemm(
                cublasH,
                transa, CUBLAS_OP_N,
                n, n, m,
                &alpha,
                input, lda, input, lda,
                &beta,
                d_C, ldc
            ), "cublasZgemm(MM1)");
            if (time_gram) {
                check(cudaEventRecord(gram_end, stream), "cudaEventRecord(gram_end)");
            }

            // On success, d_C holds the eigenvectors in ascending eigenvalue order.
            check(cusolverDnZheevd(
                solverH,
                jobz, uplo,
                n, d_C, ldc,
                d_W, d_work, lwork,
                d_info
            ), "cusolverDnZheevd");
        }

        void enqueue_projection(const data_type* input, int k, int noise_modes) {
            const data_type alpha = make_cuDoubleComplex(1.0, 0.0);
            const data_type beta = make_cuDoubleComplex(0.0, 0.0);
            const data_type* d_Vbeta = d_C + static_cast<std::size_t>(noise_modes) * ldc;

            // MM2: D = A * V_kept. Columns are kept modes.
            check(cublasZgemm(
                cublasH,
                CUBLAS_OP_N, CUBLAS_OP_N,
                m, k, n,
                &alpha,
                input, lda, d_Vbeta, ldc,
                &beta,
                d_D, m
            ), "cublasZgemm");

            const int threads = 256;
            const int blocks = 1 + (m - 1) / threads;
            PD_sum<<<blocks, threads, 0, stream>>>(d_D, d_PD, m, k);
            check(cudaGetLastError(), "PD_sum launch");
        }

        static void check_solver_info(int info) {
            if (info < 0) {
                throw std::runtime_error("cusolverDnZheevd: invalid argument " + std::to_string(-info));
            }
            if (info > 0) {
                throw std::runtime_error("cusolverDnZheevd: failed to converge (info = "
                                         + std::to_string(info) + ")");
            }
        }

        Slot& pipeline_slot(std::size_t index) {
            if (!pipeline_ready) {
                throw std::logic_error("Call prepare_pipeline() first");
            }
            return slots.at(index);
        }

        void destroy_noexcept() noexcept {
            try {
                destroy();
            } catch (...) {
                // Explicit destroy() reports cleanup failures to the caller.
            }
        }

    public:
        ClutterFilterContext() = default;

        ~ClutterFilterContext() noexcept {
            destroy_noexcept();
        }

        ClutterFilterContext(const ClutterFilterContext&) = delete;
        ClutterFilterContext& operator=(const ClutterFilterContext&) = delete;

        // A points to host memory containing rows * cols interleaved
        // complex doubles in column-major order (real, imaginary).
        // The caller may release A when init() returns.
        void init(const void* A, int rows, int cols) {
            if (A == nullptr || rows <= 0 || cols <= 0) {
                throw std::invalid_argument("init() requires a non-null matrix and positive dimensions");
            }

            if (pipeline_ready) {
                destroy();
            }
            state = State::empty;
            const std::size_t a_bytes = matrix_bytes(rows, cols);
            try {
                prepare_dimensions(rows, cols);
                check(cudaMemcpyAsync(d_A, A, a_bytes, cudaMemcpyHostToDevice, stream),
                      "cudaMemcpyAsync(A to device)");
                check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(init)");
                state = State::ready;
            } catch (...) {
                destroy_noexcept();
                throw;
            }
        }

        void process() {
            if (state == State::empty) {
                throw std::logic_error("Call init() before process()");
            }

            state = State::ready;

            check(cudaEventRecord(gram_start, stream), "cudaEventRecord(gram_start)");
            enqueue_solve(d_A, true);
            check(cudaEventRecord(eigh_end, stream), "cudaEventRecord(eigh_end)");

            int info = 0;
            check(cudaMemcpyAsync(&info, d_info, sizeof(info), cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync(eigensolver info to host)");
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(process)");

            check_solver_info(info);

            float gram_ms = 0.0f;
            float eigh_ms = 0.0f;
            check(cudaEventElapsedTime(&gram_ms, gram_start, gram_end),
                  "cudaEventElapsedTime(Zgemm MM1)");
            check(cudaEventElapsedTime(&eigh_ms, gram_end, eigh_end),
                  "cudaEventElapsedTime(Zheevd)");
            std::fprintf(stderr, "CUDA C++: Zgemm (MM1) %.3f ms | Zheevd %.3f ms\n",
                         gram_ms, eigh_ms);

            state = State::processed;
        }

        // Returns one power Doppler value per row of A.
        std::vector<double> filter(int tissue_modes, int noise_modes) {
            if (state != State::processed) {
                throw std::logic_error("Call process() successfully before filter()");
            }
            const int k = kept_modes(tissue_modes, noise_modes);
            std::vector<double> PD(m);
            if (k == 0) return PD;

            reserve_projection(k);
            enqueue_projection(d_A, k, noise_modes);

            check(cudaMemcpyAsync(PD.data(), d_PD, m * sizeof(double), cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync(PD to host)");
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(filter)");

            return PD;
        }

        // When overlap is false, the same work runs on a single stream.
        void prepare_pipeline(int rows, int cols, int tissue_modes, int noise_modes,
                              bool overlap) {
            if (rows <= 0 || cols <= 0) {
                throw std::invalid_argument("Pipeline dimensions must be positive");
            }

            destroy();
            try {
                prepare_dimensions(rows, cols);
                pipeline_kept = kept_modes(tissue_modes, noise_modes);
                pipeline_noise = noise_modes;
                reserve_projection(pipeline_kept);

                const auto input_bytes = matrix_bytes(m, n);
                const auto output_bytes = static_cast<std::size_t>(m) * sizeof(double);
                if (overlap) {
                    check(cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking),
                          "cudaStreamCreateWithFlags(upload)");
                }
                check(cudaMalloc(reinterpret_cast<void**>(&d_A_second), input_bytes),
                      "cudaMalloc(d_A_second)");

                for (auto& slot : slots) {
                    check(cudaMallocHost(reinterpret_cast<void**>(&slot.host_input), input_bytes),
                          "cudaMallocHost(input)");
                    check(cudaMallocHost(reinterpret_cast<void**>(&slot.host_output), output_bytes),
                          "cudaMallocHost(output)");
                    check(cudaMallocHost(reinterpret_cast<void**>(&slot.host_info), sizeof(int)),
                          "cudaMallocHost(info)");
                    check(cudaEventCreateWithFlags(&slot.input_ready, cudaEventDisableTiming),
                          "cudaEventCreateWithFlags(input_ready)");
                    check(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming),
                          "cudaEventCreateWithFlags(done)");
                }
                pipeline_ready = true;
            } catch (...) {
                destroy_noexcept();
                throw;
            }
        }

        // Fill this pinned buffer while the slot is free. Keep it unchanged until collect().
        data_type* pipeline_input(std::size_t index) {
            auto& slot = pipeline_slot(index);
            if (slot.pending) throw std::logic_error("Collect the slot before writing its input");
            return slot.host_input;
        }

        void submit(std::size_t index) {
            auto& slot = pipeline_slot(index);
            if (slot.pending) throw std::logic_error("Collect the slot before submitting it again");

            auto* input = index == 0 ? d_A : d_A_second;
            const auto output_bytes = static_cast<std::size_t>(m) * sizeof(double);
            try {
                auto copy_stream = upload_stream ? upload_stream : stream;
                check(cudaMemcpyAsync(input, slot.host_input, matrix_bytes(m, n),
                                      cudaMemcpyHostToDevice, copy_stream),
                      "cudaMemcpyAsync(pipeline input)");
                if (upload_stream) {
                    check(cudaEventRecord(slot.input_ready, upload_stream),
                          "cudaEventRecord(input_ready)");
                    check(cudaStreamWaitEvent(stream, slot.input_ready, 0),
                          "cudaStreamWaitEvent(input_ready)");
                }

                enqueue_solve(input);
                check(cudaMemcpyAsync(slot.host_info, d_info, sizeof(int),
                                      cudaMemcpyDeviceToHost, stream),
                      "cudaMemcpyAsync(pipeline solver info)");
                if (pipeline_kept > 0) {
                    enqueue_projection(input, pipeline_kept, pipeline_noise);
                } else {
                    check(cudaMemsetAsync(d_PD, 0, output_bytes, stream), "cudaMemsetAsync(d_PD)");
                }
                check(cudaMemcpyAsync(slot.host_output, d_PD, output_bytes, cudaMemcpyDeviceToHost,
                                      stream), "cudaMemcpyAsync(pipeline output)");
                check(cudaEventRecord(slot.done, stream), "cudaEventRecord(done)");
                slot.pending = true;
            } catch (...) {
                destroy_noexcept();
                throw;
            }
        }

        // The returned view is valid until the slot is submitted again or the context is destroyed.
        const double* collect(std::size_t index) {
            auto& slot = pipeline_slot(index);
            if (!slot.pending) throw std::logic_error("No result is pending for this slot");

            check(cudaEventSynchronize(slot.done), "cudaEventSynchronize(done)");
            slot.pending = false;
            check_solver_info(*slot.host_info);
            return slot.host_output;
        }

        void destroy() {
            std::exception_ptr first_error;
            auto record = [&first_error](auto status, const char* operation) {
                if (first_error) return;
                try {
                    check(status, operation);
                } catch (...) {
                    first_error = std::current_exception();
                }
            };

            if (upload_stream) {
                record(cudaStreamSynchronize(upload_stream), "cudaStreamSynchronize(upload)");
            }
            if (stream) record(cudaStreamSynchronize(stream), "cudaStreamSynchronize(destroy)");

            for (auto& slot : slots) {
                if (slot.input_ready) record(cudaEventDestroy(slot.input_ready), "cudaEventDestroy(input_ready)");
                if (slot.done) record(cudaEventDestroy(slot.done), "cudaEventDestroy(done)");
                if (slot.host_input) record(cudaFreeHost(slot.host_input), "cudaFreeHost(input)");
                if (slot.host_output) record(cudaFreeHost(slot.host_output), "cudaFreeHost(output)");
                if (slot.host_info) record(cudaFreeHost(slot.host_info), "cudaFreeHost(info)");
                slot = {};
            }
            if (upload_stream) {
                record(cudaStreamDestroy(std::exchange(upload_stream, nullptr)), "cudaStreamDestroy(upload)");
            }
            if (d_A_second) record(cudaFree(std::exchange(d_A_second, nullptr)), "cudaFree(d_A_second)");
            pipeline_ready = false;
            pipeline_kept = pipeline_noise = 0;

            if (d_A) record(cudaFree(std::exchange(d_A, nullptr)), "cudaFree(d_A)");
            if (d_C) record(cudaFree(std::exchange(d_C, nullptr)), "cudaFree(d_C)");
            if (d_D) record(cudaFree(std::exchange(d_D, nullptr)), "cudaFree(d_D)");
            if (d_PD) record(cudaFree(std::exchange(d_PD, nullptr)), "cudaFree(d_PD)");
            if (d_W) record(cudaFree(std::exchange(d_W, nullptr)), "cudaFree(d_W)");
            if (d_work) record(cudaFree(std::exchange(d_work, nullptr)), "cudaFree(d_work)");
            if (d_info) record(cudaFree(std::exchange(d_info, nullptr)), "cudaFree(d_info)");

            if (cublasH) record(cublasDestroy(std::exchange(cublasH, nullptr)), "cublasDestroy");
            if (solverH) record(cusolverDnDestroy(std::exchange(solverH, nullptr)), "cusolverDnDestroy");

            if (gram_start) record(cudaEventDestroy(std::exchange(gram_start, nullptr)), "cudaEventDestroy(gram_start)");
            if (gram_end) record(cudaEventDestroy(std::exchange(gram_end, nullptr)), "cudaEventDestroy(gram_end)");
            if (eigh_end) record(cudaEventDestroy(std::exchange(eigh_end, nullptr)), "cudaEventDestroy(eigh_end)");
            if (stream) record(cudaStreamDestroy(std::exchange(stream, nullptr)), "cudaStreamDestroy");

            m = n = lda = ldc = lwork = d_D_capacity = 0;
            state = State::empty;

            if (first_error) std::rethrow_exception(first_error);
        }
};

#ifdef CLUTTER_FILTER_BENCHMARK
namespace {

struct BenchmarkRun {
    double seconds = 0.0;
    std::vector<double> output;
};

BenchmarkRun run_benchmark(int count, int rows, int cols, int tissue_modes,
                           int noise_modes, bool overlap) {
    ClutterFilterContext ctx;
    ctx.prepare_pipeline(rows, cols, tissue_modes, noise_modes, overlap);

    // Fill each pinned input once. Both runs replay the same pair of matrices.
    const auto elements = matrix_bytes(rows, cols) / sizeof(data_type);
    for (std::size_t slot = 0; slot < 2; ++slot) {
        std::mt19937 generator(42 + static_cast<unsigned>(slot));
        std::normal_distribution<double> normal;
        auto* input = ctx.pipeline_input(slot);
        for (std::size_t i = 0; i < elements; ++i) {
            const double real = normal(generator);
            const double imag = normal(generator);
            input[i] = make_cuDoubleComplex(real, imag);
        }
    }

    ctx.submit(0);
    ctx.submit(1);
    ctx.collect(0);
    ctx.collect(1);

    BenchmarkRun result;
    const auto output_count = static_cast<std::size_t>(rows);
    if (static_cast<std::size_t>(count) > result.output.max_size() / output_count) {
        throw std::overflow_error("Benchmark output is too large");
    }
    result.output.resize(static_cast<std::size_t>(count) * output_count);

    const auto start = std::chrono::steady_clock::now();
    for (int ensemble = 0; ensemble < count; ++ensemble) {
        const auto slot = static_cast<std::size_t>(ensemble % 2);
        ctx.submit(slot);
        if (ensemble > 0) {
            const auto* pd = ctx.collect(1 - slot);
            std::copy_n(pd, output_count,
                        result.output.data() + static_cast<std::size_t>(ensemble - 1) * output_count);
        }
    }
    const int last = count - 1;
    const auto* pd = ctx.collect(static_cast<std::size_t>(last % 2));
    std::copy_n(pd, output_count, result.output.data() + static_cast<std::size_t>(last) * output_count);
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    ctx.destroy();
    return result;
}

int read_int(const char* text) {
    std::size_t end = 0;
    const int value = std::stoi(text, &end);
    if (text[end] != '\0') throw std::invalid_argument("Arguments must be integers");
    return value;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 6 || (argc == 2 && std::string(argv[1]) == "--help")) {
        std::fprintf(stderr, "Usage: %s [count [pixels [frames [tissue_modes [noise_modes]]]]]\n",
                     argv[0]);
        return argc > 6 ? 2 : 0;
    }

    try {
        const int count = argc > 1 ? read_int(argv[1]) : 20;
        const int rows = argc > 2 ? read_int(argv[2]) : 498 * 389;
        const int cols = argc > 3 ? read_int(argv[3]) : 200;
        const int tissue_modes = argc > 4 ? read_int(argv[4]) : 6;
        const int noise_modes = argc > 5 ? read_int(argv[5]) : 10;
        if (count <= 0) throw std::invalid_argument("Benchmark count must be positive");

        std::printf("%d ensembles per run, %d pixels x %d frames, complex128\n", count, rows, cols);
        std::puts("Two fixed inputs, one warm-up per slot. Timed from first submit through last result.");
        std::fflush(stdout);

        const auto serial = run_benchmark(count, rows, cols, tissue_modes, noise_modes, false);
        const auto overlap = run_benchmark(count, rows, cols, tissue_modes, noise_modes, true);
        for (const auto& run : {std::pair{"Serial (one stream)", &serial},
                                std::pair{"Overlapped (two streams)", &overlap}}) {
            std::printf("%-25s %9.3f ms/batch  %8.3f ms/ensemble  %7.3f images/s\n",
                        run.first, run.second->seconds * 1e3, run.second->seconds * 1e3 / count,
                        count / run.second->seconds);
        }
        std::printf("Throughput speedup: %.3fx\n", serial.seconds / overlap.seconds);

        bool matches = true;
        double max_error = 0.0;
        for (std::size_t i = 0; i < serial.output.size(); ++i) {
            const double reference = serial.output[i];
            const double error = std::abs(overlap.output[i] - reference);
            if (!std::isfinite(error)) {
                matches = false;
                max_error = std::numeric_limits<double>::infinity();
            } else {
                max_error = std::max(max_error, error);
                matches &= error <= 1e-8 + 1e-8 * std::abs(reference);
            }
        }
        std::printf("Power Doppler comparison: %s (max abs error %.3e)\n",
                    matches ? "PASS" : "FAIL", max_error);
        return matches ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 2;
    }
}
#endif