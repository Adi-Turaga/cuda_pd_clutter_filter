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

            const std::size_t a_bytes = matrix_bytes(rows, cols);
            const std::size_t c_bytes = matrix_bytes(cols, cols);

            if (rows != m || cols != n) {
                destroy();
            }

            state = State::empty;

            try {
                if (stream == nullptr) {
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

                check(cudaMemcpyAsync(d_A, A, a_bytes, cudaMemcpyHostToDevice, stream),
                      "cudaMemcpyAsync(A to device)");
                check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(init)");
                state = State::ready;
            } catch (...) {
                destroy_noexcept();
                throw;
            }
        }

        /*
        void process() {
            if (state == State::empty) {
                throw std::logic_error("Call init() before process()");
            }

            state = State::ready;

            const double alpha = 1.0;
            const double beta = 0.0;

            // MM1: C = A^H A. Only the lower triangle is written.
            check(cudaEventRecord(gram_start, stream), "cudaEventRecord(gram_start)");
            check(cublasZherk(
                cublasH,
                uplo, transa,
                n, m,
                &alpha,
                d_A, lda,
                &beta,
                d_C, ldc
            ), "cublasZherk");
            check(cudaEventRecord(gram_end, stream), "cudaEventRecord(gram_end)");

            // On success, d_C holds the eigenvectors in ascending eigenvalue order.
            check(cusolverDnZheevd(
                solverH,
                jobz, uplo,
                n, d_C, ldc,
                d_W, d_work, lwork,
                d_info
            ), "cusolverDnZheevd");
            check(cudaEventRecord(eigh_end, stream), "cudaEventRecord(eigh_end)");

            int info = 0;
            check(cudaMemcpyAsync(&info, d_info, sizeof(info), cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync(eigensolver info to host)");
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(process)");

            if (info < 0) {
                throw std::runtime_error("cusolverDnZheevd: invalid argument " + std::to_string(-info));
            }
            if (info > 0) {
                throw std::runtime_error("cusolverDnZheevd: failed to converge (info = "
                                         + std::to_string(info) + ")");
            }

            float gram_ms = 0.0f;
            float eigh_ms = 0.0f;
            check(cudaEventElapsedTime(&gram_ms, gram_start, gram_end),
                  "cudaEventElapsedTime(Zherk)");
            check(cudaEventElapsedTime(&eigh_ms, gram_end, eigh_end),
                  "cudaEventElapsedTime(Zheevd)");
            std::fprintf(stderr, "CUDA C++: Zherk %.3f ms | Zheevd %.3f ms\n",
                         gram_ms, eigh_ms);

            state = State::processed;
        }*/

        void process() {
            if (state == State::empty) {
                throw std::logic_error("Call init() before process()");
            }

            state = State::ready;

            const data_type alpha = make_cuDoubleComplex(1.0, 0.0);
            const data_type beta = make_cuDoubleComplex(0.0, 0.0);

            // A is m-by-n, so A^H A is n-by-n.
            check(cudaEventRecord(gram_start, stream), "cudaEventRecord(gram_start)");
            check(cublasZgemm(
                cublasH,
                CUBLAS_OP_C, CUBLAS_OP_N,
                n, n, m,
                &alpha,
                d_A, lda,
                d_A, lda,
                &beta,
                d_C, ldc
            ), "cublasZgemm(MM1)");
            check(cudaEventRecord(gram_end, stream), "cudaEventRecord(gram_end)");

            // Zheevd reads the lower triangle and writes the eigenvectors to d_C.
            check(cusolverDnZheevd(
                solverH, jobz, uplo,
                n, d_C, ldc,
                d_W, d_work, lwork,
                d_info
            ), "cusolverDnZheevd");
            check(cudaEventRecord(eigh_end, stream), "cudaEventRecord(eigh_end)");

            int info = 0;
            check(cudaMemcpyAsync(&info, d_info, sizeof(info), cudaMemcpyDeviceToHost, stream),
                "cudaMemcpyAsync(eigensolver info to host)");
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(process)");

            if (info < 0) {
                throw std::runtime_error("cusolverDnZheevd: invalid argument " + std::to_string(-info));
            }
            if (info > 0) {
                throw std::runtime_error("cusolverDnZheevd: failed to converge (info = "
                                        + std::to_string(info) + ")");
            }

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
            if (tissue_modes < 0 || noise_modes < 0 ||
                tissue_modes > n || noise_modes > n - tissue_modes) {
                throw std::invalid_argument("Mode counts must be nonnegative and sum to at most n");
            }

            const int k = n - noise_modes - tissue_modes;
            std::vector<double> PD(m);
            if (k == 0) return PD;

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

            const data_type alpha = make_cuDoubleComplex(1.0, 0.0);
            const data_type beta = make_cuDoubleComplex(0.0, 0.0);
            const data_type* d_Vbeta = d_C + static_cast<std::size_t>(noise_modes) * ldc;

            // MM2: D = A * V_kept. Columns are kept modes.
            check(cublasZgemm(
                cublasH,
                CUBLAS_OP_N, CUBLAS_OP_N,
                m, k, n,
                &alpha,
                d_A, lda, d_Vbeta, ldc,
                &beta,
                d_D, m
            ), "cublasZgemm");

            const int threads = 256;
            const int blocks = 1 + (m - 1) / threads;
            PD_sum<<<blocks, threads, 0, stream>>>(d_D, d_PD, m, k);
            check(cudaGetLastError(), "PD_sum launch");

            check(cudaMemcpyAsync(PD.data(), d_PD, m * sizeof(double), cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync(PD to host)");
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(filter)");

            return PD;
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

            if (stream) record(cudaStreamSynchronize(stream), "cudaStreamSynchronize(destroy)");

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