#include <complex>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using data_type = cuComplex;

namespace {

void check(cudaError_t s, const char* op) {
    if (s != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(s));
}
void check(cublasStatus_t s, const char* op) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(op) + ": " + cublasGetStatusString(s));
}
void check(cusolverStatus_t s, const char* op) {
    if (s != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string(op) + ": cuSOLVER status "
                                 + std::to_string(static_cast<int>(s)));
}

__global__ void PD_sum(const data_type* D, float* PD, int m, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    float sum = 0.0f;
    for (int j = 0; j < k; j++) {
        data_type v = D[static_cast<std::size_t>(j) * m + i];
        sum += v.x * v.x + v.y * v.y;
    }
    PD[i] = sum;
}

}  // namespace

// Ring of input slots. A slot is filled by the host, uploaded on copy_stream,
// processed on compute_stream, and only reusable after collect() returns it.
// Use from one host thread.
class StreamingClutterFilter {
public:
    const int m, n;

    StreamingClutterFilter(int rows, int cols, int tissue_modes, int noise_modes, int slots)
        : m(rows), n(cols), noise(noise_modes), k(cols - tissue_modes - noise_modes) {
        if (rows <= 0 || cols <= 0 || tissue_modes < 0 || noise_modes < 0 || k <= 0 || slots <= 0)
            throw std::invalid_argument("Invalid dimensions, mode counts, or slot count");
        a_bytes = static_cast<std::size_t>(m) * n * sizeof(data_type);
        ring.resize(slots);
        try {
            allocate();
        } catch (...) {
            destroy();
            throw;
        }
    }

    ~StreamingClutterFilter() { destroy(); }
    StreamingClutterFilter(const StreamingClutterFilter&) = delete;
    StreamingClutterFilter& operator=(const StreamingClutterFilter&) = delete;

    // Pinned host buffer that the next submit() will upload.
    data_type* next_buffer() {
        require_open();
        if (pending == static_cast<int>(ring.size()))
            throw std::logic_error("All slots are in flight: call collect() first");
        return ring[head].h_A;
    }

    // Queue the upload and return without waiting for it.
    void submit() {
        data_type* source = next_buffer();
        Slot& s = ring[head];
        check(cudaMemcpyAsync(s.d_A, source, a_bytes, cudaMemcpyHostToDevice, copy_stream),
              "H2D");
        check(cudaEventRecord(s.copied, copy_stream), "record copy event");
        head = (head + 1) % static_cast<int>(ring.size());
        ++pending;
    }

    // Process the oldest submitted slot. Uploads queued behind it overlap with this.
    void collect(float* out) {
        require_open();
        if (pending == 0) throw std::logic_error("Nothing to collect: call submit() first");
        Slot& s = ring[tail];

        const data_type one = make_cuComplex(1.0f, 0.0f);
        const data_type zero = make_cuComplex(0.0f, 0.0f);

        // A GPU-side wait: the host does not block here.
        check(cudaStreamWaitEvent(compute_stream, s.copied, 0), "wait for copy");
        check(cublasCgemm(blas, CUBLAS_OP_C, CUBLAS_OP_N, n, n, m,
                          &one, s.d_A, m, s.d_A, m, &zero, d_C, n), "Cgemm MM1");
        check(cusolverDnCheevd(solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                               n, d_C, n, d_W, d_work, lwork, d_info), "Cheevd");
        check(cudaMemcpyAsync(h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost,
                              compute_stream), "info D2H");
        check(cublasCgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, m, k, n,
                          &one, s.d_A, m, d_C + static_cast<std::size_t>(noise) * n, n,
                          &zero, d_D, m), "Cgemm MM2");

        const int threads = 256;
        PD_sum<<<1 + (m - 1) / threads, threads, 0, compute_stream>>>(d_D, d_PD, m, k);
        check(cudaGetLastError(), "PD_sum launch");
        check(cudaMemcpyAsync(h_PD, d_PD, m * sizeof(float), cudaMemcpyDeviceToHost,
                              compute_stream), "PD D2H");
        check(cudaStreamSynchronize(compute_stream), "wait for compute");

        tail = (tail + 1) % static_cast<int>(ring.size());
        --pending;
        if (*h_info != 0)
            throw std::runtime_error("Cheevd failed, info = " + std::to_string(*h_info));
        std::memcpy(out, h_PD, m * sizeof(float));
    }

    // Buffers returned to Python must not be used after this.
    void destroy() noexcept {
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (compute_stream) cudaStreamSynchronize(compute_stream);
        for (Slot& s : ring) {
            if (s.h_A) cudaFreeHost(s.h_A);
            if (s.d_A) cudaFree(s.d_A);
            if (s.copied) cudaEventDestroy(s.copied);
        }
        ring.clear();
        cudaFree(d_C);
        cudaFree(d_D);
        cudaFree(d_work);
        cudaFree(d_W);
        cudaFree(d_PD);
        cudaFree(d_info);
        cudaFreeHost(h_PD);
        cudaFreeHost(h_info);
        d_C = d_D = d_work = nullptr;
        d_W = d_PD = h_PD = nullptr;
        d_info = h_info = nullptr;
        if (blas) cublasDestroy(blas);
        if (solver) cusolverDnDestroy(solver);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (compute_stream) cudaStreamDestroy(compute_stream);
        blas = nullptr;
        solver = nullptr;
        copy_stream = compute_stream = nullptr;
        head = tail = pending = 0;
    }

private:
    struct Slot {
        data_type* h_A = nullptr;  // pinned host memory
        data_type* d_A = nullptr;  // device memory
        cudaEvent_t copied = nullptr;
    };

    const int noise, k;
    std::size_t a_bytes = 0;
    std::vector<Slot> ring;
    int head = 0, tail = 0, pending = 0, lwork = 0;

    cudaStream_t copy_stream = nullptr, compute_stream = nullptr;
    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t solver = nullptr;
    data_type *d_C = nullptr, *d_D = nullptr, *d_work = nullptr;
    float *d_W = nullptr, *d_PD = nullptr, *h_PD = nullptr;
    int *d_info = nullptr, *h_info = nullptr;

    void require_open() const {
        if (ring.empty()) throw std::logic_error("Context has been destroyed");
    }

    template <class T>
    static void device_alloc(T*& p, std::size_t count) {
        check(cudaMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)), "cudaMalloc");
    }
    template <class T>
    static void pinned_alloc(T*& p, std::size_t count) {
        check(cudaMallocHost(reinterpret_cast<void**>(&p), count * sizeof(T)), "cudaMallocHost");
    }

    // Everything is allocated once, up front.
    void allocate() {
        check(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking), "copy stream");
        check(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking), "compute stream");
        check(cublasCreate(&blas), "cublasCreate");
        check(cusolverDnCreate(&solver), "cusolverDnCreate");
        check(cublasSetStream(blas, compute_stream), "cublasSetStream");
        check(cusolverDnSetStream(solver, compute_stream), "cusolverDnSetStream");

        for (Slot& s : ring) {
            pinned_alloc(s.h_A, static_cast<std::size_t>(m) * n);
            device_alloc(s.d_A, static_cast<std::size_t>(m) * n);
            check(cudaEventCreateWithFlags(&s.copied, cudaEventDisableTiming), "event");
        }
        device_alloc(d_C, static_cast<std::size_t>(n) * n);
        device_alloc(d_D, static_cast<std::size_t>(m) * k);
        device_alloc(d_W, n);
        device_alloc(d_PD, m);
        device_alloc(d_info, 1);
        pinned_alloc(h_PD, m);
        pinned_alloc(h_info, 1);
        check(cusolverDnCheevd_bufferSize(solver, CUSOLVER_EIG_MODE_VECTOR,
                                          CUBLAS_FILL_MODE_LOWER, n, d_C, n, d_W, &lwork),
              "Cheevd_bufferSize");
        device_alloc(d_work, lwork);
    }
};

PYBIND11_MODULE(clutter_filter_stream, module) {
    py::class_<StreamingClutterFilter>(module, "StreamingClutterFilter", py::module_local())
        .def(py::init<int, int, int, int, int>(), py::arg("rows"), py::arg("cols"),
             py::arg("tissue_modes"), py::arg("noise_modes"), py::arg("slots") = 3)
        // Writable column-major view of the next pinned slot (no copy).
        .def("next_buffer", [](py::object self) {
            auto& ctx = self.cast<StreamingClutterFilter&>();
            using value = std::complex<float>;
            const py::ssize_t item = sizeof(value), rows = ctx.m, cols = ctx.n;
            return py::array_t<value>({rows, cols}, {item, rows * item},
                                      reinterpret_cast<value*>(ctx.next_buffer()), self);
        })
        .def("submit", &StreamingClutterFilter::submit,
             py::call_guard<py::gil_scoped_release>())
        .def("collect", [](StreamingClutterFilter& ctx) {
            py::array_t<float> result(static_cast<py::ssize_t>(ctx.m));
            float* out = result.mutable_data();
            {
                py::gil_scoped_release release;
                ctx.collect(out);
            }
            return result;
        })
        .def("destroy", &StreamingClutterFilter::destroy);
}