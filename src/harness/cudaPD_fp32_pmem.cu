#include <algorithm>
#include <complex>
#include <limits>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "../cuda/pd2_fp32.cu"

namespace py = pybind11;

// No forcecast: pybind11 must never widen the input back to complex128.
using CasoratiArray = py::array_t<std::complex<float>, py::array::f_style>;

static_assert(sizeof(std::complex<float>) == sizeof(data_type), "complex layout mismatch");

// The module name must match "import clutter_filter_fp32_pmem" and the built file name.
PYBIND11_MODULE(clutter_filter_fp32_pmem, module) {
    // module_local: other modules register a class with the same C++ name.
    py::class_<ClutterFilterContext>(module, "ClutterFilterContext", py::module_local())
        .def(py::init<>())
        .def("init", [](ClutterFilterContext& ctx, const CasoratiArray& A) {
            if (A.ndim() != 2 || A.shape(0) == 0 || A.shape(1) == 0) {
                throw py::value_error("A must be a nonempty 2-D matrix");
            }

            constexpr int max_dimension = std::numeric_limits<int>::max();
            if (A.shape(0) > max_dimension || A.shape(1) > max_dimension) {
                throw std::overflow_error("A exceeds the CUDA context's dimension limit");
            }

            ctx.init(reinterpret_cast<const data_type*>(A.data()),
                     static_cast<int>(A.shape(0)), static_cast<int>(A.shape(1)));
        }, py::arg("A").noconvert())  // Wrong dtype or memory order raises TypeError.
        .def("process", &ClutterFilterContext::process)
        .def("filter", [](ClutterFilterContext& ctx, int tissue_modes, int noise_modes) {
            const auto pd = ctx.filter(tissue_modes, noise_modes);
            py::array_t<float> result(static_cast<py::ssize_t>(pd.size()));
            std::copy(pd.begin(), pd.end(), result.mutable_data());
            return result;
        }, py::arg("tissue_modes"), py::arg("noise_modes"))
        .def("destroy", &ClutterFilterContext::destroy);

    // A module-level function, not a class method: it takes no context.
    module.def("pinned_array", [](py::ssize_t rows, py::ssize_t cols) {
        if (rows <= 0 || cols <= 0) throw py::value_error("Dimensions must be positive");

        using value = std::complex<float>;
        const py::ssize_t item = sizeof(value);
        void* ptr = nullptr;
        check(cudaMallocHost(&ptr, static_cast<std::size_t>(rows) * cols * item),
              "cudaMallocHost");

        // Frees the pinned memory when NumPy releases the array.
        py::capsule owner(ptr, [](void* p) { cudaFreeHost(p); });

        // Column-major strides, so init() accepts it without converting.
        return py::array_t<value>({rows, cols}, {item, rows * item},
                                  static_cast<value*>(ptr), owner);
    }, py::arg("rows"), py::arg("cols"));
}