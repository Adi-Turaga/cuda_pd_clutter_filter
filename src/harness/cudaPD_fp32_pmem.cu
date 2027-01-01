#include <algorithm>
#include <complex>
#include <limits>
#include <cstddef>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "../cuda/pd2_fp32_pmem.cu"

namespace py = pybind11;

using CasoratiArray =
    py::array_t<std::complex<float>, py::array::f_style>;

static_assert(
    sizeof(std::complex<float>) == sizeof(data_type),
    "complex layout mismatch"
);


PYBIND11_MODULE(clutter_filter_fp32_pmem, module) {

    // Allocate a column-major NumPy array in pinned memory.
    module.def("pinned_array", [](py::ssize_t rows,
                                  py::ssize_t cols) {

        using value_type = std::complex<float>;

        if (rows <= 0 || cols <= 0)
            throw py::value_error("Invalid dimensions");

        const auto r = static_cast<std::size_t>(rows);
        const auto c = static_cast<std::size_t>(cols);

        if (r > std::numeric_limits<std::size_t>::max()
                    / sizeof(value_type) / c)
            throw std::overflow_error("Allocation size overflow");

        const std::size_t bytes =
            r * c * sizeof(value_type);

        void* ptr = nullptr;

        check(cudaMallocHost(&ptr, bytes),
              "cudaMallocHost");

        // Python owns the pinned allocation.
        py::capsule owner(ptr, [](void* p) {
            cudaFreeHost(p);
        });

        const py::ssize_t item = sizeof(value_type);

        return py::array_t<value_type>(
            {rows, cols},
            {item, rows * item},
            static_cast<value_type*>(ptr),
            owner
        );

    }, py::arg("rows"), py::arg("cols"));


    // Existing clutter filtering interface.
    py::class_<ClutterFilterContext>(
        module,
        "ClutterFilterContext",
        py::module_local()
    )

        .def(py::init<>())

        .def("init", [](ClutterFilterContext& ctx,
                        const CasoratiArray& A) {

            if (A.ndim() != 2 ||
                A.shape(0) == 0 ||
                A.shape(1) == 0)
                throw py::value_error(
                    "Expected a non-empty 2D array"
                );

            constexpr int max_dimension =
                std::numeric_limits<int>::max();

            if (A.shape(0) > max_dimension ||
                A.shape(1) > max_dimension)
                throw std::overflow_error(
                    "Matrix dimensions exceed int range"
                );

            ctx.init(
                reinterpret_cast<const data_type*>(A.data()),
                static_cast<int>(A.shape(0)),
                static_cast<int>(A.shape(1))
            );

        }, py::arg("A").noconvert())

        .def("process", &ClutterFilterContext::process)

        .def("filter", [](ClutterFilterContext& ctx,
                          int tissue_modes,
                          int noise_modes) {

            const auto pd = ctx.filter(
                tissue_modes,
                noise_modes
            );

            py::array_t<float> result(
                static_cast<py::ssize_t>(pd.size())
            );

            std::copy(
                pd.begin(),
                pd.end(),
                result.mutable_data()
            );

            return result;

        }, py::arg("tissue_modes"), py::arg("noise_modes"))

        .def("destroy", &ClutterFilterContext::destroy);
}