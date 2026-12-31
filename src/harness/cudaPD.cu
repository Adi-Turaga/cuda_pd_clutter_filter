#include <algorithm>
#include <complex>
#include <limits>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "../cuda/pd2.cu"

namespace py = pybind11;

using CasoratiArray = py::array_t<std::complex<double>,
                                  py::array::f_style | py::array::forcecast>;

PYBIND11_MODULE(clutter_filter, module) {
    py::class_<ClutterFilterContext>(module, "ClutterFilterContext")
        .def(py::init<>())
        .def("init", [](ClutterFilterContext& ctx, const CasoratiArray& A) {
            if (A.ndim() != 2 || A.shape(0) == 0 || A.shape(1) == 0) {
                throw py::value_error("A must be a nonempty 2-D matrix");
            }

            constexpr int max_dimension = std::numeric_limits<int>::max();
            if (A.shape(0) > max_dimension || A.shape(1) > max_dimension) {
                throw std::overflow_error("A exceeds the CUDA context's dimension limit");
            }

            ctx.init(A.data(), static_cast<int>(A.shape(0)), static_cast<int>(A.shape(1)));
        }, py::arg("A"))
        .def("process", &ClutterFilterContext::process)
        .def("filter", [](ClutterFilterContext& ctx, int tissue_modes, int noise_modes) {
            const auto pd = ctx.filter(tissue_modes, noise_modes);
            py::array_t<double> result(static_cast<py::ssize_t>(pd.size()));
            std::copy(pd.begin(), pd.end(), result.mutable_data());
            return result;
        }, py::arg("tissue_modes"), py::arg("noise_modes"))
        .def("destroy", &ClutterFilterContext::destroy);
}