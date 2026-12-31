#include <algorithm>
#include <complex>
#include <cstring>
#include <limits>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "../cuda/pd_pipelined.cu"

namespace py = pybind11;

using CasoratiArray = py::array_t<std::complex<double>,
                                  py::array::f_style | py::array::forcecast>;

namespace {

class PythonPipelineContext : public ClutterFilterContext {
public:
    void prepare(int rows, int cols, int tissue_modes, int noise_modes, bool overlap) {
        prepare_pipeline(rows, cols, tissue_modes, noise_modes, overlap);
        rows_ = rows;
        cols_ = cols;
    }

    void stage_input(std::size_t slot, const CasoratiArray& A) {
        if (A.ndim() != 2 || A.shape(0) != rows_ || A.shape(1) != cols_) {
            throw py::value_error("A must match the shape given to prepare_pipeline()");
        }
        auto* pinned_input = pipeline_input(slot);
        std::memcpy(pinned_input, A.data(), matrix_bytes(rows_, cols_));
    }

    py::array_t<double> collect_result(std::size_t slot) {
        const double* pd = collect(slot);
        py::array_t<double> result(rows_);
        std::copy_n(pd, rows_, result.mutable_data());
        return result;
    }

private:
    int rows_ = 0;
    int cols_ = 0;
};

}  // namespace

PYBIND11_MODULE(clutter_filter_pipeline, module) {
    py::class_<PythonPipelineContext>(module, "ClutterFilterContext")
        .def(py::init<>())
        .def("init", [](PythonPipelineContext& ctx, const CasoratiArray& A) {
            if (A.ndim() != 2 || A.shape(0) == 0 || A.shape(1) == 0) {
                throw py::value_error("A must be a nonempty 2-D matrix");
            }
            constexpr int max_dimension = std::numeric_limits<int>::max();
            if (A.shape(0) > max_dimension || A.shape(1) > max_dimension) {
                throw std::overflow_error("A exceeds the CUDA context's dimension limit");
            }
            ctx.init(A.data(), static_cast<int>(A.shape(0)), static_cast<int>(A.shape(1)));
        }, py::arg("A"))
        .def("process", &PythonPipelineContext::process)
        .def("filter", [](PythonPipelineContext& ctx, int tissue_modes, int noise_modes) {
            const auto pd = ctx.filter(tissue_modes, noise_modes);
            py::array_t<double> result(static_cast<py::ssize_t>(pd.size()));
            std::copy(pd.begin(), pd.end(), result.mutable_data());
            return result;
        }, py::arg("tissue_modes"), py::arg("noise_modes"))
        .def("prepare_pipeline", &PythonPipelineContext::prepare,
             py::arg("pixels"), py::arg("frames"), py::arg("tissue_modes"),
             py::arg("noise_modes"), py::arg("overlap") = true)
        .def("stage_input", &PythonPipelineContext::stage_input, py::arg("slot"), py::arg("A"))
        .def("submit", &PythonPipelineContext::submit, py::arg("slot"))
        .def("collect", &PythonPipelineContext::collect_result, py::arg("slot"))
        .def("destroy", &PythonPipelineContext::destroy);
}