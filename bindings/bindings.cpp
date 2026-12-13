#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>

#include "state.hpp"

namespace py = pybind11;
using namespace qsim;

namespace {

using ComplexMatrix = py::array_t<cplx, py::array::c_style | py::array::forcecast>;

Mat2 to_mat2(const ComplexMatrix& a) {
    if (a.ndim() != 2 || a.shape(0) != 2 || a.shape(1) != 2) {
        throw std::invalid_argument("gate must be a 2x2 matrix");
    }
    const cplx* p = a.data();
    return {p[0], p[1], p[2], p[3]};
}

}  // namespace

PYBIND11_MODULE(qsim, m) {
    m.doc() = "Own CPU statevector quantum simulator (qubit 0 = least significant bit).";

    py::class_<State>(m, "State")
        .def(py::init<int, std::uint64_t>(), py::arg("n_qubits"),
             py::arg("seed") = 0)
        .def_property_readonly("n_qubits", &State::num_qubits)
        .def("amplitudes",
             [](const State& s) {
                 // Copies into a new numpy array.
                 return py::array_t<cplx>(static_cast<py::ssize_t>(s.size()),
                                          s.amplitudes().data());
             })
        .def("probabilities",
             [](const State& s) {
                 const auto p = s.probabilities();
                 return py::array_t<double>(static_cast<py::ssize_t>(p.size()),
                                            p.data());
             })
        .def("apply_1q",
             [](State& s, int target, const ComplexMatrix& u) {
                 s.apply_1q(target, to_mat2(u));
             },
             py::arg("target"), py::arg("u"))
        .def("apply_controlled_1q",
             [](State& s, int control, int target, const ComplexMatrix& u) {
                 s.apply_controlled_1q(control, target, to_mat2(u));
             },
             py::arg("control"), py::arg("target"), py::arg("u"))
        .def("h", &State::h)
        .def("x", &State::x)
        .def("y", &State::y)
        .def("z", &State::z)
        .def("s", &State::s)
        .def("t", &State::t)
        .def("cx", &State::cx)
        .def("cz", &State::cz)
        .def("apply_multi_controlled_1q",
             [](State& s, const std::vector<int>& controls, int target,
                const ComplexMatrix& u) {
                 s.apply_multi_controlled_1q(controls, target, to_mat2(u));
             },
             py::arg("controls"), py::arg("target"), py::arg("u"))
        .def("ccx", &State::ccx, py::arg("c0"), py::arg("c1"), py::arg("target"))
        .def("mcx", &State::mcx, py::arg("controls"), py::arg("target"))
        .def("mcz", &State::mcz, py::arg("controls"), py::arg("target"))
        .def("rx", &State::rx, py::arg("q"), py::arg("theta"))
        .def("ry", &State::ry, py::arg("q"), py::arg("theta"))
        .def("rz", &State::rz, py::arg("q"), py::arg("theta"))
        .def("phase", &State::phase, py::arg("q"), py::arg("theta"))
        .def("swap", &State::swap, py::arg("a"), py::arg("b"))
        .def("prob_one", &State::prob_one, py::arg("q"))
        .def("measure", &State::measure, py::arg("q"))
        .def("sample",
             [](State& s, int shots) {
                 const auto idx = s.sample(shots);
                 return py::array_t<std::uint64_t>(
                     static_cast<py::ssize_t>(idx.size()), idx.data());
             },
             py::arg("shots"))
        .def("seed", &State::seed, py::arg("seed"))
        .def("expectation", &State::expectation, py::arg("pauli"));
}
