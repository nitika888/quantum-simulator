#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>

#include "circuit.hpp"
#include "state.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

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

// Ops cross into Python as plain dicts so json.dumps works directly:
//   {"gate": "rz", "qubits": [2], "params": [0.7]}
//   {"gate": "u", "qubits": [0, 1], "params": [], "matrix": [[re, im] x 4]}
// The matrix is row-major {u00, u01, u10, u11}, each as [real, imag].
py::dict op_to_dict(const Op& op) {
    py::dict d;
    d["gate"] = gate_name(op.gate);
    d["qubits"] = op.qubits;
    d["params"] = op.params;
    if (op.gate == Gate::U) {
        py::list m;
        for (const cplx& z : op.u) {
            py::list pair;  // a list, not a tuple, so it equals its JSON round trip
            pair.append(z.real());
            pair.append(z.imag());
            m.append(pair);
        }
        d["matrix"] = m;
    }
    return d;
}

Op op_from_dict(const py::dict& d) {
    Op op;
    op.gate = gate_from_name(d["gate"].cast<std::string>());
    op.qubits = d["qubits"].cast<std::vector<int>>();
    if (d.contains("params")) op.params = d["params"].cast<std::vector<double>>();
    if (op.gate == Gate::U) {
        if (!d.contains("matrix")) throw std::invalid_argument("gate 'u' needs a matrix");
        const auto m = d["matrix"].cast<std::vector<std::vector<double>>>();
        if (m.size() != 4) throw std::invalid_argument("matrix needs 4 entries");
        for (std::size_t k = 0; k < 4; ++k) {
            if (m[k].size() != 2) throw std::invalid_argument("matrix entries are [re, im]");
            op.u[k] = cplx(m[k][0], m[k][1]);
        }
    }
    return op;
}

}  // namespace

PYBIND11_MODULE(qsim, m) {
    m.doc() = "Own CPU statevector quantum simulator (qubit 0 = least significant bit).";

    // Private helper for the benchmark: was this module compiled with OpenMP,
    // and how many threads does a parallel region really start? Reporting
    // the real count makes a silent single-threaded fallback obvious.
    m.def("_build_info", []() {
        py::dict info;
#ifdef _OPENMP
        int threads = 1;
#pragma omp parallel
        {
#pragma omp single
            threads = omp_get_num_threads();
        }
        info["openmp"] = true;
        info["threads"] = threads;
#else
        info["openmp"] = false;
        info["threads"] = 1;
#endif
        return info;
    });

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

    // Builder methods return the circuit itself so calls chain in Python too:
    //   qsim.Circuit(3).h(0).cx(0, 1).cx(1, 2)
    constexpr auto chain = py::return_value_policy::reference_internal;
    py::class_<Circuit>(m, "Circuit")
        .def(py::init<int>(), py::arg("n_qubits"))
        .def_property_readonly("n_qubits", &Circuit::num_qubits)
        .def("__len__", &Circuit::size)
        .def("h", &Circuit::h, py::arg("q"), chain)
        .def("x", &Circuit::x, py::arg("q"), chain)
        .def("y", &Circuit::y, py::arg("q"), chain)
        .def("z", &Circuit::z, py::arg("q"), chain)
        .def("s", &Circuit::s, py::arg("q"), chain)
        .def("t", &Circuit::t, py::arg("q"), chain)
        .def("rx", &Circuit::rx, py::arg("q"), py::arg("theta"), chain)
        .def("ry", &Circuit::ry, py::arg("q"), py::arg("theta"), chain)
        .def("rz", &Circuit::rz, py::arg("q"), py::arg("theta"), chain)
        .def("phase", &Circuit::phase, py::arg("q"), py::arg("theta"), chain)
        .def("swap", &Circuit::swap, py::arg("a"), py::arg("b"), chain)
        .def("cx", &Circuit::cx, py::arg("control"), py::arg("target"), chain)
        .def("cz", &Circuit::cz, py::arg("control"), py::arg("target"), chain)
        .def("ccx", &Circuit::ccx, py::arg("c0"), py::arg("c1"), py::arg("target"), chain)
        .def("mcx", &Circuit::mcx, py::arg("controls"), py::arg("target"), chain)
        .def("mcz", &Circuit::mcz, py::arg("controls"), py::arg("target"), chain)
        .def("u",
             [](Circuit& c, std::vector<int> controls, int target,
                const ComplexMatrix& m) -> Circuit& {
                 return c.u(std::move(controls), target, to_mat2(m));
             },
             py::arg("controls"), py::arg("target"), py::arg("matrix"), chain)
        .def("append",
             [](Circuit& c, const py::dict& d) -> Circuit& {
                 return c.append(op_from_dict(d));
             },
             py::arg("op"), chain)
        .def("run", &Circuit::run, py::arg("state"))
        .def("simulate",
             [](const Circuit& c, std::uint64_t seed) {
                 State s(c.num_qubits(), seed);
                 c.run(s);
                 return s;
             },
             py::arg("seed") = 0, "Run on a fresh |0...0> state and return it.")
        .def("to_ops",
             [](const Circuit& c) {
                 py::list out;
                 for (const Op& op : c.ops()) out.append(op_to_dict(op));
                 return out;
             })
        .def_static("from_ops",
                    [](int n_qubits, const py::list& ops) {
                        Circuit c(n_qubits);
                        for (const auto& item : ops) c.append(op_from_dict(item.cast<py::dict>()));
                        return c;
                    },
                    py::arg("n_qubits"), py::arg("ops"));
}
