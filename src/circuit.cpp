#include "circuit.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace qsim {

namespace {

struct NameEntry {
    Gate gate;
    const char* name;
};

constexpr NameEntry kNames[] = {
    {Gate::H, "h"},       {Gate::X, "x"},         {Gate::Y, "y"},
    {Gate::Z, "z"},       {Gate::S, "s"},         {Gate::T, "t"},
    {Gate::RX, "rx"},     {Gate::RY, "ry"},       {Gate::RZ, "rz"},
    {Gate::PHASE, "phase"}, {Gate::SWAP, "swap"}, {Gate::CX, "cx"},
    {Gate::CZ, "cz"},     {Gate::MCX, "mcx"},     {Gate::MCZ, "mcz"},
    {Gate::U, "u"},
};

std::vector<int> controls_of(const Op& op) {
    return {op.qubits.begin(), op.qubits.end() - 1};
}

}  // namespace

const char* gate_name(Gate g) {
    for (const auto& e : kNames) {
        if (e.gate == g) return e.name;
    }
    throw std::invalid_argument("unknown gate enum value");
}

Gate gate_from_name(const std::string& name) {
    for (const auto& e : kNames) {
        if (name == e.name) return e.gate;
    }
    throw std::invalid_argument("unknown gate '" + name + "'");
}

Circuit::Circuit(int n_qubits) : n_(n_qubits) {
    if (n_qubits < 1 || n_qubits > State::kMaxQubits) {
        throw std::invalid_argument("n_qubits must be between 1 and " +
                                    std::to_string(State::kMaxQubits));
    }
}

void Circuit::validate(const Op& op) const {
    std::size_t min_qubits;
    std::size_t max_qubits;
    std::size_t n_params;
    switch(op.gate)
    {
        case Gate::H: 
        case Gate::X:
        case Gate::Y: 
        case Gate::Z:
        case Gate::S:
        case Gate::T:
           {
            min_qubits=1;
            max_qubits=1;
            n_params=0;
            break;
           }

        case Gate::RX:
        case Gate::RY:
        case Gate::RZ:
        case Gate::PHASE:

           {
            min_qubits=1;
            max_qubits=1;
            n_params=1;
            break;
           }

        case Gate::SWAP:
        case Gate::CX:
        case Gate::CZ:
        {
            min_qubits=2;
            max_qubits=2;
            n_params=0;
            break;
        }
        case Gate::MCX: 
        case Gate::MCZ:
        case Gate::U:
        {
            min_qubits=1;
            max_qubits=SIZE_MAX;
            n_params=0;
            break;
        }
        default: throw  std::invalid_argument("Invalid gate");

    }

    if(op.qubits.size()<min_qubits || op.qubits.size() > max_qubits) throw  std::invalid_argument("Invalid number of qubits");
    if(op.params.size()!=n_params) throw  std::invalid_argument("Invalid number of parameters");
    std::size_t mask=0;
    for(int q: op.qubits)
    {
        if(q<0 || q>=n_)
        {
            throw  std::invalid_argument("Qubit index out of range");
        }

     std::size_t bit = 1ULL << q; // bit with 1 adn position q

    if (mask & bit)
    {
        throw std::invalid_argument("Duplicate qubit");
    }

    mask |= bit;
    }
}   
   

Circuit& Circuit::append(Op op) {
    validate(op);
    ops_.push_back(std::move(op));
    return *this;
}

Circuit& Circuit::mcx(std::vector<int> controls, int target) {
    controls.push_back(target);
    return append({Gate::MCX, std::move(controls), {}, {}});
}

Circuit& Circuit::mcz(std::vector<int> controls, int target) {
    controls.push_back(target);
    return append({Gate::MCZ, std::move(controls), {}, {}});
}

Circuit& Circuit::u(std::vector<int> controls, int target, const Mat2& m) {
    controls.push_back(target);
    return append({Gate::U, std::move(controls), {}, m});
}

void Circuit::run(State& state) const {
    if (state.num_qubits() != n_) {
        throw std::invalid_argument(
            "circuit has " + std::to_string(n_) + " qubits but state has " +
            std::to_string(state.num_qubits()));
    }
    for (const Op& op : ops_) {
        const auto& q = op.qubits;
        switch (op.gate) {
            case Gate::H: state.h(q[0]); break;
            case Gate::X: state.x(q[0]); break;
            case Gate::Y: state.y(q[0]); break;
            case Gate::Z: state.z(q[0]); break;
            case Gate::S: state.s(q[0]); break;
            case Gate::T: state.t(q[0]); break;
            case Gate::RX: state.rx(q[0], op.params[0]); break;
            case Gate::RY: state.ry(q[0], op.params[0]); break;
            case Gate::RZ: state.rz(q[0], op.params[0]); break;
            case Gate::PHASE: state.phase(q[0], op.params[0]); break;
            case Gate::SWAP: state.swap(q[0], q[1]); break;
            case Gate::CX: state.cx(q[0], q[1]); break;
            case Gate::CZ: state.cz(q[0], q[1]); break;
            case Gate::MCX: state.mcx(controls_of(op), q.back()); break;
            case Gate::MCZ: state.mcz(controls_of(op), q.back()); break;
            case Gate::U:
                state.apply_multi_controlled_1q(controls_of(op), q.back(), op.u);
                break;
        }
    }
}

}  // namespace qsim
