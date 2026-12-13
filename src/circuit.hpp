#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "state.hpp"

namespace qsim {

// Every gate a circuit can hold. Named gates (not raw matrices) so a circuit
// can be drawn, serialized, and later given per-gate fast paths. Gate::U is
// the escape hatch for an arbitrary 2x2 matrix.
enum class Gate {
    H, X, Y, Z, S, T,      // 1 qubit, no parameters
    RX, RY, RZ, PHASE,     // 1 qubit, 1 angle
    SWAP, CX, CZ,          // exactly 2 qubits
    MCX, MCZ,              // 1+ qubits: controls..., target
    U,                     // 1+ qubits: controls..., target; uses Op::u
};

// Lowercase names used in JSON and Python: "h", "rx", "mcx", "u", ...
const char* gate_name(Gate g);
Gate gate_from_name(const std::string& name);  // throws on unknown name

struct Op {
    Gate gate;
    // For controlled gates the controls come first and the target is last.
    // CX / CZ: {control, target}. SWAP: {a, b}.
    std::vector<int> qubits;
    std::vector<double> params;  // angles in radians (RX, RY, RZ, PHASE)
    Mat2 u{};                    // only used by Gate::U
};

// An ordered list of ops on a fixed number of qubits. Building a circuit does
// no simulation; run() applies it to a State. The same circuit can be run any
// number of times, serialized, or (later) handed to another backend.
class Circuit {
public:
    explicit Circuit(int n_qubits);

    int num_qubits() const { return n_; }
    std::size_t size() const { return ops_.size(); }
    const std::vector<Op>& ops() const { return ops_; }

    // Checks the op (see validate) and adds it. On error nothing is added.
    Circuit& append(Op op);

    // Builders. Each returns *this so calls chain: c.h(0).cx(0, 1).
    Circuit& h(int q) { return append({Gate::H, {q}, {}, {}}); }
    Circuit& x(int q) { return append({Gate::X, {q}, {}, {}}); }
    Circuit& y(int q) { return append({Gate::Y, {q}, {}, {}}); }
    Circuit& z(int q) { return append({Gate::Z, {q}, {}, {}}); }
    Circuit& s(int q) { return append({Gate::S, {q}, {}, {}}); }
    Circuit& t(int q) { return append({Gate::T, {q}, {}, {}}); }
    Circuit& rx(int q, double th) { return append({Gate::RX, {q}, {th}, {}}); }
    Circuit& ry(int q, double th) { return append({Gate::RY, {q}, {th}, {}}); }
    Circuit& rz(int q, double th) { return append({Gate::RZ, {q}, {th}, {}}); }
    Circuit& phase(int q, double th) { return append({Gate::PHASE, {q}, {th}, {}}); }
    Circuit& swap(int a, int b) { return append({Gate::SWAP, {a, b}, {}, {}}); }
    Circuit& cx(int c, int t) { return append({Gate::CX, {c, t}, {}, {}}); }
    Circuit& cz(int c, int t) { return append({Gate::CZ, {c, t}, {}, {}}); }
    Circuit& ccx(int c0, int c1, int t) { return append({Gate::MCX, {c0, c1, t}, {}, {}}); }
    Circuit& mcx(std::vector<int> controls, int target);
    Circuit& mcz(std::vector<int> controls, int target);
    Circuit& u(std::vector<int> controls, int target, const Mat2& m);

    // Applies every op in order. The state must have the same qubit count.
    void run(State& state) const;

private:
    // Throws std::invalid_argument if `op` can't be applied to n_ qubits.
    void validate(const Op& op) const;

    int n_;
    std::vector<Op> ops_;
};

}  // namespace qsim
