#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace qsim {

using cplx = std::complex<double>;

// Row-major 2x2 matrix: {u00, u01, u10, u11}.
using Mat2 = std::array<cplx, 4>;

// Dense statevector of n qubits (2^n complex amplitudes).
//
// Convention: qubit 0 is the least significant bit of the amplitude index.
// So for n = 3, index 0b100 = 4 is the basis state with qubit 2 = 1 and
// qubits 0, 1 = 0. This must never change; every test relies on it.
class State {
public:
    static constexpr int kMaxQubits = 30;

    // Initializes to |0...0>. `seed` drives measure() and sample(); pass the
    // same seed to get the same outcomes.
    explicit State(int n_qubits, std::uint64_t seed = 0);

    int num_qubits() const { return n_; }
    std::size_t size() const { return psi_.size(); }
    const std::vector<cplx>& amplitudes() const { return psi_; }

    // Generic gates: the 2x2 matrix u acts on `target`.
    void apply_1q(int target, const Mat2& u);
    // u acts on `target` only where `control` is 1.
    void apply_controlled_1q(int control, int target, const Mat2& u);
    // u acts on `target` only where every qubit in `controls` is 1.
    // Controls must be distinct and differ from target; an empty list means
    // no condition (same as apply_1q).
    void apply_multi_controlled_1q(const std::vector<int>& controls, int target,
                                   const Mat2& u);

    // Convenience gates built on the two functions above.
    void h(int q);
    void x(int q);
    void y(int q);
    void z(int q);
    void s(int q);
    void t(int q);
    void cx(int control, int target);
    void cz(int control, int target);
    void ccx(int c0, int c1, int target);  // Toffoli
    void mcx(const std::vector<int>& controls, int target);
    void mcz(const std::vector<int>& controls, int target);

    // Parametrized single-qubit gates (theta in radians).
    void rx(int q, double theta);
    void ry(int q, double theta);
    void rz(int q, double theta);
    void phase(int q, double theta);  // diag(1, e^{i theta})

    // Exchange the states of qubits a and b.
    void swap(int a, int b);

    // |amplitude|^2 for every basis state.
    std::vector<double> probabilities() const;

    // Probability that measuring qubit q gives 1 (does not change the state).
    double prob_one(int q) const;

    // Measure qubit q in the Z basis: returns 0 or 1, collapses the state
    // onto that outcome and renormalizes.
    int measure(int q);

    // Draw `shots` basis-state indices from the current distribution without
    // changing the state (as if re-running the circuit and measuring all qubits).
    std::vector<std::uint64_t> sample(int shots);

    // <psi| P |psi> for a Pauli string such as "XIZ". One character per qubit
    // (I, X, Y or Z), written like a ket: the RIGHTMOST character acts on
    // qubit 0. So "ZII" is Z on qubit 2. Always real, between -1 and 1.
    double expectation(const std::string& pauli) const;

    void seed(std::uint64_t s) { rng_.seed(s); }

private:
    void check_qubit(int q) const;

    int n_;
    std::vector<cplx> psi_;
    std::mt19937_64 rng_;
};

}  // namespace qsim
