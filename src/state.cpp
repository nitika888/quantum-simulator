#include "state.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace qsim {

namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440;
const cplx kI(0.0, 1.0);

}  // namespace

State::State(int n_qubits) : n_(n_qubits) {
    if (n_qubits < 1 || n_qubits > kMaxQubits) {
        throw std::invalid_argument("n_qubits must be between 1 and " +
                                    std::to_string(kMaxQubits));
    }
    psi_.assign(std::size_t(1) << n_qubits, cplx(0.0, 0.0));
    psi_[0] = cplx(1.0, 0.0);
}

void State::check_qubit(int q) const {
    if (q < 0 || q >= n_) {
        throw std::invalid_argument("qubit index " + std::to_string(q) +
                                    " out of range for " + std::to_string(n_) +
                                    " qubits");
    }
}

// A single-qubit gate on qubit k pairs up amplitudes whose indices differ
// only in bit k, and applies the 2x2 matrix to each pair. There are 2^(n-1)
// such pairs. For pair number j, index i0 is j with a 0 inserted at bit k.
void State::apply_1q(int target, const Mat2& u) {
    check_qubit(target);
    const std::size_t pairs = std::size_t(1) << (n_ - 1);
    const std::size_t low_mask = (std::size_t(1) << target) - 1;
    const std::size_t bit = std::size_t(1) << target;

    for (std::size_t j = 0; j < pairs; ++j) {
        const std::size_t i0 = ((j >> target) << (target + 1)) | (j & low_mask);
        const std::size_t i1 = i0 | bit;
        const cplx a = psi_[i0];
        const cplx b = psi_[i1];
        psi_[i0] = u[0] * a + u[1] * b;
        psi_[i1] = u[2] * a + u[3] * b;
    }
}

// Same loop, but skip pairs where the control bit is 0. The control bit is
// identical in i0 and i1 because control != target.
void State::apply_controlled_1q(int control, int target, const Mat2& u) {
    check_qubit(control);
    check_qubit(target);
    if (control == target) {
        throw std::invalid_argument("control and target must differ");
    }
    const std::size_t pairs = std::size_t(1) << (n_ - 1);
    const std::size_t low_mask = (std::size_t(1) << target) - 1;
    const std::size_t bit = std::size_t(1) << target;
    const std::size_t ctrl_bit = std::size_t(1) << control;

    for (std::size_t j = 0; j < pairs; ++j) {
        const std::size_t i0 = ((j >> target) << (target + 1)) | (j & low_mask);
        if ((i0 & ctrl_bit) == 0) continue;
        const std::size_t i1 = i0 | bit;
        const cplx a = psi_[i0];
        const cplx b = psi_[i1];
        psi_[i0] = u[0] * a + u[1] * b;
        psi_[i1] = u[2] * a + u[3] * b;
    }
}

void State::h(int q) {
    apply_1q(q, {kInvSqrt2, kInvSqrt2, kInvSqrt2, -kInvSqrt2});
}
void State::x(int q) { apply_1q(q, {0.0, 1.0, 1.0, 0.0}); }
void State::y(int q) { apply_1q(q, {0.0, -kI, kI, 0.0}); }
void State::z(int q) { apply_1q(q, {1.0, 0.0, 0.0, -1.0}); }
void State::s(int q) { apply_1q(q, {1.0, 0.0, 0.0, kI}); }
void State::t(int q) {
    apply_1q(q, {1.0, 0.0, 0.0, cplx(kInvSqrt2, kInvSqrt2)});
}
void State::cx(int control, int target) {
    apply_controlled_1q(control, target, {0.0, 1.0, 1.0, 0.0});
}
void State::cz(int control, int target) {
    apply_controlled_1q(control, target, {1.0, 0.0, 0.0, -1.0});
}

// Rx(t) = [[cos(t/2), -i sin(t/2)], [-i sin(t/2), cos(t/2)]]
void State::rx(int q, double theta) {
    const double c = std::cos(theta / 2.0);
    const double s = std::sin(theta / 2.0);
    apply_1q(q, {c, -kI * s, -kI * s, c});
}

// Ry(t) = [[cos(t/2), -sin(t/2)], [sin(t/2), cos(t/2)]]
void State::ry(int q, double theta) {
    const double c = std::cos(theta / 2.0);
    const double s = std::sin(theta / 2.0);
    apply_1q(q, {c, -s, s, c});
}

// Rz(t) = diag(e^{-it/2}, e^{+it/2})
void State::rz(int q, double theta) {
    apply_1q(q, {std::polar(1.0, -theta / 2.0), 0.0, 0.0,
                 std::polar(1.0, theta / 2.0)});
}

// phase(t) = diag(1, e^{it}); phase(pi) = Z, phase(pi/2) = S, phase(pi/4) = T.
void State::phase(int q, double theta) {
    apply_1q(q, {1.0, 0.0, 0.0, std::polar(1.0, theta)});
}

// Swap exchanges amplitudes whose indices have bit a = 1, bit b = 0 with the
// partner that has bit a = 0, bit b = 1. Indices where the two bits are equal
// stay put. Selecting only the (a=1, b=0) member of each pair visits every
// pair exactly once.
void State::swap(int a, int b) {
    check_qubit(a);
    check_qubit(b);
    if (a == b) {
        throw std::invalid_argument("swap qubits must differ");
    }
    const std::size_t bit_a = std::size_t(1) << a;
    const std::size_t bit_b = std::size_t(1) << b;
    for (std::size_t i = 0; i < psi_.size(); ++i) {
        if ((i & bit_a) != 0 && (i & bit_b) == 0) {
            const std::size_t j = (i ^ bit_a) | bit_b;
            std::swap(psi_[i], psi_[j]);
        }
    }
}

std::vector<double> State::probabilities() const {
    std::vector<double> p(psi_.size());
    for (std::size_t i = 0; i < psi_.size(); ++i) p[i] = std::norm(psi_[i]);
    return p;
}

}  // namespace qsim
