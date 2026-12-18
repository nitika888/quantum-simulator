#include "state.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace qsim {

namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440;

#ifdef _OPENMP
// Gate loops use OpenMP threads only for states with at least this many
// amplitudes. Below it, starting the threads costs more than they save:
// benchmarks (benchmarks/results/thread_scaling) showed 2^14 and 2^15 got slower with threads,
// 2^16 broke even, and 2^17 and up got faster with both 6 and 18 threads.
constexpr std::size_t kParallelMinSize = std::size_t(1) << 17;
#endif
const cplx kI(0.0, 1.0);

// +1 if an even number of the bits set in `mask` are also set in `i`,
// -1 if an odd number are. This is the sign Z...Z puts on basis state |i>.
double parity_sign(std::size_t i, std::size_t mask) {
    std::size_t x=mask&i;
    int count=0;
    while(x>0)
    {
        if((x&1) ==1) // bit =1
        {
            count++;
        }
        x= x>>1;
    }
    if(count%2==0) return 1.0;
    else return -1.0;
}

}  // namespace

State::State(int n_qubits, std::uint64_t seed) : n_(n_qubits), rng_(seed) {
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

    // Threads are safe here: pair j reads and writes only psi_[i0] and
    // psi_[i1], and no two pairs share an index, so iterations never touch
    // the same amplitude.
#ifdef _OPENMP
#pragma omp parallel for if (psi_.size() >= kParallelMinSize)
#endif
    for (std::size_t j = 0; j < pairs; ++j) {
        const std::size_t i0 = ((j >> target) << (target + 1)) | (j & low_mask);
        const std::size_t i1 = i0 | bit;
        const cplx a = psi_[i0];
        const cplx b = psi_[i1];
        psi_[i0] = u[0] * a + u[1] * b;
        psi_[i1] = u[2] * a + u[3] * b;
    }
}

// Same loop as apply_1q, but skip pairs unless every control bit is 1.
// All controls are combined into one bit mask, so the check is a single AND
// however many controls there are. Control bits are identical in i0 and i1
// because no control equals the target.
void State::apply_multi_controlled_1q(const std::vector<int>& controls,
                                      int target, const Mat2& u) {
    check_qubit(target);
    std::size_t ctrl_mask = 0;
    for (int c : controls) {
        check_qubit(c);
        const std::size_t cb = std::size_t(1) << c;
        if (c == target) {
            throw std::invalid_argument("control and target must differ");
        }
        if (ctrl_mask & cb) {
            throw std::invalid_argument("control qubits must be distinct");
        }
        ctrl_mask |= cb;
    }

    const std::size_t pairs = std::size_t(1) << (n_ - 1);
    const std::size_t low_mask = (std::size_t(1) << target) - 1;
    const std::size_t bit = std::size_t(1) << target;

    // Same pairs as apply_1q (disjoint, so safe to split across threads);
    // skipping a pair with `continue` is fine inside a parallel loop.
#ifdef _OPENMP
#pragma omp parallel for if (psi_.size() >= kParallelMinSize)
#endif
    for (std::size_t j = 0; j < pairs; ++j) {
        const std::size_t i0 = ((j >> target) << (target + 1)) | (j & low_mask);
        if ((i0 & ctrl_mask) != ctrl_mask) continue;
        const std::size_t i1 = i0 | bit;
        const cplx a = psi_[i0];
        const cplx b = psi_[i1];
        psi_[i0] = u[0] * a + u[1] * b;
        psi_[i1] = u[2] * a + u[3] * b;
    }
}

void State::apply_controlled_1q(int control, int target, const Mat2& u) {
    apply_multi_controlled_1q({control}, target, u);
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
void State::ccx(int c0, int c1, int target) {
    apply_multi_controlled_1q({c0, c1}, target, {0.0, 1.0, 1.0, 0.0});
}
void State::mcx(const std::vector<int>& controls, int target) {
    apply_multi_controlled_1q(controls, target, {0.0, 1.0, 1.0, 0.0});
}
void State::mcz(const std::vector<int>& controls, int target) {
    apply_multi_controlled_1q(controls, target, {1.0, 0.0, 0.0, -1.0});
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
    // Only iterations with (bit a = 1, bit b = 0) write, each to itself and
    // its partner j (bit a = 0, bit b = 1). A partner never does any writing
    // of its own, so no two threads touch the same amplitude.
#ifdef _OPENMP
#pragma omp parallel for if (psi_.size() >= kParallelMinSize)
#endif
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

double State::prob_one(int q) const {
    check_qubit(q);
    const std::size_t bit = std::size_t(1) << q;
    double p = 0.0;
    for (std::size_t i = 0; i < psi_.size(); ++i) {
        if (i & bit) p += std::norm(psi_[i]);
    }
    return p;
}

// Outcome 1 if a uniform draw r in [0, 1) falls below P(1). Then zero the
// amplitudes that disagree with the outcome and rescale the rest by
// 1/sqrt(P(outcome)) so the state is normalized again.
int State::measure(int q) {
    const double p1 = prob_one(q);
    const double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng_);
    const int outcome = r < p1 ? 1 : 0;
    const double p = outcome ? p1 : 1.0 - p1;
    const double scale = 1.0 / std::sqrt(p);

    const std::size_t bit = std::size_t(1) << q;
    for (std::size_t i = 0; i < psi_.size(); ++i) {
        const int b = (i & bit) ? 1 : 0;
        psi_[i] = (b == outcome) ? psi_[i] * scale : cplx(0.0, 0.0);
    }
    return outcome;
}

// Inverse-CDF sampling: build the running sum of probabilities once, then
// each shot is a binary search for a uniform draw scaled to the total.
std::vector<std::uint64_t> State::sample(int shots) {
    if (shots < 0) throw std::invalid_argument("shots must be >= 0");
    std::vector<double> cdf(psi_.size());
    double total = 0.0;
    for (std::size_t i = 0; i < psi_.size(); ++i) {
        total += std::norm(psi_[i]);
        cdf[i] = total;
    }
    std::uniform_real_distribution<double> uni(0.0, total);
    std::vector<std::uint64_t> out(static_cast<std::size_t>(shots));
    for (auto& idx : out) {
        const auto it = std::upper_bound(cdf.begin(), cdf.end(), uni(rng_));
        // Rounding can put a draw at or past the last entry; clamp to it.
        idx = static_cast<std::uint64_t>(
            std::min<std::size_t>(it - cdf.begin(), cdf.size() - 1));
    }
    return out;
}

// A Pauli string P maps each basis state to one other basis state:
//   P|i> = i^{n_y} * (-1)^{popcount(i & z_mask)} * |i ^ x_mask>
// where x_mask marks the X and Y qubits (they flip the bit), z_mask marks the
// Z and Y qubits (they give a sign when the bit is 1), and Y = i X Z supplies
// one factor of i each. So <psi|P|psi> is a single pass over the amplitudes,
// with no copy of the state and no gates applied.
double State::expectation(const std::string& pauli) const {
    if (static_cast<int>(pauli.size()) != n_) {
        throw std::invalid_argument("Pauli string needs one character per qubit (" +
                                    std::to_string(n_) + ")");
    }
    std::size_t x_mask = 0, z_mask = 0;
    int n_y = 0;
    for (int k = 0; k < n_; ++k) {
        const char c = pauli[pauli.size() - 1 - k];  // rightmost = qubit 0
        const std::size_t bit = std::size_t(1) << k;
        switch (c) {
            case 'I': break;
            case 'X': x_mask |= bit; break;
            case 'Z': z_mask |= bit; break;
            case 'Y': x_mask |= bit; z_mask |= bit; ++n_y; break;
            default:
                throw std::invalid_argument(std::string("invalid Pauli character '") +
                                            c + "'; use I, X, Y or Z");
        }
    }

    cplx sum(0.0, 0.0);
    for (std::size_t i = 0; i < psi_.size(); ++i) {
        sum += std::conj(psi_[i ^ x_mask]) * parity_sign(i, z_mask) * psi_[i];
    }
    static const cplx kIPow[4] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
    return (kIPow[n_y % 4] * sum).real();
}

}  // namespace qsim
