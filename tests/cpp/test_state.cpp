// C++-only tests for qsim::State: no Python, no NumPy.
//
// Expected values are worked out by hand (Bell, GHZ, basis states), so these
// tests can run anywhere the core compiles, including the Phase 2 WASM build.
// The NumPy oracle tests in tests/*.py remain the main check of correctness.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <random>
#include <stdexcept>
#include <vector>

#include "state.hpp"

namespace {

using qsim::cplx;
using qsim::State;

constexpr double kTol = 1e-12;
const double kInvSqrt2 = 1.0 / std::sqrt(2.0);

double norm_squared(const State& s) {
    double total = 0.0;
    for (const cplx& a : s.amplitudes()) total += std::norm(a);
    return total;
}

// Expect `s` to be exactly the basis state |index> (up to rounding).
void expect_basis_state(const State& s, std::size_t index) {
    const auto& a = s.amplitudes();
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_NEAR(std::abs(a[i]), i == index ? 1.0 : 0.0, kTol) << "index " << i;
    }
}

TEST(State, StartsInAllZeros) {
    State s(3);
    EXPECT_EQ(s.num_qubits(), 3);
    EXPECT_EQ(s.size(), 8u);
    expect_basis_state(s, 0);
}

TEST(State, QubitZeroIsLeastSignificantBit) {
    State a(3);
    a.x(0);  // |001>
    expect_basis_state(a, 0b001);

    State b(3);
    b.x(2);  // |100>
    expect_basis_state(b, 0b100);
}

TEST(State, BellPair) {
    State s(2);
    s.h(0);
    s.cx(0, 1);  // (|00> + |11>) / sqrt(2)
    const auto& a = s.amplitudes();
    EXPECT_NEAR(a[0].real(), kInvSqrt2, kTol);
    EXPECT_NEAR(a[3].real(), kInvSqrt2, kTol);
    EXPECT_NEAR(std::abs(a[1]), 0.0, kTol);
    EXPECT_NEAR(std::abs(a[2]), 0.0, kTol);
}

TEST(State, GhzOnFiveQubits) {
    State s(5);
    s.h(0);
    for (int q = 0; q < 4; ++q) s.cx(q, q + 1);
    const auto& a = s.amplitudes();
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double expected = (i == 0 || i == 31) ? kInvSqrt2 : 0.0;
        EXPECT_NEAR(std::abs(a[i]), expected, kTol) << "index " << i;
    }
}

TEST(State, HadamardTwiceIsIdentity) {
    State s(2);
    s.x(1);
    s.h(0);
    s.h(0);
    expect_basis_state(s, 0b10);
}

TEST(State, SwapMovesBasisState) {
    State s(3);
    s.x(0);       // |001>
    s.swap(0, 2); // |100>
    expect_basis_state(s, 0b100);
}

TEST(State, ToffoliFlipsTargetOnlyWhenBothControlsAreOne) {
    for (std::size_t start = 0; start < 8; ++start) {
        State s(3);
        for (int q = 0; q < 3; ++q) {
            if (start >> q & 1) s.x(q);
        }
        s.ccx(0, 1, 2);
        const std::size_t expected = (start & 0b011) == 0b011 ? start ^ 0b100 : start;
        expect_basis_state(s, expected);
    }
}

// A random circuit must keep the total probability at 1. Run on 10 qubits
// (single-threaded) and 18 qubits (above the OpenMP threshold), so both
// paths are covered when the build has OpenMP.
void check_norm_preserved(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qubit(0, n - 1);
    std::uniform_real_distribution<double> angle(-3.14, 3.14);
    State s(n);
    for (int g = 0; g < 60; ++g) {
        const int a = qubit(rng);
        int b = qubit(rng);
        if (b == a) b = (a + 1) % n;
        switch (g % 6) {
            case 0: s.h(a); break;
            case 1: s.rx(a, angle(rng)); break;
            case 2: s.ry(a, angle(rng)); break;
            case 3: s.cx(a, b); break;
            case 4: s.swap(a, b); break;
            case 5: s.t(a); break;
        }
    }
    EXPECT_NEAR(norm_squared(s), 1.0, 1e-10) << n << " qubits";
}

TEST(State, NormPreservedSmall) { check_norm_preserved(10, 1); }
TEST(State, NormPreservedAboveThreadThreshold) { check_norm_preserved(18, 2); }

TEST(State, MeasureIsReproducibleWithSameSeed) {
    State a(4, 123), b(4, 123);
    for (State* s : {&a, &b}) {
        for (int q = 0; q < 4; ++q) s->h(q);
    }
    for (int q = 0; q < 4; ++q) EXPECT_EQ(a.measure(q), b.measure(q));
}

TEST(State, BellPairMeasurementsAgree) {
    for (std::uint64_t seed = 0; seed < 20; ++seed) {
        State s(2, seed);
        s.h(0);
        s.cx(0, 1);
        EXPECT_EQ(s.measure(0), s.measure(1)) << "seed " << seed;
    }
}

TEST(State, SampleOnlyReturnsPossibleStates) {
    State s(3, 7);
    s.h(0);
    s.cx(0, 2);  // only |000> and |101> are possible
    for (std::uint64_t idx : s.sample(1000)) {
        EXPECT_TRUE(idx == 0b000 || idx == 0b101) << "got " << idx;
    }
}

TEST(State, ExpectationOnBellPair) {
    State s(2);
    s.h(0);
    s.cx(0,1);
    EXPECT_NEAR(s.expectation("ZZ"), 1.0 , kTol);
    EXPECT_NEAR(s.expectation("XX"), 1.0 , kTol);
    EXPECT_NEAR(s.expectation("YY"), -1.0 , kTol);
    EXPECT_NEAR(s.expectation("ZI"), 0.0 , kTol);
    EXPECT_NEAR(s.expectation("IZ"), 0.0 , kTol);
}

TEST(State, InvalidInputsThrow) {
    EXPECT_THROW(State(0), std::invalid_argument);
    State s(2);
    EXPECT_THROW(s.h(2), std::invalid_argument);
    EXPECT_THROW(s.cx(1, 1), std::invalid_argument);
    EXPECT_THROW(s.swap(0, 0), std::invalid_argument);
    EXPECT_THROW(s.mcx({0, 0}, 1), std::invalid_argument);
    EXPECT_THROW(s.expectation("Z"), std::invalid_argument);   // wrong length
    EXPECT_THROW(s.expectation("ZQ"), std::invalid_argument);  // bad character
    EXPECT_THROW(s.sample(-1), std::invalid_argument);
}

}  // namespace
