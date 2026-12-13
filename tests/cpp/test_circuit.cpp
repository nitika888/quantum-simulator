// C++-only tests for qsim::Circuit: build, validate, run, gate names.

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "circuit.hpp"
#include "state.hpp"

namespace {

using qsim::Circuit;
using qsim::Gate;
using qsim::Op;
using qsim::State;

TEST(Circuit, GateNamesRoundTrip) {
    const Gate all[] = {Gate::H,  Gate::X,  Gate::Y,     Gate::Z,    Gate::S,  Gate::T,
                        Gate::RX, Gate::RY, Gate::RZ,    Gate::PHASE, Gate::SWAP,
                        Gate::CX, Gate::CZ, Gate::MCX,   Gate::MCZ,  Gate::U};
    for (Gate g : all) {
        EXPECT_EQ(qsim::gate_from_name(qsim::gate_name(g)), g) << qsim::gate_name(g);
    }
    EXPECT_THROW(qsim::gate_from_name("foo"), std::invalid_argument);
}

TEST(Circuit, BuildingDoesNotSimulate) {
    Circuit c(3);
    c.h(0).cx(0, 1).cx(1, 2);
    EXPECT_EQ(c.size(), 3u);
    EXPECT_EQ(c.num_qubits(), 3);
}

// A circuit only records which State methods to call, so running it must
// give bit-for-bit the same amplitudes as calling them directly.
TEST(Circuit, RunMatchesDirectCallsExactly) {
    Circuit c(4);
    c.h(0).rx(1, 0.3).cx(0, 2).swap(1, 3).ccx(0, 1, 3).rz(2, -1.1).mcz({0, 1, 2}, 3).t(1);

    State via_circuit(4);
    c.run(via_circuit);

    State direct(4);
    direct.h(0);
    direct.rx(1, 0.3);
    direct.cx(0, 2);
    direct.swap(1, 3);
    direct.ccx(0, 1, 3);
    direct.rz(2, -1.1);
    direct.mcz({0, 1, 2}, 3);
    direct.t(1);

    EXPECT_EQ(via_circuit.amplitudes(), direct.amplitudes());
}

TEST(Circuit, CanBeRunMoreThanOnce) {
    Circuit c(3);
    c.h(0).cx(0, 1).ry(2, 0.7);
    State a(3), b(3);
    c.run(a);
    c.run(b);
    EXPECT_EQ(a.amplitudes(), b.amplitudes());
    EXPECT_EQ(c.size(), 3u);
}

TEST(Circuit, RunNeedsMatchingQubitCount) {
    Circuit c(2);
    c.h(0);
    State s(3);
    EXPECT_THROW(c.run(s), std::invalid_argument);
}

TEST(Circuit, InvalidOpsAreRejectedAndNotAdded) {
    const std::vector<Op> bad = {
        {Gate::H, {2}, {}, {}},           // qubit out of range
        {Gate::H, {-1}, {}, {}},          // negative qubit
        {Gate::H, {0, 1}, {}, {}},        // too many qubits
        {Gate::H, {0}, {0.3}, {}},        // unexpected angle
        {Gate::RX, {0}, {}, {}},          // missing angle
        {Gate::CX, {0}, {}, {}},          // needs 2 qubits
        {Gate::CX, {1, 1}, {}, {}},       // repeated qubit
        {Gate::MCX, {}, {}, {}},          // no target
        {Gate::MCZ, {0, 0}, {}, {}},      // repeated qubit
    };
    for (const Op& op : bad) {
        Circuit c(2);
        EXPECT_THROW(c.append(op), std::invalid_argument) << qsim::gate_name(op.gate);
        EXPECT_EQ(c.size(), 0u);
    }
}

TEST(Circuit, InvalidNumberOfQubitsThrows) {
    EXPECT_THROW(Circuit(0), std::invalid_argument);
    EXPECT_THROW(Circuit(State::kMaxQubits + 1), std::invalid_argument);
}

}  // namespace
