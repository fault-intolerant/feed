#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <vector>

#include "../sparse_lines.hpp"

namespace feed::atom_loss {

/// The order is that of _OPS in simulator.py.
enum class SimOp : int {
    R,
    RX,
    CX,
    X_ERROR,
    Z_ERROR,
    DEPOLARIZE1,
    DEPOLARIZE2,
    LOSS1,
    LOSS2,
    M,
    MX
};

struct SimInstruction {
    SimOp op;
    bool flags_loss;   // a readout that also says whether the atoms are there
    int number;        // in the circuit
    int first, count;  // its targets
    double arg, arg2;
};

struct SimCircuit {
    int num_qubits = 0, num_measurements = 0, num_flags = 0;
    bool random_if_lost = false;  // the result of a lost atom, otherwise it is 0
    std::vector<SimInstruction> instructions;
    std::vector<int> targets;
    /// What a shot gives: the detectors, those of the second sector, and the observables. Each one
    /// is the parity of the measurements in one line.
    std::array<int, 3> num_parities{};
    SparseLines parities;

    /// Throws std::invalid_argument if a number is out of range.
    void check() const;
};

/// Every result has one row for each shot. onsets: for every flag the instruction that lost the
/// atom, or -1. Null if they are not wanted.
struct SimResults {
    std::array<uint8_t*, 3> parities;
    uint8_t* flags;
    int32_t* onsets;
};

/// The shots depend on the seed, not on the number of threads. Ends early once keep_going, which
/// only the calling thread asks, returns false.
void simulate(const SimCircuit& circuit, int shots, uint64_t seed, int threads,
              const SimResults& out, const std::function<bool()>& keep_going);

}  // namespace feed::atom_loss
