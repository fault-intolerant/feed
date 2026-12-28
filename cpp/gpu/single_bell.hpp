// What the schedules of single shots (single_ensemble.cpp, single_estimate.cpp) have in common: launches,
// polling of page-locked memory, and the bells of kernels that wait (kernels/bell.cu).

#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__)
#include <immintrin.h>
static inline void relax() { _mm_pause(); }
#else
static inline void relax() { std::atomic_signal_fence(std::memory_order_seq_cst); }
#endif

// of the CUDA driver, given by their addresses, so that no headers are needed
using Launch = int (*)(void* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                       unsigned shared, void* stream, void** parameters, void** extra);
using Query = int (*)(void* stream);

struct Bell {  // starts a kernel that is on the GPU already. The layout is repeated in single_estimate.py
    int64_t go, closing, answer;
    int64_t late[5];  // the first: the round to leave after, plus 1
};

namespace {

template <typename T>
T load(const T* x) {
    return __atomic_load_n(x, __ATOMIC_ACQUIRE);
}

/// An argument of a kernel.
template <typename T>
void put(uint8_t* args, int64_t at, T value) {
    std::memcpy(args + at, &value, sizeof(T));
}

}  // namespace
