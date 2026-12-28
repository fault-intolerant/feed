// For kernels that are launched before their work is known, in single shots: a launch takes 14 us or more until the kernel
// runs, a kernel that is there already starts within 2 us. See rounds.cu, and cpp/gpu/single_bell.hpp for the host side.

struct Bell {  // page-locked, one cache line. The layout is repeated in single_bell.hpp
    long long go, closing, answer;
    long long late[5];  // the first: the round to leave after, plus 1
};
struct Relay {  // on the GPU
    long long answer;
};
#define PATIENCE 10000000ll  // ns. Not in clock cycles: they are ten times as long while the GPU is idle
#define REST 400  // clock cycles between two looks

__device__ void pause_for(int cycles) {
    const long long start = clock64();
    while (clock64() - start < cycles) {}
}

__device__ long long time_ns() {
    long long time;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(time));
    return time;
}

