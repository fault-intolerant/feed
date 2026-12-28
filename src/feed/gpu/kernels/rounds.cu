// Kernels that stay on the GPU for many rounds of work, for the single shots of the ensemble: a launch takes the
// host some microseconds, and as many again until the kernel runs, and meanwhile the memory of the GPU answers late.
// Compiled after bell.cu. See cpp/gpu/single_ensemble.cpp for the host side.
//
// The host rings with the serial number of a round. If the kernel is to leave after round n, `late[0]` is n + 1: apart
// from the bell, so that no round is missed. The first block watches this and tells the others through the memory of
// the GPU. A kernel that has waited or lived for too long leaves by itself, as long kernels keep the GPU from others.
// Either way it says so in `answer`, and only then another kernel may use the bell.

#define LIFE 100000000ll  // ns
#define SELDOM 16000ll     // ns between two looks at the bell while a team is at work

/// The number by which all stages know a round: it fits into 30 bits and is not 0.
__device__ __forceinline__ u32 number_of(long long serial) { return (u32)(serial % ((1 << 30) - 1)) + 1; }

/// Whether round a came after round b. 0: none.
__device__ __forceinline__ bool is_later(u32 a, u32 b) {
    constexpr u32 numbers = (1 << 30) - 1;
    const u32 since = (a + numbers - b) % numbers;
    return a && since && since < numbers / 2;
}

/// Whether the host has rung for another round than `serial`.
__device__ __forceinline__ bool is_past(const Relay* relay, long long serial) {
    return *(const volatile long long*)&relay->answer != serial;
}

/// One look at the bell, by one thread: the number that was rung after `serial`, or 0. After waiting since `start` for
/// too long it is the number to leave with, or what was rung in the last moment, and `closing` is set.
__device__ long long look_at(Bell* bell, long long serial, long long start, long long since, bool& closing) {
    volatile Bell* const host = bell;
    const long long last = host->late[0];
    long long rung = host->go;
    if (rung > serial) return rung;
    if (last == serial + 1) return -last;
    const long long now = time_ns();
    if (now - start < PATIENCE && now - since < LIFE) return 0;
    // The host looks at this after it has rung, and here the order is the other way round: at least one of the two
    // sees what the other has written.
    host->closing = serial + 1;
    __threadfence_system();
    closing = true;
    rung = host->go;
    return rung > serial ? rung : -(serial + 1);
}
/// The reads from the memory of the host by a kernel that waits make a team of blocks at work a quarter slower. So while
/// there is one, the next look comes later. teams: how many are at work, null for problems without them.
__device__ void hold_back(const u32* teams, long long& last) {
    if (!teams) return;
    while (*(const volatile u32*)teams && time_ns() - last < SELDOM) pause_for(REST);
    last = time_ns();
}

/// Passes it on to the other blocks, and to the host if it has to know.
__device__ void pass_on(Bell* bell, Relay* relay, long long rung, bool closing) {
    atomicExch((unsigned long long*)&relay->answer, (unsigned long long)rung);
    if (closing || rung < 0) {
        __threadfence_system();
        *(volatile long long*)&bell->answer = rung;
    }
}
/// Looks for that in another block: 0 if there is nothing yet. A block without a part in the round before may have
/// missed it. A block that has got onto the GPU late, as kernels of other decoders held the processors, may find that
/// the kernel is to leave already after a round: then it does that round first, as the host waits for its lanes. This
/// number is of its own kernel, as the next one with this relay is in the same stream. And if the block has a part in
/// the round, the host has not given the memory of the group to another round yet: is_done() needs the status of each
/// lane, which only the block of that lane writes, after its BP. A block without a part finds every board finished and
/// leaves.
__device__ long long hear(const Relay* relay, long long serial) {
    const long long rung = *(const volatile long long*)&relay->answer;
    if (llabs(rung) <= serial) return 0;
    __threadfence();
    return rung < 0 && -rung - 1 > serial ? -rung - 1 : rung;
}

/// Waits for a round after `serial` and sets serial to its number: false means to leave. For the whole block, which it
/// synchronizes. since: when the kernel began. meanwhile(): something else to do between two looks, false if there is
/// nothing.
template <typename Meanwhile>
__device__ bool next_round(Bell* bell, Relay* relay, long long& serial, long long since, const u32* teams,
                           Meanwhile meanwhile) {
    __shared__ long long heard;
    const long long start = time_ns();
    long long rung, last = 0;
    while (true) {
        __syncthreads();
        if (threadIdx.x == 0) {
            bool closing = false;
            if (blockIdx.x == 0) {
                hold_back(teams, last);
                rung = look_at(bell, serial, start, since, closing);
                __threadfence_system();  // what the host has written before `go` is loaded after it
                if (rung) pass_on(bell, relay, rung, closing);
            } else {
                rung = hear(relay, serial);
            }
            heard = rung;
        }
        __syncthreads();
        rung = heard;
        __syncthreads();
        if (rung) break;
        if (!meanwhile() && threadIdx.x == 0) pause_for(REST);
    }
    if (rung < 0) return false;
    serial = rung;
    return true;
}

/// The same, and brings COUNT words of 32 bits from the host. There each has the number of the round above it, so they
/// can be read together with the bell, which saves the time of a second look at the memory of the host. WIDE: threads.
template <int COUNT, int WIDE>
__device__ bool next_round(Bell* bell, Relay* relay, long long& serial, long long since, const u32* teams,
                           const u64* mail, u32* here) {
    __shared__ long long heard;
    constexpr int MANY = 4;
    const int t = threadIdx.x;
    if (blockIdx.x == 0) {
        const long long start = time_ns();
        bool closing = false;
        long long rung = 0, last = 0;
        while (true) {
            if (t == 0 && !rung) hold_back(teams, last);
            __syncthreads();
            u64 word[MANY];
#pragma unroll
            for (int k = 0; k < MANY; ++k)
                word[k] = t + k * WIDE < COUNT ? *(const volatile u64*)&mail[t + k * WIDE] : 0;
            if (t == 0) {
                if (!rung) rung = look_at(bell, serial, start, since, closing);
                heard = rung;
            }
            __syncthreads();
            const long long all = heard;
            if (all < 0) break;
            if (all > 0) {
                const u32 number = number_of(all);
                bool there = true;
#pragma unroll
                for (int k = 0; k < MANY; ++k)
                    if (t + k * WIDE < COUNT) there &= (u32)(word[k] >> 32) == number;
                if (__syncthreads_and(there)) {
#pragma unroll
                    for (int k = 0; k < MANY; ++k)
                        if (t + k * WIDE < COUNT) here[t + k * WIDE] = (u32)word[k];
                    for (int i = t + MANY * WIDE; i < COUNT; i += WIDE) {
                        u64 x;
                        do x = *(const volatile u64*)&mail[i];
                        while ((u32)(x >> 32) != number);
                        here[i] = (u32)x;
                    }
                    break;
                }
            } else {
                pause_for(REST);
            }
            __syncthreads();
        }
        __threadfence();
        __syncthreads();
        if (t == 0) pass_on(bell, relay, rung, closing);
    } else if (t == 0) {
        long long rung;
        while (!(rung = hear(relay, serial))) pause_for(REST);
        heard = rung;
    }
    __syncthreads();
    const long long rung = heard;
    __syncthreads();
    if (rung < 0) return false;
    serial = rung;
    return true;
}

