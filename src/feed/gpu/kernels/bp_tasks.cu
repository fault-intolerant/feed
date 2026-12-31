// The BP runs of the ensemble: normalized min-sum by checks in layers, with memory, chains of runs and a patience.
// The numbers are those of cpp/lane_bp.cpp with the checks in the order of the layers, bit for bit if REAL, POSTERIOR
// and HISTORY are float and COMPACT and HALVES are 0. See ../ensemble_bp.py for the tables, tests/gpu/check_serial.cpp
// for the same in plain C++, and tests/gpu/test_ensemble_bp.py for the steps with HALVES in NumPy.
//
// A block decodes one lane after another. The checks of a layer share no column. They are divided into tasks for a
// warp: a task is some checks of similar weight, each with 1 << log neighbouring threads that have up to W edges each.
// Every warp has a program, the list of its tasks, and between two layers all warps wait for each other.
//
// Loads from the L2 cache take longer than the arithmetic of a task, so what a lane needs most often is in shared
// memory: the posteriors, then as far as there is room the messages, the sums of the posteriors, and the last
// posteriors for the memory (NEAR_...).
//
// Defined by ensemble_bp.py: M checks, N columns, 2 * DEGREE_WORDS checks per column at most; NONE, the slot of no
// edge; ALL and ALL_WORDS, the columns of the whole problem and words of so many bits; FIXED, the columns that BP does
// not see as their values are known; MEMORY (0 or 1); CHAINS, 0 for none. THREADS; TOGETHER, blocks per processor;
// TASKS, the most of a warp; KINDS(f), f(k, W) for each kind k of tasks; WIDTH, the largest W; GROUP, edges per load;
// SIZES, the checks with their padding; PART and LEAST_BITS, for the messages without HALVES; SUM_UNIT, of the sums.
// TIER, the slots with posteriors in shared memory, N + 1 for all; ROOM, bytes of shared memory, and AT_..., where the
// parts of it begin; STATE, bytes of a worker in global memory. OWN_WEIGHTS (0 or 1): whether every shot has weights of
// its own, which the runs multiply by their factors.

#include <cuda_fp16.h>

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define FULL 0xffffffffu
#define ROUND_UP(bytes) (((bytes) + 127) / 128 * 128)
#define GROUPS ((WIDTH + GROUP - 1) / GROUP)

// The places of GROUP edges, two in a word if INDEX is u16: loads of single ones would be spread over registers.
#define GROUP_WORDS (GROUP * (int)sizeof(INDEX) / 4)
struct alignas(4 * GROUP_WORDS) Places {
    u32 of[GROUP_WORDS];
};
struct Edges {
    Places group[GROUPS];
    /// Of edges 2i and 2i + 1.
    __device__ __forceinline__ u32 two(int i) const { return group[2 * i / GROUP].of[i % (GROUP / 2)]; }
    __device__ __forceinline__ u32 place(int j) const {
        const int k = j % GROUP;
        if (sizeof(INDEX) == 4) return group[j / GROUP].of[k];
        const u32 two = group[j / GROUP].of[k / 2];
        return k & 1 ? two >> 16 : two & 0xffff;
    }
};
struct alignas(8) Task {
    u8 kind, log;
    u16 layers;  // that end after it
    u8 next_log, next_groups;  // of the next task: log and the groups of its edges
    u16 next_size;             // and the place of the first of its checks in the sizes
};
struct alignas(16) Warp {
    int tasks, edges, parts;  // how many, and where its edges and messages begin
    u8 log, groups;           // of its first task, as in Task
    u16 size;
};

// The messages of a check to its edges have magnitude `other` at the edge with the smallest input, else `size`.
#if COMPACT
typedef __half MAGNITUDE;
__device__ __forceinline__ MAGNITUDE stored(REAL x) { return __float2half_rn(x); }
#else
typedef REAL MAGNITUDE;
__device__ __forceinline__ MAGNITUDE stored(REAL x) { return x; }
#endif
struct alignas(2 * sizeof(MAGNITUDE)) Sizes {
    MAGNITUDE size, other;
};
#if !HALVES
// Of the edges of a thread: their signs from the highest bit of PART on, and in the lowest bits the smallest one, if
// any.
#define NO_EDGE ((1u << LEAST_BITS) - 1)
constexpr int LEFT = sizeof(PART) == 2 ? 16 : 0, RIGHT = sizeof(PART) == 8 ? 32 : 0;
__device__ __forceinline__ u32 signs_of(PART p) { return (u32)(p >> RIGHT) << LEFT; }
__device__ __forceinline__ PART part_of(u32 signs, u32 least) { return (PART)(signs >> LEFT) << RIGHT | least; }
#endif

// The posteriors: the first TIER slots in shared memory, the others in global memory. The tables of the edges have
// places: slots, or bytes from the first posterior if all are in shared memory and those of the last one fit into INDEX.
constexpr int PLACE_BYTES =
    TIER > N && (sizeof(INDEX) == 4 || NONE * (int)sizeof(POSTERIOR) < 1 << 16) ? 1 : (int)sizeof(POSTERIOR);
struct Posterior {
    POSTERIOR* near;
    POSTERIOR* far;  // of slot 0, though only slots from TIER on are there
    __device__ __forceinline__ POSTERIOR* at(int slot) const {
#if TIER > N
        return near + slot;
#else
        return slot < TIER ? near + slot : far + slot;
#endif
    }
    __device__ __forceinline__ POSTERIOR* of_place(u32 place) const {
#if TIER > N
        return (POSTERIOR*)((char*)near + place * PLACE_BYTES);
#else
        return at(place);
#endif
    }
    /// Two neighbours as a word, if they are float16: slots 2i and 2i + 1. TIER is even, or larger than N.
    __device__ __forceinline__ u32* pair(int i) const {
#if TIER > N
        return (u32*)near + i;
#else
        return 2 * i < TIER ? (u32*)near + i : (u32*)far + i;
#endif
    }
};

__device__ __forceinline__ u32 bits_of(float x) { return __float_as_uint(x); }
/// x with its sign flipped if the highest bit of `bits` is 1.
__device__ __forceinline__ float flipped(float x, u32 bits) {
    return __uint_as_float(__float_as_uint(x) ^ (bits & 0x80000000u));
}
/// 32 checks of a syndrome with one byte each.
__device__ __forceinline__ u32 syndrome_word(const u8* syndrome, int w) {
    u32 bits = 0;
#pragma unroll
    for (int b = 0; b < 32; ++b)
        if (32 * w + b < M) bits |= (u32)(syndrome[32 * w + b] != 0) << b;
    return bits;
}

#if HALVES
// With HALVES all numbers of an update are float16, in pairs: edges 2i and 2i + 1 are the lower and the upper half of a
// word, which one instruction adds or compares. The bits of the edges are in pairs as well: that of edge 2i is bit i of
// the lower half, or bit 15 - i for signs, and that of edge 2i + 1 is 16 places higher.
#define SIGNS 0x80008000u
#define ONES 0x00010001u
__device__ __forceinline__ u32 word_of(__half2 x) { return *(const u32*)&x; }
__device__ __forceinline__ __half2 halves_of(u32 x) { return *(const __half2*)&x; }
__device__ __forceinline__ u32 smaller(u32 a, u32 b) { return word_of(__hmin2(halves_of(a), halves_of(b))); }
__device__ __forceinline__ u32 larger(u32 a, u32 b) { return word_of(__hmax2(halves_of(a), halves_of(b))); }
__device__ __forceinline__ u32 sum_of(u32 a, u32 b) { return word_of(__hadd2(halves_of(a), halves_of(b))); }
__device__ __forceinline__ u32 twice(u32 half) { return half * ONES; }

/// The two smallest of the lower halves of a[FROM] to a[TO - 1], and of the upper ones. With one word, next is not set.
template <int FROM, int TO, int W>
__device__ __forceinline__ void two_smallest(const u32 (&a)[W], u32& first, u32& next) {
    if constexpr (TO - FROM == 1) {
        first = a[FROM];
    } else if constexpr (TO - FROM == 2) {
        first = smaller(a[FROM], a[FROM + 1]), next = larger(a[FROM], a[FROM + 1]);
    } else {
        constexpr int HALF = TO - FROM > 8 ? 8 : TO - FROM > 4 ? 4 : 2;
        u32 f, g, n, k;
        two_smallest<FROM, FROM + HALF>(a, f, n);
        two_smallest<FROM + HALF, TO>(a, g, k);
        first = smaller(f, g), next = smaller(larger(f, g), n);
        if constexpr (TO - FROM - HALF > 1) next = smaller(next, k);
    }
}

// The messages of a thread: the signs in the highest bits of both halves of a word, and in the lowest bits which edges
// have the smallest input of the check. If several have, `other` equals `size`.
#if WIDTH <= 8
typedef u16 PART;
__device__ __forceinline__ PART packed(u32 x) {
    return (PART)((x >> 16 & 0xf00f) | (x >> 4 & 0x0f00) | (x & 0xf) << 4);
}
__device__ __forceinline__ u32 unpacked(PART p) { return (p & 0xf00fu) << 16 | (p & 0x0f00u) << 4 | (p & 0xf0u) >> 4; }
#else
typedef u32 PART;
__device__ __forceinline__ PART packed(u32 x) { return x; }
__device__ __forceinline__ u32 unpacked(PART p) { return p; }
#endif

struct Message {  // what a thread needs of the last messages
    Sizes sizes;
    PART part;
};

/// A task: the new messages of its checks. old: whether there are messages from the iteration before. odd: the highest
/// bit is the syndrome of the check, for the first of its threads. sizes, part: where the thread's messages are; last:
/// what they were. Returns whether the posteriors violated the check before.
template <int W>
__device__ __forceinline__ u32 update(const Edges& e, int log, Sizes* sizes, PART* part, const Message& last, bool old,
                                      u32 odd, REAL scaling, const Posterior& posterior) {
    constexpr int PAIRS = W / 2;
    const int l = threadIdx.x & 31;
    u32 size = 0, more = 0, bits = 0;  // more: other - size as integers; so size + more is other
    if (old) {
        const u32 both = *(const u32*)&last.sizes;
        bits = unpacked(last.part);
        size = twice(both & 0xffff), more = (both >> 16) - (both & 0xffff);
    }
    u32 x[PAIRS], a[PAIRS];
#pragma unroll
    for (int i = 0; i < PAIRS; ++i)
        x[i] = *(const u16*)posterior.of_place(e.place(2 * i)) |
               (u32)*(const u16*)posterior.of_place(e.place(2 * i + 1)) << 16;
    u32 negative = 0, before = 0;
#pragma unroll
    for (int i = 0; i < PAIRS; ++i) {
        before ^= x[i];
        const u32 message = (bits >> i & ONES) * more + size;
        x[i] = sum_of(x[i], message ^ (~(bits << i) & SIGNS));
        a[i] = word_of(__habs2(halves_of(x[i])));
        negative |= x[i] >> i & SIGNS >> i;
    }
    u32 low, high = 0x7c007c00u;
    two_smallest<0, PAIRS>(a, low, high);
    // Of the check, the smallest in the lower half and the next one in the upper half. Their signs carry the parity of
    // the inputs, and that of the posteriors before, each with the syndrome.
    const u32 swapped = low >> 16 | low << 16;
    const u32 others = smaller(larger(low, swapped), smaller(high, high >> 16 | high << 16));
    u32 best = (smaller(low, swapped) & 0xffff) | (others & 0xffff0000u);
    u32 parity = ((u32)__popc(negative) << 15 & 0x8000) | ((before ^ before << 16) & 0x80000000u);
    parity ^= odd & 0x80000000u ^ (odd >> 16 & 0x8000);
#pragma unroll 1
    for (int o = 1; o >> log == 0; o <<= 1) {
        const u32 there = __shfl_xor_sync(FULL, best | parity, o);
        parity ^= there & SIGNS;
        const u32 those = there & ~SIGNS;
        best = smaller(smaller(best, those), larger(best, those) << 16 | 0x7c00);
    }
    // what is stored: size and other
    const u32 now = word_of(__floats2half2_rn(scaling * min(__half2float(__low2half(halves_of(best))), (REAL)LIMIT),
                                              scaling * min(__half2float(__high2half(halves_of(best))), (REAL)LIMIT)));
    const u32 first = twice(best & 0xffff);
    size = twice(now & 0xffff), more = (now >> 16) - (now & 0xffff);
    if (parity & 0x8000) negative ^= (0xffff0000u >> PAIRS & 0xffff) * ONES;
    bits = negative;
#pragma unroll
    for (int i = 0; i < PAIRS; ++i) {
        const u32 smallest = ~((x[i] & ~SIGNS ^ first) + ~SIGNS) >> 15 & ONES;  // no carry leaves a half
        const u32 message = smallest * more + size;
        bits |= smallest << i;
        const u32 y = sum_of(x[i], message ^ (negative << i & SIGNS));
        *(u16*)posterior.of_place(e.place(2 * i)) = (u16)y;
        *(u16*)posterior.of_place(e.place(2 * i + 1)) = (u16)(y >> 16);
    }
    *part = packed(bits);
    if ((l & ((1 << log) - 1)) == 0) {
        *(u32*)sizes = now;
        return parity >> 31;
    }
    return 0;
}

#else
/// The two smallest of a[FROM] to a[TO - 1]. With one number, next is not set.
template <int FROM, int TO, int W>
__device__ __forceinline__ void two_smallest(const REAL (&a)[W], REAL& first, REAL& next) {
    if constexpr (TO - FROM == 1) {
        first = a[FROM];
    } else if constexpr (TO - FROM == 2) {
        first = min(a[FROM], a[FROM + 1]), next = max(a[FROM], a[FROM + 1]);
    } else {
        constexpr int HALF = TO - FROM > 16 ? 16 : TO - FROM > 8 ? 8 : TO - FROM > 4 ? 4 : 2;
        REAL f, g, n, k;
        two_smallest<FROM, FROM + HALF>(a, f, n);
        two_smallest<FROM + HALF, TO>(a, g, k);
        first = min(f, g), next = min(max(f, g), n);
        if constexpr (TO - FROM - HALF > 1) next = min(next, k);
    }
}

struct Message {  // what a thread needs of the last messages
    Sizes sizes;
    PART part;
};

/// A task: the new messages of its checks. old: whether there are messages from the iteration before. odd: the highest
/// bit is the syndrome of the check, for the first of its threads. sizes, part: where the thread's messages are; last:
/// what they were. Returns whether the posteriors violated the check before.
template <int W>
__device__ __forceinline__ u32 update(const Edges& e, int log, Sizes* sizes, PART* part, const Message& last, bool old,
                                      u32 odd, REAL scaling, const Posterior& posterior) {
    const int l = threadIdx.x & 31;
    REAL size = 0, other = 0;
    u32 signs = 0, least = 0;
    if (old) {
        const PART p = last.part;
        size = (REAL)last.sizes.size, other = (REAL)last.sizes.other;
        signs = signs_of(p), least = (u32)p & NO_EDGE;
    }
    POSTERIOR* at[W];
    REAL x[W], a[W];
#pragma unroll
    for (int j = 0; j < W; ++j) at[j] = posterior.of_place(e.place(j));
#pragma unroll
    for (int j = 0; j < W; ++j) x[j] = (REAL)*at[j];
    // Additions take half the time of shifts and other logic, so the signs move up by them.
    u32 negative = 0, before = odd;
#pragma unroll
    for (int j = 0; j < W; ++j) {
        before ^= bits_of(x[j]);
        x[j] -= flipped(j == least ? other : size, signs);
        signs += signs;
        a[j] = fabs(x[j]);
        negative = __funnelshift_l(bits_of(x[j]), negative, 1);
    }
    REAL first, next = REAL_MAX;
    two_smallest<0, W>(a, first, next);
    u32 parity = odd ^ (u32)__popc(negative) << 31;
#pragma unroll 1
    for (int o = 1; o >> log == 0; o <<= 1) {
        const REAL f = __shfl_xor_sync(FULL, flipped(first, parity), o);
        const REAL n = __shfl_xor_sync(FULL, flipped(next, before), o);
        parity ^= bits_of(f), before ^= bits_of(n);
        next = min(max(first, fabs(f)), min(next, fabs(n)));
        first = min(first, fabs(f));
    }
    // if two are smallest, `next` equals `first`, and it does not matter which one is `least`
    const Sizes now = {stored(scaling * min(first, (REAL)LIMIT)), stored(scaling * min(next, (REAL)LIMIT))};
    size = (REAL)now.size, other = (REAL)now.other;  // the posteriors have what is stored
    signs = (negative ^ (u32)((int)parity >> 31)) << (32 - W);
    const u32 stay = signs;
    least = NO_EDGE;
#pragma unroll
    for (int j = 0; j < W; ++j) {
        const bool smallest = a[j] == first;
        if (smallest) least = j;
        *at[j] = (POSTERIOR)(x[j] + flipped(smallest ? other : size, signs));
        signs += signs;
    }
    *part = part_of(stay, least);
    if ((l & ((1 << log) - 1)) == 0) {
        *sizes = now;
        return before >> 31;
    }
    return 0;
}
#endif

__device__ __forceinline__ void load(Edges& e, const Places* edges, int groups) {
#pragma unroll
    for (int g = 0; g < GROUPS; ++g)
        if (g < groups) e.group[g] = edges[32 * g];
}

// Outside of the updates the columns are taken in pairs, thread t has the pairs t + k * THREADS. With HALVES the two
// numbers of a pair are a word, else the pairs are only an order.
constexpr int COLUMN_PAIRS = (N + 1) / 2;
#define HARD_WORDS ((COLUMN_PAIRS + THREADS - 1) / THREADS / 16 + 1)  // of the columns of a thread
constexpr int AT_ONCE = 8;        // loads before stores
/// The slot of bit b of word w of the signs of a thread: those of 16 pairs, as those of the edges in an update.
__device__ __forceinline__ int slot_of_bit(int t, int w, int b) {
    return 2 * (t + (16 * w + 15 - (b & 15)) * THREADS) + (b >> 4);
}
/// The signs of the posteriors of a pair of columns.
__device__ __forceinline__ u32 signs_of_pair(const Posterior& posterior, int pair) {
#if HALVES
    return *posterior.pair(pair) & 0x80008000u;
#else
    const u32 upper = 2 * pair + 1 < N ? bits_of((REAL)*posterior.at(2 * pair + 1)) : 0;
    return (upper & 0x80000000u) | (bits_of((REAL)*posterior.at(2 * pair)) >> 16 & 0x8000);
#endif
}
constexpr int AT_ONCE_FLIPS = 3;

struct alignas(2 * sizeof(HISTORY)) PairOfSums {
    HISTORY of[2];
};
/// The sums of a pair of columns with the posteriors.
__device__ __forceinline__ PairOfSums added(PairOfSums sum, const Posterior& posterior, int pair) {
#if HALVES
    const __half2 x = halves_of(*posterior.pair(pair));
    if constexpr (sizeof(HISTORY) == 2) {
        const __half2 unit = __floats2half2_rn(SUM_UNIT, SUM_UNIT);
        const u32 all = word_of(__hfma2(x, unit, *(const __half2*)&sum));
        return *(const PairOfSums*)&all;
    }
    return {(HISTORY)((REAL)sum.of[0] + SUM_UNIT * __half2float(__low2half(x))),
            (HISTORY)((REAL)sum.of[1] + SUM_UNIT * __half2float(__high2half(x)))};
#else
    sum.of[0] = (HISTORY)((REAL)sum.of[0] + SUM_UNIT * (REAL)*posterior.at(2 * pair));
    if (2 * pair + 1 < N) sum.of[1] = (HISTORY)((REAL)sum.of[1] + SUM_UNIT * (REAL)*posterior.at(2 * pair + 1));
    return sum;
#endif
}
#if HALVES
typedef __half Field;
#else
typedef REAL Field;
#endif

/// Takes at most AT_ONCE_FLIPS columns of the thread out of `flips` and loads their checks. How many.
__device__ __forceinline__ int next_flips(u32 (&flips)[HARD_WORDS], const u32* slot_checks,
                                          u32 (&rows)[AT_ONCE_FLIPS][DEGREE_WORDS], int t) {
    int found = 0;
#pragma unroll
    for (int q = 0; q < AT_ONCE_FLIPS; ++q) {
        int w = 0;
        while (w < HARD_WORDS - 1 && !flips[w]) ++w;
        if (!flips[w]) break;
        const int v = slot_of_bit(t, w, __ffs(flips[w]) - 1);
        flips[w] &= flips[w] - 1;
#pragma unroll
        for (int j = 0; j < DEGREE_WORDS; ++j) rows[q][j] = slot_checks[DEGREE_WORDS * v + j];
        ++found;
    }
    return found;
}

extern "C" __global__ __launch_bounds__(THREADS, TOGETHER) void bp_tasks(
    int lanes, int workers, u32 ticket_base, u32* __restrict__ ticket,
    const int* __restrict__ lane_shot, const int* __restrict__ lane_run, const int* __restrict__ lane_patience,
    const int* __restrict__ lane_slot,     // where the results go
    const u8* __restrict__ syndromes,      // [shots][M + FIXED], then the values of the fixed columns
    const Warp* __restrict__ warps,        // [THREADS / 32]
    const Task* __restrict__ tasks,        // [THREADS / 32][TASKS]
    const Places* __restrict__ edges,      // [groups][32], places, that of slot NONE: no edge
    const u16* __restrict__ task_check,    // [THREADS / 32][TASKS][32], M: none, or not the first thread of the check
    const u32* __restrict__ slot_checks,   // [N][DEGREE_WORDS], two checks in a word, M: none
    const int* __restrict__ slot_column,   // [N + FIXED], columns of the whole problem
    const u64* __restrict__ slot_key,      // [N]
    const REAL* __restrict__ run_llr,      // [runs][N], by slot; the factors with OWN_WEIGHTS
    const REAL* __restrict__ run_gamma,    // likewise, if MEMORY
    const uint2* __restrict__ run_memory,  // [runs][COLUMN_PAIRS], both in float16 for the two columns of a pair
#if OWN_WEIGHTS
    const REAL* __restrict__ shot_llr,     // [shots][N], by slot
#endif
    REAL scaling, int limit,
    char* __restrict__ scratch,            // [workers][STATE]
    POSTERIOR* __restrict__ chain,         // [shots][CHAINS][N], the last posteriors of runs run % CHAINS
    int* __restrict__ out_iterations,      // [lanes], negative if not converged
    int* __restrict__ out_residual,        // [lanes], checks that the hard decision violates
    u64* __restrict__ out_hash,            // [lanes], of the hard decision without the fixed columns
    u32* __restrict__ out_hard,            // [slots][ALL_WORDS], if converged
    REAL* __restrict__ out_reliability) {  // [slots][ALL], if not
    __shared__ u32 unsatisfied[M / 32 + 1];  // one bit per check, and one for none
    __shared__ int next_lane;
    __shared__ u32 on_the_way[2];  // violated checks as this iteration and the next come to them
    __shared__ u32 word[ALL_WORDS];
    __shared__ u64 hash;
    const int t = threadIdx.x;
    char* const far = scratch + (size_t)blockIdx.x * STATE;
#if ROOM > MOST_SHARED
    extern __shared__ u64 near[];  // more than a block gets without asking for it, see ensemble_bp.py
#else
    __shared__ u64 near[ROOM / 8];
#endif
#define ARRAY(TYPE, NAME) ((TYPE*)((NEAR_##NAME ? (char*)near : far) + AT_##NAME))
    const Posterior posterior = {(POSTERIOR*)near, (POSTERIOR*)(far + AT_FAR_POSTERIORS) - TIER};
    const Warp my = warps[t / 32];
    const Task* const program = tasks + t / 32 * TASKS;
    const Places* const my_edges = edges + (size_t)my.edges * 32 + t % 32;
    Sizes* const sizes = ARRAY(Sizes, MESSAGES);
    PART* const parts = (PART*)(sizes + SIZES) + my.parts * 32 + t % 32;
    PairOfSums* const history = ARRAY(PairOfSums, SUMS);
    Field* const field = ARRAY(Field, FIELD);

    for (int lane = blockIdx.x; lane < lanes;) {
        const int run = lane_run[lane], patience = lane_patience[lane];
        const size_t slot = lane_slot[lane];
        const u8* const syndrome = syndromes + (size_t)lane_shot[lane] * (M + FIXED);
        const REAL* const llr = run_llr + (size_t)run * N;
#if OWN_WEIGHTS
        const REAL* const own = shot_llr + (size_t)lane_shot[lane] * N;
#define START(u) (llr[u] * own[u])
#else
#define START(u) llr[u]
#endif
        const REAL* const gamma = run_gamma + (size_t)run * N;
        const uint2* const memory = run_memory + (size_t)run * COLUMN_PAIRS;
        POSTERIOR* const link = chain + ((size_t)lane_shot[lane] * CHAINS + (CHAINS ? run % (CHAINS + !CHAINS) : 0)) * N;
        const bool goes_on = CHAINS && run >= CHAINS;
        u32 hard[HARD_WORDS] = {};

        for (int w = t; w <= M / 32; w += THREADS) unsatisfied[w] = syndrome_word(syndrome, w);
        for (int v = t; v < N; v += 2 * AT_ONCE * THREADS) {
            REAL x[2 * AT_ONCE];
#pragma unroll
            for (int k = 0; k < 2 * AT_ONCE; ++k) {
                const int u = min(v + k * THREADS, N - 1);
                x[k] = goes_on ? (REAL)link[u] : START(u);
            }
#pragma unroll
            for (int k = 0; k < 2 * AT_ONCE; ++k) {
                const int u = v + k * THREADS;
                if (u >= N) break;
                *posterior.at(u) = (POSTERIOR)x[k];
                if (MEMORY) field[u] = (Field)x[k];
            }
        }
        if (t == 0 && NONE > N) {  // the last pair has only one column
            *posterior.at(N) = (POSTERIOR)0;
            if (MEMORY) field[N] = (Field)0;
        }
        // What a thread without an edge reads: no message changes it.
        if (t == 0) *posterior.at(NONE) = (POSTERIOR)__int_as_float(0x7f800000);
        // From the highest bit, the syndrome of the check of each task, for the first thread of the check.
        u32 odd[TASKS / 32 + 1] = {};
        __syncthreads();
        for (int k = 0; k < my.tasks; ++k) {
            const int c = task_check[t / 32 * (TASKS * 32) + k * 32 + t % 32];  // or M, whose bit is 0
            odd[k >> 5] |= (unsatisfied[c >> 5] >> (c & 31)) << 31 >> (k & 31);
        }
        if (t == 0) on_the_way[0] = 0;
        int iteration = 0, fewest = M + 1, progress = 0;
        bool converged = false, stop = false;
        do {
#if MEMORY && HALVES
            for (int i = t; i < COLUMN_PAIRS; i += AT_ONCE * THREADS) {
                uint2 w[AT_ONCE];
                u32 f[AT_ONCE];
#pragma unroll
                for (int k = 0; k < AT_ONCE; ++k) {
                    const int u = min(i + k * THREADS, COLUMN_PAIRS - 1);
                    w[k] = memory[u], f[k] = ((const u32*)field)[u];
                }
#pragma unroll
                for (int k = 0; k < AT_ONCE; ++k) {
                    const int u = i + k * THREADS;
                    if (u >= COLUMN_PAIRS) break;
                    u32& x = *posterior.pair(u);
                    const __half2 past = halves_of(x), from = halves_of(w[k].x);
                    const __half2 next = __hfma2(halves_of(w[k].y), __hsub2(past, from), from);
                    x = word_of(__hadd2(past, __hsub2(next, halves_of(f[k]))));
                    ((u32*)field)[u] = word_of(next);
                }
            }
#elif MEMORY
            for (int v = t; v < N; v += AT_ONCE * THREADS) {
                REAL w[AT_ONCE], g[AT_ONCE], f[AT_ONCE], x[AT_ONCE];
#pragma unroll
                for (int k = 0; k < AT_ONCE; ++k) {
                    const int u = min(v + k * THREADS, N - 1);
                    w[k] = llr[u], g[k] = gamma[u], f[k] = field[u], x[k] = (REAL)*posterior.at(u);
                }
#pragma unroll
                for (int k = 0; k < AT_ONCE; ++k) {
                    const int u = v + k * THREADS;
                    if (u >= N) break;
                    const REAL next = w[k] + g[k] * (x[k] - w[k]);
                    *posterior.at(u) = (POSTERIOR)(x[k] + (next - f[k]));
                    field[u] = next;
                }
            }
#endif
            u32 violated = 0;
            // The tables and the messages come from the L2 cache, which takes longer than a task. So all that a task
            // needs is loaded at once, and each task tells where the next one has its messages.
            const Places* here = my_edges;
            PART* part = parts;
            int groups = my.groups, log = my.log, size = my.size;
            __syncthreads();
            for (int k = 0; k < my.tasks; ++k) {
                Edges e;
                Message last;
                Sizes* const mine = sizes + size + (t % 32 >> log);
                const Task task = program[k];
                load(e, here, groups);
                if (iteration > 0) last.sizes = *mine, last.part = *part;
                const u32 bit = odd[k >> 5] << (k & 31);
                switch (task.kind) {
#define CASE(KIND, W)                                                                                            \
    case KIND:                                                                                                   \
        violated += update<W>(e, log, mine, part, last, iteration > 0, bit, scaling, posterior);                 \
        part += 32;                                                                                              \
        break;
                    KINDS(CASE)
                    default: break;  // nothing to do in these layers
                }
#pragma unroll 1
                for (int layers = task.layers; layers > 0; --layers) __syncthreads();
                here += 32 * groups;
                groups = task.next_groups, log = task.next_log, size = task.next_size;
            }
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) violated += __shfl_xor_sync(FULL, violated, o);
            const int turn = iteration & 1;
            if (t % 32 == 0) atomicAdd(&on_the_way[turn], violated);
            if (t == 0) on_the_way[!turn] = 0;  // read in the iteration before
            // The signs of the posteriors, and the sums of them. The sums of the next stretch are loaded before this
            // one is added.
            u32 flips[HARD_WORDS];  // the columns whose bit changed, few of them
            PairOfSums sum[AT_ONCE], later[AT_ONCE];
            const auto load_sums = [&](int i, PairOfSums (&sum)[AT_ONCE]) {
#pragma unroll
                for (int k = 0; k < AT_ONCE; ++k) {
                    const int u = i + k * THREADS;
                    sum[k] = u < COLUMN_PAIRS && iteration ? history[u] : PairOfSums{};
                }
            };
            load_sums(t, sum);
            for (int w = 0, i = t; w < HARD_WORDS; ++w) {
                u32 is = 0;
                for (int half = 0; half < 16; half += AT_ONCE, i += AT_ONCE * THREADS) {
                    if (i >= COLUMN_PAIRS) break;
                    load_sums(i + AT_ONCE * THREADS, later);
#pragma unroll
                    for (int k = 0; k < AT_ONCE; ++k) {
                        const int u = i + k * THREADS;
                        if (u < COLUMN_PAIRS) {
                            is |= signs_of_pair(posterior, u) >> (half + k);
                            history[u] = added(sum[k], posterior, u);
                        }
                    }
#pragma unroll
                    for (int k = 0; k < AT_ONCE; ++k) sum[k] = later[k];
                }
                flips[w] = is ^ hard[w];
                hard[w] = is;
            }
            u32 rows[AT_ONCE_FLIPS][DEGREE_WORDS];
            int found = next_flips(flips, slot_checks, rows, t);
            while (true) {
#pragma unroll
                for (int q = 0; q < AT_ONCE_FLIPS; ++q)
                    if (q < found)
                        for (int j = 0; j < 2 * DEGREE_WORDS; ++j) {
                            const u32 c = j & 1 ? rows[q][j / 2] >> 16 : rows[q][j / 2] & 0xffff;
                            if (c < M) atomicXor(&unsatisfied[c >> 5], 1u << (c & 31));
                        }
                if (found < AT_ONCE_FLIPS) break;
                found = next_flips(flips, slot_checks, rows, t);
            }
            ++iteration;
            __syncthreads();
            u32 wrong = 0;
            for (int w = t; w <= M / 32; w += THREADS) wrong |= unsatisfied[w];
            const int met = on_the_way[turn];
            converged = !__syncthreads_or(wrong);
            if (met < fewest) fewest = met, progress = iteration;
            stop = iteration >= limit || (patience > 0 && iteration - progress >= patience);
        } while (!converged && !stop);

        // Results, by column.
        for (int w = t; w < ALL_WORDS; w += THREADS) word[w] = 0;
        if (t == 0) hash = 0, next_lane = 0;
        u32 residual = 0;
        for (int w = t; w <= M / 32; w += THREADS) residual += __popc(unsatisfied[w]);
        __syncthreads();
        if (residual) atomicAdd((u32*)&next_lane, residual);
        if (CHAINS)
            for (int v = t; v < N; v += THREADS) link[v] = *posterior.at(v);
        if (converged) {
            u64 mine = 0;
            for (int w = 0; w < HARD_WORDS; ++w)
                for (u32 bits = hard[w]; bits; bits &= bits - 1) {
                    const int v = slot_of_bit(t, w, __ffs(bits) - 1), column = slot_column[v];
                    atomicOr(&word[column >> 5], 1u << (column & 31));
                    mine ^= slot_key[v];
                }
            if (mine) atomicXor(&hash, mine);
            for (int k = t; k < FIXED; k += THREADS) {
                const int column = slot_column[N + k];
                if (syndrome[M + k]) atomicOr(&word[column >> 5], 1u << (column & 31));
            }
            __syncthreads();
            for (int w = t; w < ALL_WORDS; w += THREADS) out_hard[slot * ALL_WORDS + w] = word[w];
        } else {
            REAL* const reliability = out_reliability + slot * ALL;
            const HISTORY* const sums = (const HISTORY*)history;
            for (int v = t; v < N; v += THREADS) reliability[slot_column[v]] = (REAL)sums[v] * (1 / SUM_UNIT);
            for (int k = t; k < FIXED; k += THREADS)
                reliability[slot_column[N + k]] = syndrome[M + k] ? (REAL)-1e30 : (REAL)1e30;
            __syncthreads();
        }
        if (t == 0) {
            out_hash[lane] = hash;
            out_residual[lane] = next_lane;
            out_iterations[lane] = converged ? iteration : -iteration;
        }
        if (lanes <= workers) return;
        // The first lane of a worker is its index; the others are handed out as workers get free.
        __syncthreads();
        if (t == 0) next_lane = workers + (int)(atomicAdd(ticket, 1u) - ticket_base);
        __syncthreads();
        lane = next_lane;
        __syncthreads();
    }
}
