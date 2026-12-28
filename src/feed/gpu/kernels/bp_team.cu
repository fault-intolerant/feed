// The BP runs of the ensemble on problems whose posteriors do not fit into the shared memory of a processor: the
// steps and the numbers of bp_tasks.cu, but teams of TEAM thread blocks decode LANES lanes in step. See
// ../ensemble_wide.py for the tables.
//
// The posteriors of a column lie side by side for all lanes of a team, so that one access to the L2 cache serves many
// of them, and what all lanes at work need stays in this cache. The lanes may have different runs, as all runs visit the
// layers in the same order. A thread works for a pair of lanes at one place. The checks of a layer are divided into
// tasks for a warp, of NEAR places: some checks of similar weight, each with 1 << log neighbouring places that have up
// to W edges each; or a part of one check with more places than a warp, all of them in the same block. Between two layers
// the blocks of a team wait for each other. Lanes that end make room for others.
//
// A team is formed by the blocks that come next onto the GPU, so blocks that wait for each other are at most those of the
// one team of a launch that is not complete.
//
// Defined by ensemble_wide.py: HALVES, whether all numbers are float16, else float32; M checks; N columns, fixed ones
// among them; FIXED, how many of them; 2 * DEGREE_WORDS checks per column at most; STEPS, which have the checks of a
// layer that fit into the team; THREADS; WIDTH, the largest W; WIDTHS(f), f(W) for each W that occurs, multiples of 4;
// MEMORY (0 or 1); CHAINS, 0 for none; NEAR_HARD, whether the hard decisions are in shared memory; STATE, bytes of a
// team.

#include <cuda_fp16.h>

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define FULL 0xffffffffu
#define ROUND_UP_4(count) (((count) + 3) / 4 * 4)
#define ROUND_UP(bytes) (((bytes) + 127) / 128 * 128)
#define PAIRS (LANES / 2)
#define PLACES (THREADS / PAIRS)      // of a block
#define NEAR (32 / PAIRS)             // places of a warp
#define WARPS (THREADS / 32)
#define SEATS (TEAM * PLACES)
#define WORDS ((N + 31) / 32)
// Outside of the updates a warp takes batches of AT_ONCE * NEAR columns, place q of a warp every NEAR-th one from q on: so
// all threads of a warp load from the same lines of the cache.
#define AT_ONCE 16
#define BATCH (AT_ONCE * NEAR)
#define BATCHES ((N + BATCH - 1) / BATCH)
#define MY_BATCHES ((BATCHES + TEAM * WARPS - 1) / (TEAM * WARPS))
#define BITMAP (M / 32 + 1)
#define SIGNS 0x80008000u
#define ONES 0x00010001u
#define UNROLL _Pragma("unroll") for
#define KNOWN 65504.f  // the weight of a fixed column

__device__ __forceinline__ __half2 halves_of(u32 x) { return *(const __half2*)&x; }
__device__ __forceinline__ u32 word_of(__half2 x) { return *(const u32*)&x; }

// A number for each of the two lanes of a thread. Signs are bits 15 and 31 of a word.
#if HALVES
typedef u32 Two;
#define LIMIT 65500.f
#define SUM_UNIT 0.015625f
__device__ __forceinline__ Two two(float a, float b) { return word_of(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float one_of(Two x, int h) {
    return __half2float(h ? __high2half(halves_of(x)) : __low2half(halves_of(x)));
}
__device__ __forceinline__ Two smaller(Two a, Two b) { return word_of(__hmin2(halves_of(a), halves_of(b))); }
__device__ __forceinline__ Two larger(Two a, Two b) { return word_of(__hmax2(halves_of(a), halves_of(b))); }
__device__ __forceinline__ Two sum_of(Two a, Two b) { return word_of(__hadd2(halves_of(a), halves_of(b))); }
__device__ __forceinline__ Two sizes_of(Two x) { return word_of(__habs2(halves_of(x))); }
__device__ __forceinline__ u32 signs_of(Two x) { return x; }
__device__ __forceinline__ Two flipped(Two x, u32 signs) { return x ^ (signs & SIGNS); }
__device__ __forceinline__ Two of_lanes(Two x, u32 lanes) { return x & lanes; }  // 0 for the others; lanes: whole halves
/// size, or `other`, which is not smaller, where the sign bit of `most` is 0.
__device__ __forceinline__ Two size_or(Two size, Two other, u32 most) { return larger(size, other ^ (most & SIGNS)); }
/// The sign bits say whether |x| is another number than `size`.
__device__ __forceinline__ u32 unlike(Two x, Two size) { return ((x & ~SIGNS) ^ size) + ~SIGNS; }  // no carry leaves a half
__device__ __forceinline__ Two scaled(Two x, float scaling) {
    return two(scaling * fminf(one_of(x, 0), LIMIT), scaling * fminf(one_of(x, 1), LIMIT));
}
__device__ __forceinline__ Two with_units(Two sum, Two x) {
    return word_of(__hfma2(halves_of(x), __floats2half2_rn(SUM_UNIT, SUM_UNIT), halves_of(sum)));
}
__device__ __forceinline__ Two remembered(Two x, Two weight, Two gamma) {  // weight + gamma * (x - weight)
    return word_of(__hfma2(halves_of(gamma), __hsub2(halves_of(x), halves_of(weight)), halves_of(weight)));
}
typedef __half One;
__device__ __forceinline__ One one(float x) { return __float2half_rn(x); }
__device__ __forceinline__ float number(One x) { return __half2float(x); }
__device__ __forceinline__ Two swapped(Two x, int o) { return __shfl_xor_sync(FULL, x, o); }
typedef u32 Term;  // weight and memory strength of a column
__device__ __forceinline__ Two weights_of(Term a, Term b) { return (a & 0xffff) | b << 16; }
__device__ __forceinline__ Two gammas_of(Term a, Term b) { return a >> 16 | (b & 0xffff0000u); }
#else
typedef float2 Two;
#define LIMIT 3.402823466e38f
#define SUM_UNIT 1.f
__device__ __forceinline__ Two two(float a, float b) { return {a, b}; }
__device__ __forceinline__ float one_of(Two x, int h) { return h ? x.y : x.x; }
__device__ __forceinline__ Two smaller(Two a, Two b) { return {fminf(a.x, b.x), fminf(a.y, b.y)}; }
__device__ __forceinline__ Two larger(Two a, Two b) { return {fmaxf(a.x, b.x), fmaxf(a.y, b.y)}; }
__device__ __forceinline__ Two sum_of(Two a, Two b) { return {a.x + b.x, a.y + b.y}; }
__device__ __forceinline__ Two sizes_of(Two x) { return {fabsf(x.x), fabsf(x.y)}; }
__device__ __forceinline__ u32 signs_of(Two x) {
    return (__float_as_uint(x.x) >> 16 & 0x8000u) | (__float_as_uint(x.y) & 0x80000000u);
}
__device__ __forceinline__ Two flipped(Two x, u32 signs) {
    return {__uint_as_float(__float_as_uint(x.x) ^ (signs << 16 & 0x80000000u)),
            __uint_as_float(__float_as_uint(x.y) ^ (signs & 0x80000000u))};
}
__device__ __forceinline__ Two of_lanes(Two x, u32 lanes) { return {lanes & 1 ? x.x : 0, lanes >> 16 ? x.y : 0}; }
__device__ __forceinline__ Two size_or(Two size, Two other, u32 most) {
    return {most & 0x8000 ? size.x : other.x, most >> 31 ? size.y : other.y};
}
__device__ __forceinline__ u32 unlike(Two x, Two size) {
    return (fabsf(x.x) != size.x ? 0x8000u : 0u) | (fabsf(x.y) != size.y ? 0x80000000u : 0u);
}
__device__ __forceinline__ Two scaled(Two x, float scaling) {
    return {scaling * fminf(x.x, LIMIT), scaling * fminf(x.y, LIMIT)};
}
__device__ __forceinline__ Two with_units(Two sum, Two x) { return sum_of(sum, x); }
__device__ __forceinline__ Two remembered(Two x, Two w, Two g) {
    return {w.x + g.x * (x.x - w.x), w.y + g.y * (x.y - w.y)};
}
typedef float One;
__device__ __forceinline__ One one(float x) { return x; }
__device__ __forceinline__ float number(One x) { return x; }
__device__ __forceinline__ Two swapped(Two x, int o) {
    return {__shfl_xor_sync(FULL, x.x, o), __shfl_xor_sync(FULL, x.y, o)};
}
typedef float2 Term;
__device__ __forceinline__ Two weights_of(Term a, Term b) { return {a.x, b.x}; }
__device__ __forceinline__ Two gammas_of(Term a, Term b) { return {a.y, b.y}; }
#endif

/// The two smallest sizes of a[FROM] to a[TO - 1], for each of the lanes. With one number, next is not set.
template <int FROM, int TO, int W>
__device__ __forceinline__ void two_smallest(const Two (&a)[W], Two& first, Two& next) {
    if constexpr (TO - FROM == 1) {
        first = sizes_of(a[FROM]);
    } else if constexpr (TO - FROM == 2) {
        const Two a0 = sizes_of(a[FROM]), a1 = sizes_of(a[FROM + 1]);
        first = smaller(a0, a1), next = larger(a0, a1);
    } else {
        constexpr int HALF = TO - FROM > 16 ? 16 : TO - FROM > 8 ? 8 : TO - FROM > 4 ? 4 : 2;
        Two f, g, n, k;
        two_smallest<FROM, FROM + HALF>(a, f, n);
        two_smallest<FROM + HALF, TO>(a, g, k);
        first = smaller(f, g), next = smaller(larger(f, g), n);
        if constexpr (TO - FROM - HALF > 1) next = smaller(next, k);
    }
}

// The messages of a check to its edges have magnitude `other` at the edge with the smallest input, else `size`. Every
// place has the bits of its edges, those of 16 edges in a word: the last of them has bit 0 of the 16 for a lane.
#define BITS ((WIDTH + 15) / 16)
struct alignas(2 * sizeof(Two)) Sizes {
    Two size, other;
};
struct alignas(8) Record {
    u32 signs[BITS];
    u32 most[BITS];  // 0 for an edge with the smallest input
};

struct Work {  // what a thread needs for a task
    uint4 row[WIDTH / 4];  // where the posteriors of the columns are: bytes from the first one
    Sizes sizes;
    Record last;
    Two x[WIDTH];          // the posteriors
    __device__ __forceinline__ u32 place(int j) const {
        const uint4& four = row[j / 4];
        return j % 4 == 0 ? four.x : j % 4 == 1 ? four.y : j % 4 == 2 ? four.z : four.w;
    }
};
/// The posteriors of the edges, in fours: those from FROM on, up to TO.
template <int W>
__device__ __forceinline__ void load_posteriors(Work& w, int from, int to, const Two* posterior) {
    UNROLL (int i = 0; i < W / 4; ++i)
        if (i >= from && i < to)
            UNROLL (int j = 4 * i; j < 4 * i + 4; ++j) w.x[j] = *(const Two*)((const char*)posterior + w.place(j));
}
/// For a task with so many edges for a place.
__device__ __forceinline__ void load(Work& w, int edges, const uint4* row, const Sizes* sizes, const Record* record) {
    UNROLL (int i = 0; i < WIDTH / 4; ++i)
        if (4 * i < edges) w.row[i] = row[i];
    if (edges) w.sizes = *sizes, w.last = *record;
}

struct Shared {
    Two first[PLACES / NEAR][PAIRS], next[PLACES / NEAR][PAIRS];  // of the part of a check in each warp
};

/// A task: the new messages of its checks. late: so many fours of posteriors are not loaded yet. old: the halves of the
/// lanes that have messages from the iteration before.
/// odd: the signs are the syndromes of the check, for its first place. Returns which posteriors violated the check
/// before, as signs, at its first place.
template <int W>
__device__ __forceinline__ u32 update(Work& work, int log, int late, bool crossing, u32 old, u32 odd, float scaling,
                                      Sizes* sizes, Record* record, Two* posterior, Shared& shared, int place) {
    constexpr int G = (W + 15) / 16;
    const int pair = threadIdx.x % PAIRS;
    Two size = of_lanes(work.sizes.size, old), other = of_lanes(work.sizes.other, old);
    load_posteriors<W>(work, 0, late, posterior);
    Two x[W];
    UNROLL (int j = 0; j < W; ++j) x[j] = work.x[j];
    u32 before = odd, parity = odd;
    Record now;
    UNROLL (int g = 0; g < G; ++g) {
        // Both words move up by an addition, so that the bits of the edge are at the places of the signs. Messages are
        // subtracted.
        u32 signs = ~(work.last.signs[g] & old), most = work.last.most[g] | ~old;
        UNROLL (int j = 16 * g; j < min(W, 16 * g + 16); ++j) {
            before ^= signs_of(x[j]);
            x[j] = sum_of(x[j], flipped(size_or(size, other, most), signs));
            signs += signs, most += most;
            parity ^= signs_of(x[j]);
        }
    }
    Two first, next;
    two_smallest<0, W>(x, first, next);
    // of the whole check; the signs are the parities of the inputs and of the posteriors before
    const auto combine = [&](Two f, Two n) {
        parity ^= signs_of(f), before ^= signs_of(n);
        f = sizes_of(f), n = sizes_of(n);
        next = smaller(larger(first, f), smaller(next, n));
        first = smaller(first, f);
    };
#pragma unroll 1
    for (int o = 1; o < NEAR && o >> log == 0; o <<= 1)
        combine(swapped(flipped(first, parity), o * PAIRS), swapped(flipped(next, before), o * PAIRS));
    if (crossing) {
        const int part = place / NEAR;
        if (place % NEAR == 0)
            shared.first[part][pair] = flipped(first, parity), shared.next[part][pair] = flipped(next, before);
        __syncthreads();
#pragma unroll 1
        for (int o = 1; o * NEAR >> log == 0; ++o) combine(shared.first[part ^ o][pair], shared.next[part ^ o][pair]);
    }
    size = scaled(first, scaling), other = scaled(next, scaling);
    UNROLL (int g = 0; g < BITS; ++g) {
        u32 signs = 0, most = 0;
        UNROLL (int j = min(W, 16 * g + 16) - 1; j >= 16 * g; --j) {
            const u32 is = signs_of(x[j]) ^ parity, differs = unlike(x[j], first);
            signs = signs >> 1 | (is & SIGNS), most = most >> 1 | (differs & SIGNS);
            *(Two*)((char*)posterior + work.place(j)) = sum_of(x[j], flipped(size_or(size, other, differs), is));
        }
        now.signs[g] = signs, now.most[g] = most;
    }
    *record = now;
    if ((place & ((1 << log) - 1)) != 0) return 0;
    *sizes = {size, other};
    return before & SIGNS;
}

struct Team {
    u32 launch;   // that it belongs to, set by the first block once the rest is reset
    u32 pad[31];
    u32 arrived;  // blocks at all meetings so far
    u32 more[31];
    int lane[LANES];    // -1: none
    int wrong[LANES];   // checks that the hard decision violates
    int met[2][LANES];  // violated checks as this iteration and the next come to them
    u64 hash[LANES];
};

template <typename T>
__device__ __forceinline__ T fresh(const T& x) {  // as other blocks and atomics have left it
    return *(const volatile T*)&x;
}

/// The blocks of a team wait for each other: after both of these, everything that they wrote before the first one is
/// visible to all of them. The release and the acquire hold for the whole block, as it synchronizes before and after.
__device__ __forceinline__ void arrive(Team& team, u32& meetings) {
    __syncthreads();
#if TEAM > 1
    ++meetings;
    if (threadIdx.x == 0) {
        u32 before;
        asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;" : "=r"(before) : "l"(&team.arrived) : "memory");
    }
#endif
}
__device__ __forceinline__ void wait(Team& team, u32 meetings) {
#if TEAM > 1
    if (threadIdx.x == 0) {
        u32 now;
        do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(&team.arrived) : "memory");
        while (now < TEAM * meetings);
    }
    __syncthreads();
#endif
}
__device__ __forceinline__ void meet(Team& team, u32& meetings) {
    arrive(team, meetings);
    wait(team, meetings);
}

extern "C" __global__ __launch_bounds__(THREADS, TOGETHER) void bp_team(
    int lanes, u32 launch,               // launch: another number than that of the launch before
    u32 block_base, u32 ticket_base, u32* __restrict__ counters,  // blocks and lanes so far
    Team* __restrict__ teams,
    const int* __restrict__ lane_shot, const int* __restrict__ lane_run, const int* __restrict__ lane_patience,
    const int* __restrict__ lane_row,      // where the results go
    const u8* __restrict__ syndromes,      // [shots][M + FIXED], then the values of the fixed columns
    const u8* __restrict__ step_flags,     // [STEPS], 1: its layer ends; 2: checks with places in several warps
    const u16* __restrict__ tasks,         // [STEPS][TEAM][WARPS], W / 4 | log << 4 | late << 8, or 0; see update
    const uint4* __restrict__ rows,        // [STEPS][SEATS][WIDTH / 4], the places of four posteriors
    const u16* __restrict__ step_check,    // [STEPS][SEATS], M: none, or not the first place of the check
    const u32* __restrict__ column_checks,  // [N][DEGREE_WORDS], two checks in a word, M: none
    const u64* __restrict__ column_key,    // [N]
    const int* __restrict__ fixed_column,  // [FIXED]
    const One* __restrict__ run_weight,    // [runs][N], KNOWN for fixed columns
    const Term* __restrict__ run_terms,    // [runs][N], the memory strengths next to them, 0 for fixed columns, if MEMORY
    float scaling, int limit,
    char* __restrict__ scratch,            // [teams][STATE]
    One* __restrict__ chain,               // [shots][CHAINS][N], the last posteriors of runs run % CHAINS
    int* __restrict__ out_iterations, int* __restrict__ out_residual, u64* __restrict__ out_hash,  // [lanes], as in
    u32* __restrict__ out_hard,                                                                    // bp_tasks.cu
    float* __restrict__ out_reliability) {
    __shared__ Shared shared;
    __shared__ u32 block, any;
    __shared__ int met[LANES], wrong[LANES];
    __shared__ u16 my_tasks[STEPS][WARPS];
    __shared__ u8 flags[STEPS];
    __shared__ u32 given[STEPS / 16 + 1][THREADS];  // for two lanes, the syndromes of the checks of 16 steps
#if NEAR_HARD
    __shared__ u32 hard_bits[MY_BATCHES][THREADS];  // signs of the columns of a batch, for two lanes
#endif
    const int t = threadIdx.x, pair = t % PAIRS, p = t / PAIRS;
    if (t == 0) block = atomicAdd(counters, 1u) - block_base;
    __syncthreads();
    const int own = block / TEAM, member = block % TEAM, seat = member * PLACES + p;
    Team& team = teams[own];
    char* next_array = scratch + (size_t)own * STATE;
    const auto array = [&](size_t bytes) {
        char* const here = next_array;
        next_array += ROUND_UP(bytes);
        return here;
    };
    One* const posteriors = (One*)array(sizeof(One) * (N + 36) * LANES);          // [N + 36][LANES]
    One* const sums = (One*)array(sizeof(One) * N * LANES);                      // [N][LANES], as the next one
    One* const fields = (One*)array(MEMORY * sizeof(One) * N * LANES);
    Record* const records = (Record*)array(sizeof(Record) * STEPS * SEATS * PAIRS) + seat * PAIRS + pair;  // [STEPS][.][.]
    Sizes* const all_sizes = (Sizes*)array(sizeof(Sizes) * STEPS * SEATS * PAIRS) + pair;                  // likewise
    const auto sizes_of_check = [&](int k, int log) {  // at the first place of the check
        return all_sizes + (size_t)(k * SEATS + (seat & -(1 << log))) * PAIRS;
    };
    u32* const unsatisfied = (u32*)array(4 * BITMAP * LANES);                     // [BITMAP][LANES], a bit per check
#if NEAR_HARD
    u32* const hard = &hard_bits[0][t];
    constexpr size_t NEXT_BATCH = THREADS;
#else
    constexpr size_t NEXT_BATCH = TEAM * THREADS;
    u32* const hard = (u32*)array(4 * MY_BATCHES * NEXT_BATCH) + member * THREADS + t;
#endif
    const int first_batch = member * WARPS + t / 32;
    /// Column k of batch b for this thread, or one that is not less than N.
    const auto column_of = [&](int b, int k) { return (size_t)b * BATCH + k * NEAR + p % NEAR; };
#define ALL_BATCHES for (int i = 0, b = first_batch; b < BATCHES; ++i, b += TEAM * WARPS)
#define EVERY(k) UNROLL (int k = 0; k < AT_ONCE; ++k)
    Two* const posterior = (Two*)posteriors + pair;
    Two* const sum = (Two*)sums + pair;
    [[maybe_unused]] Two* const field = (Two*)fields + pair;

    for (int k = t; k < STEPS; k += THREADS) flags[k] = step_flags[k];
    for (int k = t; k < STEPS * WARPS; k += THREADS)
        my_tasks[k / WARPS][k % WARPS] = tasks[(k / WARPS * TEAM + member) * WARPS + k % WARPS];
    if (t == 0) {
        if (member == 0) {
            team.arrived = 0;
            for (int l = 0; l < LANES; ++l)
                team.lane[l] = -1, team.wrong[l] = team.met[0][l] = team.met[1][l] = 0, team.hash[l] = 0;
            __threadfence();
            atomicExch(&team.launch, launch);
        } else {
            while (fresh(team.launch) != launch) {}
        }
    }
    u32 meetings = 0;
    int lane[2] = {-1, -1}, run[2] = {0, 0}, iteration[2] = {}, fewest[2] = {}, progress[2] = {}, patience[2] = {};
    bool ended[2] = {true, true}, more_lanes = true;
    int turn = 0;
    while (true) {
        // Lanes for the free places, by the first block
        meet(team, meetings);
        if (member == 0 && t == 0 && more_lanes)
            for (int& x : team.lane)
                if (x < 0 && more_lanes) {
                    const int next = (int)(atomicAdd(counters + 1, 1u) - ticket_base);
                    more_lanes = next < lanes;
                    if (more_lanes) x = next;
                }
        meet(team, meetings);
        UNROLL (int h = 0; h < 2; ++h) {
            if (!ended[h]) continue;
            const int l = 2 * pair + h;
            lane[h] = fresh(team.lane[l]);
            iteration[h] = 0, fewest[h] = M + 1, progress[h] = 0;
            if (lane[h] < 0) continue;
            ended[h] = false;
            run[h] = lane_run[lane[h]], patience[h] = lane_patience[lane[h]];
            const int shot = lane_shot[lane[h]];
            const u8* const syndrome = syndromes + (size_t)shot * (M + FIXED);
            int count = 0;
            for (int w = seat; w < BITMAP; w += SEATS) {
                u32 bits = 0;
                UNROLL (int b = 0; b < 32; ++b)
                    if (32 * w + b < M) bits |= (u32)(syndrome[32 * w + b] != 0) << b;
                unsatisfied[w * LANES + l] = bits;
                count += __popc(bits);
            }
            if (count) atomicAdd(&team.wrong[l], count);
            for (int first = 0; first < STEPS; first += 16) {
                u32 c[16], bits = 0;
                UNROLL (int k = 0; k < 16; ++k) c[k] = first + k < STEPS ? step_check[(first + k) * SEATS + seat] : M;
                UNROLL (int k = 0; k < 16; ++k) bits |= (u32)(syndrome[min(c[k], M - 1u)] != 0 && c[k] < M) << (2 * k + h);
                u32& word = given[first / 16][t];
                word = (word & 0xaaaaaaaau >> h) | bits;
            }
            u16* const out_word = (u16*)(out_hard + (size_t)lane_row[lane[h]] * WORDS);
            const One* const weight = run_weight + (size_t)run[h] * N;
            const bool goes_on = CHAINS && run[h] >= CHAINS;
            const One* const start =
                goes_on ? chain + ((size_t)shot * CHAINS + run[h] % (CHAINS + !CHAINS)) * N : weight;
            ALL_BATCHES {
                u32& signs = hard[i * NEXT_BATCH];
                signs &= h ? 0xffff : 0xffff0000u;
                if (b * NEAR + p % NEAR < 2 * WORDS) out_word[b * NEAR + p % NEAR] = 0;
                One x[AT_ONCE], weights[AT_ONCE];
                EVERY(k) {
                    const size_t v = min(column_of(b, k), (size_t)N - 1);
                    x[k] = start[v], weights[k] = FIXED ? weight[v] : one(0);
                }
                EVERY(k) {
                    const size_t v = column_of(b, k);
                    if (v >= N) continue;
                    const bool known = FIXED && number(weights[k]) == KNOWN;
                    if (!known) posteriors[v * LANES + l] = x[k];
                    if (MEMORY) fields[v * LANES + l] = known ? weights[k] : x[k];
                }
            }
            if (seat < 32)  // for no edge
                posteriors[(size_t)(ROUND_UP_4(N) + seat) * LANES + l] = one(__int_as_float(0x7f800000));
            for (int k = seat; k < FIXED; k += SEATS) {
                const One x = one(syndrome[M + k] ? -1.f : 1.f);  // of these only the sign matters
                posteriors[(size_t)fixed_column[k] * LANES + l] = x;
            }
        }
        if (MEMORY && FIXED) meet(team, meetings);  // the values of these columns are from other blocks
        if (t == 0) any = 0;
        __syncthreads();
        if (lane[0] >= 0 || lane[1] >= 0) any = 1;
        __syncthreads();
        if (!any) return;

        bool some_ended;
        do {  // Iterations until a lane ends. A thread without lanes goes through the same steps, for the shuffles.
#if MEMORY
            {
                const Term* const terms[2] = {run_terms + (size_t)run[0] * N, run_terms + (size_t)run[1] * N};
                ALL_BATCHES
#pragma unroll 1
                    for (int half = 0; half < AT_ONCE; half += AT_ONCE / 2) {  // for lack of registers
                        Two x[AT_ONCE / 2], f[AT_ONCE / 2];
                        Term a[AT_ONCE / 2], c[AT_ONCE / 2];
                        UNROLL (int k = 0; k < AT_ONCE / 2; ++k) {
                            const size_t v = min(column_of(b, half + k), (size_t)N - 1);
                            x[k] = posterior[v * PAIRS], f[k] = field[v * PAIRS];
                            a[k] = terms[0][v], c[k] = terms[1][v];
                        }
                        UNROLL (int k = 0; k < AT_ONCE / 2; ++k) {
                            const size_t v = column_of(b, half + k);
                            if (v >= N) continue;
                            const Two next = remembered(x[k], weights_of(a[k], c[k]), gammas_of(a[k], c[k]));
                            posterior[v * PAIRS] = sum_of(x[k], sum_of(next, flipped(f[k], SIGNS)));
                            field[v * PAIRS] = next;
                        }
                    }
            }
#endif
            const auto fetch = [&](Work& work, int k) {
                const int task = my_tasks[k][t / 32];
                load(work, 4 * (task & 15), rows + (size_t)(k * SEATS + seat) * (WIDTH / 4),
                     sizes_of_check(k, task >> 4 & 15), records + (size_t)k * (SEATS * PAIRS));
            };
            Work work;
            fetch(work, 0);
            meet(team, meetings);
            const u32 old = (iteration[0] ? 0xffffu : 0) | (iteration[1] ? 0xffff0000u : 0);
            u32 violated = 0;  // two counts of 16 bits
            for (int k = 0; k < STEPS; ++k) {
                const int flag = flags[k], task = my_tasks[k][t / 32], log = task >> 4 & 15;
                if (task) {
                    const u32 bit = given[k / 16][t] >> (2 * (k % 16)), odd = (bit << 15 & 0x8000) | bit >> 1 << 31;
                    Sizes* const sizes = sizes_of_check(k, log);
                    Record* const record = records + (size_t)k * (SEATS * PAIRS);
                    switch (4 * (task & 15)) {
#define CASE(W)                                                                                                    \
    case W:                                                                                                        \
        violated += update<W>(work, log, task >> 8, flag & 2, old, odd, scaling, sizes, record, posterior, shared, \
                              p) >> 15 & ONES;                                                                     \
        break;
                        WIDTHS(CASE)
                    }
                } else if (flag & 2) {
                    __syncthreads();
                }
                // While the blocks wait for each other, all is on the way but the posteriors that this layer changes.
                if (k + 1 < STEPS) fetch(work, k + 1);
                if (flag & 1) arrive(team, meetings);
                if (k + 1 < STEPS) {
                    const int next = my_tasks[k + 1][t / 32];
                    load_posteriors<WIDTH>(work, next >> 8, next & 15, posterior);
                }
                if (flag & 1) wait(team, meetings);
                else if (flag & 2) __syncthreads();  // before the next step writes its parts of the checks
            }
            if (t < LANES) met[t] = wrong[t] = 0;
            if (member == 0 && t < LANES) team.met[!turn][t] = 0;  // read in the iteration before
            __syncthreads();
            {
                UNROLL (int o = PAIRS; o < 32; o <<= 1) violated += __shfl_xor_sync(FULL, violated, o);
                if (t % 32 < PAIRS) {
                    atomicAdd(&met[2 * pair], violated & 0xffff);
                    atomicAdd(&met[2 * pair + 1], violated >> 16);
                }
                // the sums of the posteriors, and the checks of the columns whose sign changed
                int change[2] = {};
                ALL_BATCHES {
                    u32 is = 0;
                    Two x[AT_ONCE], s[AT_ONCE];
                    EVERY(k) {
                        const size_t v = min(column_of(b, k), (size_t)N - 1);
                        x[k] = posterior[v * PAIRS], s[k] = old ? sum[v * PAIRS] : two(0, 0);
                    }
                    EVERY(k) {
                        const size_t v = column_of(b, k);
                        if (v >= N) continue;
                        sum[v * PAIRS] = with_units(of_lanes(s[k], old), x[k]);
                        is |= (signs_of(x[k]) >> 15 & ONES) << k;
                    }
                    u32& was = hard[i * NEXT_BATCH];
                    const u32 flips = is ^ was;
                    was = is;
                    for (u32 rest = flips; rest; rest &= rest - 1) {  // rare
                        const int bit = __ffs(rest) - 1, h = bit / 16;
                        const size_t v = column_of(b, bit % 16);
                        if (lane[h] < 0) continue;
                        for (int j = 0; j < DEGREE_WORDS; ++j)
                            for (u32 both = column_checks[DEGREE_WORDS * v + j], q = 0; q < 2; ++q, both >>= 16) {
                                const u32 c = both & 0xffff, one = 1u << (c & 31);
                                if (c == M) continue;
                                change[h] += atomicXor(&unsatisfied[(c >> 5) * LANES + 2 * pair + h], one) & one ? -1 : 1;
                            }
                    }
                }
                UNROLL (int h = 0; h < 2; ++h) {
                    if (change[h]) atomicAdd(&wrong[2 * pair + h], change[h]);
                    ++iteration[h];
                }
            }
            if (t == 0) any = 0;
            __syncthreads();
            if (t < LANES) {
                if (wrong[t]) atomicAdd(&team.wrong[t], wrong[t]);
                if (met[t]) atomicAdd(&team.met[turn][t], met[t]);
            }
            meet(team, meetings);
            UNROLL (int h = 0; h < 2; ++h) {
                const int l = 2 * pair + h;
                if (lane[h] < 0) continue;
                const int seen = fresh(team.met[turn][l]);
                if (seen < fewest[h]) fewest[h] = seen, progress[h] = iteration[h];
                ended[h] = fresh(team.wrong[l]) == 0 || iteration[h] >= limit ||
                           (patience[h] > 0 && iteration[h] - progress[h] >= patience[h]);
                if (ended[h]) any = 1;
            }
            turn ^= 1;
            __syncthreads();
            some_ended = any;
            __syncthreads();
        } while (!some_ended);

        bool finish[2], converged[2];
        UNROLL (int h = 0; h < 2; ++h) {
            const int l = 2 * pair + h;
            finish[h] = lane[h] >= 0 && ended[h], converged[h] = finish[h] && fresh(team.wrong[l]) == 0;
            if (!finish[h]) continue;
            const size_t row = lane_row[lane[h]];
            One* const link = chain + ((size_t)lane_shot[lane[h]] * CHAINS + run[h] % (CHAINS + !CHAINS)) * N;
            const One* const weight = run_weight + (size_t)run[h] * N;
            u64 mine = 0;
            ALL_BATCHES {
                if (converged[h]) {
                    for (u32 rest = hard[i * NEXT_BATCH] >> (16 * h) & 0xffff; rest; rest &= rest - 1) {
                        const size_t v = column_of(b, __ffs(rest) - 1);
                        atomicOr(out_hard + row * WORDS + v / 32, 1u << (v & 31));
                        mine ^= column_key[v];
                    }
                    if (!CHAINS) continue;
                }
                One x[AT_ONCE], s[AT_ONCE], weights[AT_ONCE];
                EVERY(k) {
                    const size_t v = min(column_of(b, k), (size_t)N - 1);
                    if (CHAINS || FIXED) x[k] = posteriors[v * LANES + l];
                    if (FIXED) weights[k] = weight[v];
                    s[k] = sums[v * LANES + l];
                }
                EVERY(k) {
                    const size_t v = column_of(b, k);
                    if (v >= N) continue;
                    if (CHAINS) link[v] = x[k];
                    if (converged[h]) continue;
                    float y = number(s[k]) * (1 / SUM_UNIT);
                    if (FIXED && number(weights[k]) == KNOWN) y = number(x[k]) < 0 ? -1e30f : 1e30f;
                    out_reliability[row * N + v] = y;
                }
            }
            if (mine) atomicXor(&team.hash[l], mine);
        }
        meet(team, meetings);
        if (seat == 0)
            UNROLL (int h = 0; h < 2; ++h) {
                const int l = 2 * pair + h;
                if (!finish[h]) continue;
                out_hash[lane[h]] = fresh(team.hash[l]);
                out_residual[lane[h]] = fresh(team.wrong[l]);
                out_iterations[lane[h]] = converged[h] ? iteration[h] : -iteration[h];
                team.lane[l] = -1, team.wrong[l] = team.met[0][l] = team.met[1][l] = 0, team.hash[l] = 0;
            }
    }
}
