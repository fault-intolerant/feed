// OSD of order 2 and the greedy descent, one kernel for a whole call. See ../osd.py for the design. A block works on one
// lane after another.
//
// Sizes set by osd.py: M checks, N columns, DC checks per column, DM moves per column, MW columns per move, RANK, WM
// words of M bits, WN of N bits, KEEP words of the shortlist, PAIRS paired columns; SINGLES: order 1 is limited to so
// many of the first free columns; SINGLE (some move is worth it for one flipped column alone); SIGN_BITS, 4 or 8, of a
// table of costs; the capacities UMAX, PMAX, CAP, TMAX (more are in slower memory), ROUNDS, LOG, LIST (of the list of a
// row, a multiple of 32); NT threads per block; TOGETHER, blocks per processor, with SHARED_ROOM bytes of shared memory
// for each; AHEAD columns read ahead of the scan, a power of 2, at least NT; AB/BB bits of the indices in a key;
// MOST_COST, only if the largest possible cost of a word does not fit into the bits left: that of all costs above it,
// among which the order is by the indices alone; ROOMY (0 or 1), whether the space of the descent, of up to DESCENT
// bytes, is in device memory; SPILL (0 or 1), for many checks, whether one number of 64 bits per check is there.
// WEIGHTIEST: the largest cost of a column. COSTS: the number of different costs if there are few, else 0. COMMON (0 or
// 1): whether order 2 of the FIRST paired columns is done with the center, for which it needs a sum for each pair of
// them in shared memory. SHORT_PRINTS (0 or 1): fingerprints of 48 instead of 64 bits, to save room. FOLLOWED (0 or 1),
// for single shots (single_osd.cu): whether other blocks read the log while it grows. OWN_COSTS (0 or 1): whether every
// shot has costs of its own; then COSTS is 0, and SINGLE is 1.
// A lane that exceeds a capacity reports which one; osd.py does it again elsewhere.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

#define WARPS (NT / 32)
#define FULL 0xffffffffu
#define NONE 0xffffffffffffffffull
#define PW 64         // columns per panel
#define RW 8          // words of a set of panel rows
#define RMAX (32 * RW)  // at most NT
#define HOLD 8        // holders stored per row
#define END 0xffffu
constexpr int AT_ONCE = 4;  // loads of a thread that do not wait for each other, where a loop has many
#define MANY 256      // listed columns that are worth solving for some of them before the next slice
#define SIGNS (32 / SIGN_BITS)  // parts of a word with a table of their own
#define FIRST (PAIRS < 64 ? PAIRS : 63)  // paired columns that are done together with the center
#define NPAIRS (COMMON ? FIRST * (FIRST - 1) / 2 : 0)
#define GROUPS (PAIRS / 64 + 1)  // words with a bit for the center and one for each paired column
// Whether the words go to the host, each to a place of its own. Else they stay on the GPU, one after the other.
#define ON_HOST (ROOMY || FOLLOWED)

enum Status { kReady, kInconsistent, kManyChanges, kLongLog, kLongList, kRankTooLow, kManyColumns,
              kManyMoves, kLongSupport, kHeavySum,  // from kManyChanges on: a capacity exceeded
              kCancelled,
              kFewColumns };  // more columns have to be sorted

// Tables of the problem, the same for all lanes.
struct Problem {
    const short* checks;      // [N][DC], -1: none
    const int* cost;          // [N], or [shots][N] with OWN_COSTS, see PROBLEM_OF
    const u8* cost_kind;      // [N] the number of that cost, if there are few different ones
    const u64* label;         // [N]
    const u64* key;           // [N] of the hash of a word
    const int* column_moves;  // [N][DM], -1: none
    const int* move_columns;  // [moves][MW], -1: none
    const int* move_costs;    // [moves][MW], 0: none; not with OWN_COSTS
    PairTables pairs;
    /// Moves in which column c costs more than all others together: number lone_start(c) .. lone_start(c + 1) - 1. With
    /// OWN_COSTS all moves with c, and lone_move is -1 after the last one.
    __device__ __forceinline__ int lone_start(int c) const { return OWN_COSTS ? DM * c : pairs.lone_start[c]; }
    __device__ __forceinline__ int lone_move(int at) const { return OWN_COSTS ? column_moves[at] : pairs.lone_move[at]; }
    __device__ __forceinline__ bool is_move(int at) const { return !OWN_COSTS || column_moves[at] >= 0; }
};

/// The arrays of a lane, one after the other: the threads need a single address for all of them. `member` is zero between
/// launches.
struct alignas(16) Arrays {
    u32 member[N + (N & 1)];  // bit j: the column is in candidate j
    u32 rounds;        // of the elimination that are in the log
    u64 items[2 * N];  // [2][N] sort key << 32 | column; the sorted ones in items[side]
    u64 log_add[LOG];  // panel columns added to the row
    i64 change[N];     // change of the cost by the dependency of a column
    i64 common[NPAIRS + 1];  // the same for the common pivots of the dependencies of two paired columns
    // The pivots have numbers, in the order in which they were found: those of the least reliable columns first.
    u64 image[M];      // by number of a pivot: the vectors, one per bit, whose solution has it; see solve
    u64 spill[SPILL ? M : 1];  // fingerprints, then the vectors to solve for
    u32 taken[WN];     // columns that are pivots
    u32 load[M];       // number of the lists that have had this row, stored in `held` or not
    int place[N];      // sorted position of a column, if it is one of the first `sorted`
    int pivot[M];      // pivot column of a row, -1: none
    int log_size[2 * ROUNDS];  // [ROUNDS][2] first change and number of changes
    int paired[PAIRS + 1];     // the first free columns
    int basis[M];      // by number of a pivot: its column
    int seat[M];       // by number of a pivot: PW * round + column of the panel
    int signed_cost[M];  // by number of a pivot: its cost, negative if it is in the center
    int queue[M];      // numbers of the pivots, those of the center first, then in order
    int columns[N];    // columns that may still enter the shortlist
    // [LIST / 8][M][8] rows without pivot in the image of a pivot row, END after the last. The first eight of all rows are
    // next to each other, as there are rarely more.
    alignas(16) u16 list[M * LIST];
    u16 held[M * HOLD];  // [M][HOLD] pivot rows whose list has had this row
    u16 log_row[LOG];
    short log_panel[ROUNDS * PW * (DC + 2)];  // [ROUNDS][PW][DC + 2] number of the pivot, checks of the column, nothing
    u8 kind[M];        // by number of a pivot: which of the costs its column has
    alignas(8) u64 holders[M * GROUPS];  // [GROUPS][M] by number of a pivot: bit c + 1 of a row: paired column c depends on it
    i64 pair_cost[PAIRS + 1];  // change of the cost by paired column c, at c + 1
    i64 pair_low[GROUPS];      // the least cost in a group, if pivots of the center are the only ones to change
    int reach[2 * ROUNDS];     // [ROUNDS][2] after a round: sorted columns that were read, and pivots
    u16 members[64 * M];       // [64][M] the pivots that a column of the group depends on, as indices of `active`
    u16 active[M];             // numbers of the pivots that some column of the group depends on
};
static_assert(sizeof(Arrays) <= LANE_BYTES, "osd.py keeps less room for the arrays of a lane");

/// lane->x: one of its arrays, lane.x: what differs from block to block.
struct Lane {
    Arrays* arrays;
    int num_paired, side, pivots;  // num_paired: of those done with the center
    int sorted;                    // the number of columns whose order is known: the first ones
    int all_paired, last_single;   // the number of all of them, and the place of the last free column for order 1
    __device__ __forceinline__ Arrays* operator->() const { return arrays; }
};

struct Args {
    Problem problem;
    char* arrays; char* descent;  // of all lanes
    const u8* syndromes; const float* reliability; const u32* hard;
    const int* shot; const int* row; const u8* extra;
    int* status; int* count; i64* out_cost; u64* out_label; int* out_length;
    u64* out_hash; OUT* out_support;
    Bell* bell; Relay* relay;  // for single shots
    u32* ticket; u32 first_ticket; int lanes;  // lanes: 0 for one per block, else the blocks take them in turn
    // of the words that stay on the GPU: out_support has this length, and room for each is taken as it is written
    u32* heap_used; u32* out_offset; u32 heap;  // out_offset: [lanes][KEEP + 1]
    int searches;  // lanes of osd(); those after them are for osd_lower(), which writes a word each, after the others
};

// The tables for lane `index`, with the costs of its shot.
#if OWN_COSTS
#define PROBLEM_OF(index)                  \
    Problem own = a.problem;               \
    own.cost += (size_t)a.shot[index] * N; \
    const Problem& p = own;
#else
#define PROBLEM_OF(index) const Problem& p = a.problem;
#endif

struct SortSpace {
    u32 hist[WARPS][256];
    u32 sums[WARPS];
};

// Slots for the sort by counting, one for each column if there is room.
constexpr int SLOT_ROOM = (SHARED_ROOM - (int)sizeof(SortSpace) - 16) / 2, SLOTS = (SLOT_ROOM < N ? SLOT_ROOM : N + 1) / 2 * 2;
struct SlotSpace {
    SortSpace sort;
    u32 ends[SLOTS / 2];  // two of 16 bits
};

struct EliminationSpace {
    // fingerprint of the list of a row; of the row itself without pivot. See Fingerprints
    u64 H[SPILL || SHORT_PRINTS ? 1 : M];
    u32 low[SHORT_PRINTS ? M : 1];
    u16 high[SHORT_PRINTS ? M : 1];
    u8 place[M];   // of a marked row among the panel rows
    u32 pivots[WM], mark[WM], claimed[WM];
    u32 V[PW][RW], done[RW];  // panel columns and pivot rows as sets of panel rows
    u16 row_of[RMAX], found[RMAX];
    u32 load[RMAX];
    u8 column_of[RMAX];
    int col[PW], at[PW];
    short prow[PW], pivotal[PW], checks[PW][DC];
    OUT ahead_col[AHEAD];
    short ahead[AHEAD][DC];
    u16 touched[TMAX];
    u32 num_rows, num_touched, num_pivotal, scan, overflow, bits[2];
    u32 sums[WARPS];
    u64 wide_sums[WARPS];
};

struct SearchSpace {
    u64 list[KEEP + NT], next[KEEP];
    i64 paired_cost[FIRST + 1];
    int paired_place[FIRST + 1];
    u32 sums[WARPS];
    u32 task;  // for single_osd.cu
};

constexpr int OWN = (12 + (int)sizeof(OUT)) * UMAX / ((KEEP + 1) * (int)sizeof(OUT));
struct DescentSpace {
    u64 key[KEEP];
    // gain << 32 | ~move of every move with a positive gain, those of candidate j from first[j] on. All have the same
    // room at first; if that is too little for one of them, it is divided again.
    u64 gains[(KEEP + 1) * PMAX];
    int first[KEEP + 2];
    union {
        struct {
            u64 label[UMAX];
            int cost[UMAX];
            OUT sorted[UMAX];
        };
        OUT own[KEEP + 1][OWN];  // the columns of each word
    };
    u32 member[UMAX];
    OUT columns[UMAX];
    int flips[KEEP][2];
    u32 count[KEEP + 1];
    u32 num_columns, overflow;
};

/// Sums of costs as two numbers of 32 bits, whose additions are fast: the low 16 bits of the costs, and the rest.
template <int SIZE>
struct Sums {
    u32 low[SIZE], high[SIZE];
    __device__ __forceinline__ void clear(int i) { low[i] = high[i] = 0; }
    __device__ __forceinline__ void add(int i, int cost) {
        atomicAdd(&low[i], (u32)(cost & 0xffff));
        atomicAdd(&high[i], (u32)(cost >> 16));
    }
    __device__ __forceinline__ i64 get(int i) const { return (i64)(int)high[i] * 65536 + low[i]; }
};
static_assert(M < 1 << 15 && LOG < 1 << 16, "for the sums of the low bits, and for a short log");

/// See solve() and what follows it.
struct SolveSpace {
    SearchSpace search;
    u32 b[SPILL ? 1 : M][2];  // the vectors to solve for, one per bit. See vectors
    u32 a[2][PW][2];
    u16 log[2 * ROUNDS];  // see read_log
    Sums<64> sum;
    union {
        Sums<NPAIRS + 1> common;
        Sums<64> gain;  // only the negative ones
    };
    i64 base, low;
    int column[64];    // whose costs are wanted
    u32 bins[64], sums[WARPS], taken;
};

// Words of a slice for the bounds: as many as there is room for, since each slice repeats the whole log.
constexpr int BOUND_ROOM = (SHARED_ROOM - 4 * WARPS - 2 * PW - 4 * ROUNDS - 64) /
                           (4 * (M + 1 + PW + (SIGNS << SIGN_BITS)));
constexpr int BW = BOUND_ROOM < 1 ? 1 : BOUND_ROOM < 7 ? BOUND_ROOM : 7;  // `self` has 8 bits
struct BoundSpace {
    u32 T[M + 1][BW];  // the last row stays zero, for the checks that a column does not have
    u32 V[PW][BW];
    int sign[SIGNS * BW][1 << SIGN_BITS];
    u32 sums[WARPS], first;
    i64 center;
    u8 self[2][PW];    // for this round and the next: 1 + bit of the pivot of a panel column, 0: not in this slice
    u16 log[2 * ROUNDS];
};

#if ROOMY
typedef i64 Shared_cost;
#else
typedef int Shared_cost;  // if the sums can be larger, the lane is searched again
#endif
constexpr int FOUND = 512;  // keys below the limit that wait to be offered
constexpr int SHORT = 32;   // pivots of a column that are in shared memory
struct PairSpace {
    SearchSpace search;  // as in SolveSpace, so that the shortlist stays
    u64 found[FOUND], again;
    i64 cost[64], cost_low[64];  // of the columns of a group, as in pair_cost and pair_low
    long long low;
    int length[64];              // the number of their pivots
    u16 member[64][SHORT];       // and the first of them
    Sums<64> sum, gain;
    u32 sums[WARPS], count, task, of_cost[2 * COSTS + 1];
    int value[2 * COSTS + 1];
};
constexpr int FREE_ROOM = (SHARED_ROOM - (int)sizeof(PairSpace) - 64) / 4;  // numbers of 32 bits
// A processor reads 16 numbers per clock from shared memory, of 32 or of 64 bits: words are kept side by side in twos.
constexpr int WORDS = (FREE_ROOM - 8) / (2 * 64 + 1 + 16) / 2 * 2;
struct Matrix {  // of the pivots by cost, see fill_matrix; each word is for some of the same cost
    int cost[WORDS];
    u16 pivot[32 * WORDS];  // their numbers, END: none
    u64 rows[(FREE_ROOM - 17 * WORDS) / 2];  // [][words / 2][64] for the columns of several groups, first of the present one
};
struct PairsAndPivots {
    PairSpace pairs;
    union alignas(16) {
        // signed_cost of the pivots that the group depends on, then for each of them the columns of other groups that
        // depend on it; if there are more, both are read from device memory
        int pivot[FREE_ROOM];
        Matrix matrix;
    };
};
struct FreeSpace {
    u32 pivot[N / 32 + 1], sums[WARPS];  // sorted columns that are pivots
    int last;
};

union Shared {
    SolveSpace solve;
    BoundSpace bound;
    SortSpace sort;
    SlotSpace slots;
    EliminationSpace elimination;
    PairsAndPivots pairs;
    FreeSpace open;
    u32 task;
#if !ROOMY
    DescentSpace descent;
#endif
};

static_assert(sizeof(Shared) <= SHARED_ROOM, "more shared memory than a block can have");
static_assert(LIST % 32 == 0, "rewrite has one lane per entry of a part of a list");
static_assert(!ROOMY || sizeof(DescentSpace) <= DESCENT, "for the array of osd.py");

// what does not fit into shared memory if there are many checks
struct Fingerprints {
    u64* const far;
    EliminationSpace& s;
    __device__ __forceinline__ Fingerprints(const Lane& lane, EliminationSpace& s) : far(lane->spill), s(s) {}
    __device__ __forceinline__ u64 operator[](int t) const {
        return SHORT_PRINTS ? s.low[t] | (u64)s.high[t] << 32 : SPILL ? far[t] : s.H[t];
    }
    __device__ __forceinline__ void set(int t, u64 x) const {
        if (SHORT_PRINTS) s.low[t] = (u32)x, s.high[t] = (u16)(x >> 32);
        else (SPILL ? far : s.H)[t] = x;
    }
};
/// The changed list number i of a panel; there are rarely more than TMAX.
__device__ __forceinline__ void touch(const Lane& lane, EliminationSpace& s, u32 i, int t) {
    if (i < TMAX) s.touched[i] = t;
    else lane->queue[i] = t;  // not in use yet
}
typedef u32 Pair[2];
__device__ __forceinline__ Pair* vectors(const Lane& lane, SolveSpace& s) { return SPILL ? (Pair*)lane->spill : s.b; }

// ---- block primitives ---------------------------------------------------------------------------

struct Me {
    int thread, warp, lane;
};

/// Exclusive prefix sum of one value per thread, and the total. Synchronizes the block.
template <typename V>
__device__ __forceinline__ V prefix_sum(Me m, V value, V& total, V* sums) {
    V sum = value;
    for (int o = 1; o < 32; o <<= 1) {
        const V other = __shfl_up_sync(FULL, sum, o);
        if (m.lane >= o) sum += other;
    }
    if (m.lane == 31) sums[m.warp] = sum;
    __syncthreads();
    V before = 0, all = 0;
    for (int w = 0; w < WARPS; ++w) {
        const V part = sums[w];
        if (w < m.warp) before += part;
        all += part;
    }
    __syncthreads();
    total = all;
    return before + sum - value;
}

__device__ __forceinline__ void clear(Me m, u32* words, int count) {
    for (int i = m.thread; i < count; i += NT) words[i] = 0;
}

__device__ __forceinline__ bool has(const u32* set, int i) { return (set[i >> 5] >> (i & 31)) & 1; }

/// Everything the block wrote is visible to the blocks that wait for the new value.
__device__ __forceinline__ void publish(Me m, u32* counter, u32 value) {
    __syncthreads();
    if (m.thread == 0) {
        __threadfence();
        atomicExch(counter, value);
    }
}

// ---- sort ---------------------------------------------------------------------------------------

/// Integer image of a reliability with the same order; -0 and +0 are equal.
__device__ __forceinline__ u64 sort_key(float value) {
    const u32 bits = value == 0.0f ? 0u : (u32)__float_as_int(value);
    return (bits >> 31) ? ~bits : bits | 0x80000000u;
}

/// One pass of a stable radix sort of load(0 .. count), without those that are NONE, to target: by the 8 bits from
/// shift on. Returns their number.
template <typename Load>
__device__ int radix_pass(Me m, Load load, int count, u64* target, int shift, SortSpace& s) {
    const int segment = (count + 32 * WARPS - 1) / (32 * WARPS) * 32;
    const int first = m.warp * segment + m.lane, last = min((m.warp + 1) * segment, count);
    clear(m, &s.hist[0][0], WARPS * 256);
    __syncthreads();
    for (int i = first; i < last; i += 32 * AT_ONCE) {
        u64 item[AT_ONCE];
#pragma unroll
        for (int k = 0; k < AT_ONCE; ++k) item[k] = i + 32 * k < last ? load(i + 32 * k) : NONE;
#pragma unroll
        for (int k = 0; k < AT_ONCE; ++k)
            if (item[k] != NONE) atomicAdd(&s.hist[m.warp][(item[k] >> shift) & 255], 1u);
    }
    __syncthreads();
    const int span = WARPS * 256 / NT;  // entries per thread, by digit and then by warp
    u32 sum = 0, total;
    for (int e = m.thread * span; e < (m.thread + 1) * span; ++e) sum += s.hist[e % WARPS][e / WARPS];
    u32 offset = prefix_sum(m, sum, total, s.sums);
    for (int e = m.thread * span; e < (m.thread + 1) * span; ++e) {
        const u32 here = s.hist[e % WARPS][e / WARPS];
        s.hist[e % WARPS][e / WARPS] = offset;
        offset += here;
    }
    __syncthreads();
    for (int i = first; i - m.lane < last; i += 32 * AT_ONCE) {
        u64 item[AT_ONCE];
#pragma unroll
        for (int k = 0; k < AT_ONCE; ++k) item[k] = i + 32 * k < last ? load(i + 32 * k) : NONE;
#pragma unroll
        for (int k = 0; k < AT_ONCE; ++k) {
            const bool valid = item[k] != NONE;
            const u32 digit = valid ? (u32)(item[k] >> shift) & 255 : 256;
            const u32 same = __match_any_sync(FULL, digit);
            if (valid) {
                const u32 at = s.hist[m.warp][digit] + __popc(same & ((1u << m.lane) - 1));
                target[at] = item[k];
                __syncwarp(same);
                if ((same >> m.lane) == 1) s.hist[m.warp][digit] = at + 1;
            }
            __syncwarp();
        }
    }
    __syncthreads();
    return total;
}

/// Which columns to sort: those with a reliability in one of the first bins, of equal width.
struct Choice {
    float low, scale;
    int bins;
    float least;  // reliability
    __device__ __forceinline__ int bin(float value) const {
        return (int)fminf(fmaxf((value - low) * scale, 0.0f), WARPS * 256 - 1.0f);
    }
};

/// The reliability with this key.
__device__ __forceinline__ float value_of(u32 key) { return __int_as_float((int)(key >> 31 ? key & 0x7fffffff : ~key)); }

/// The fewest bins with at least `wanted` columns.
__device__ Choice choose(Me m, const float* reliability, int wanted, SortSpace& s) {
    u32* const hist = &s.hist[0][0];
    if (m.thread == 0) s.sums[0] = FULL, s.sums[1] = 0;
    clear(m, hist, WARPS * 256);
    __syncthreads();
    const u32 key = (u32)sort_key(reliability[(int)((u64)m.thread * N / NT)]);
    atomicMin(&s.sums[0], key);
    atomicMax(&s.sums[1], key);
    __syncthreads();
    const float low = value_of(s.sums[0]), high = value_of(s.sums[1]);
    Choice choice = {low, high > low ? WARPS * 256 / (high - low) : 0.0f, WARPS * 256, low};
    __syncthreads();
    if (m.thread == 0) s.sums[0] = FULL;
    __syncthreads();
    float least = low;
    for (int i = m.thread; i < N; i += AT_ONCE * NT) {
        float value[AT_ONCE];
#pragma unroll
        for (int k = 0; k < AT_ONCE; ++k) value[k] = i + k * NT < N ? reliability[i + k * NT] : high;
#pragma unroll
        for (int k = 0; k < AT_ONCE; ++k) {
            least = fminf(least, value[k]);
            if (i + k * NT < N) atomicAdd(&hist[choice.bin(value[k])], 1u);
        }
    }
    atomicMin(&s.sums[0], (u32)sort_key(least));
    __syncthreads();
    choice.least = value_of(s.sums[0]);
    __syncthreads();
    const int span = WARPS * 256 / NT;
    u32 mine = 0, total;
    for (int e = m.thread * span; e < (m.thread + 1) * span; ++e) mine += hist[e];
    int before = prefix_sum(m, mine, total, s.sums);
    int bins = WARPS * 256;
    for (int e = m.thread * span; e < (m.thread + 1) * span; ++e) {
        before += hist[e];
        if (before >= wanted) {
            bins = e + 1;
            break;
        }
    }
    __syncthreads();
    if (m.thread == 0) s.sums[0] = WARPS * 256;
    __syncthreads();
    atomicMin(&s.sums[0], (u32)bins);
    __syncthreads();
    choice.bins = s.sums[0];
    __syncthreads();
    return choice;
}

/// Stable radix sort of the columns by reliability, 8-bit digits, 32 bits of the key at a time, by one
/// block: of all, or of at least the `wanted` first ones. Returns the side of the result; count: how many there are.
__device__ int radix_sort(Me m, const float* reliability, const Lane& lane, int wanted, int& count, SortSpace& s) {
    int from = 1;
    count = N;
    const Choice choice = wanted < N ? choose(m, reliability, wanted, s) : Choice{0, 0, 1, 0};
    count = radix_pass(m, [&](int i) {
        const float value = reliability[i];
        return choice.bin(value) < choice.bins ? sort_key(value) << 32 | (u32)i : NONE;
    }, N, lane->items + N, 32, s);
    for (int shift = 40; shift < 64; shift += 8, from ^= 1) {
        const u64* const source = lane->items + N * from;
        radix_pass(m, [&](int i) { return source[i]; }, count, lane->items + N * (from ^ 1), shift, s);
    }
    return from;
}

/// The same by counting: each bin is divided evenly into as many slots as it has columns, and the few columns of a slot are
/// compared with each other. Result on side 0. False if too many columns are in one slot, as if many are equal.
__device__ bool slot_sort(Me m, const float* reliability, const Lane& lane, int wanted, int& count, SlotSpace& s) {
    if (N >= 1 << 16) return false;
    const Choice choice = choose(m, reliability, wanted, s.sort);
    u32* const before = &s.sort.hist[0][0];  // the columns in the bins before
    const int bins = WARPS * 256, span = bins / NT;
    u32 sum = 0, all;
    for (int e = m.thread * span; e < (m.thread + 1) * span; ++e) sum += e < choice.bins ? before[e] : 0;
    u32 offset = prefix_sum(m, sum, all, s.sort.sums);
    for (int e = m.thread * span; e < (m.thread + 1) * span; ++e) {
        const u32 here = e < choice.bins ? before[e] : 0;
        before[e] = offset;
        offset += here;
    }
    const int total = all, slots = min(total, SLOTS);
    const float fit = (float)slots / total, first = choice.scale > 0 ? choice.low + 1 / choice.scale - choice.least : 0;
    const float widen = first > 0 ? 1 / first : 0;  // for bin 0, which starts at the least reliability
    for (int e = m.thread; e < SLOTS / 2; e += NT) s.ends[e] = 0;
    __syncthreads();
    // all steps are monotone in the reliability, also with rounding
    const auto slot_of = [&](float value) {
        const float t = fminf(fmaxf((value - choice.low) * choice.scale, 0.0f), bins - 1.0f);
        const int b = (int)t;
        if (b >= choice.bins) return -1;
        const int begin = before[b], size = (b + 1 < bins ? (int)before[b + 1] : total) - begin;
        const float part = b ? t - b : (value - choice.least) * widen;
        const int place = begin + max(min((int)(part * size), size - 1), 0);
        return slots == total ? place : min((int)(place * fit), slots - 1);
    };
    for (int i = m.thread; i < N; i += AT_ONCE * NT) {
        float value[AT_ONCE];
#pragma unroll
        for (int k = 0; k < AT_ONCE; ++k) value[k] = i + k * NT < N ? reliability[i + k * NT] : 0;
#pragma unroll
        for (int k = 0; k < AT_ONCE; ++k) {
            const int at = i + k * NT < N ? slot_of(value[k]) : -1;
            if (at >= 0) atomicAdd(&s.ends[at >> 1], 1u << (16 * (at & 1)));
        }
    }
    __syncthreads();
    const int part = (slots / 2 + NT) / NT, from = m.thread * part, to = min(from + part, (slots + 1) / 2);
    u32 most = 0;
    sum = 0;
    for (int e = from; e < to; ++e) {
        const u32 low = s.ends[e] & 0xffff, high = s.ends[e] >> 16;
        most = max(most, max(low, high));
        sum += low + high;
    }
    offset = prefix_sum(m, sum, all, s.sort.sums);
    if (__syncthreads_or(most > 32)) return false;
    for (int e = from; e < to; ++e) {
        const u32 low = s.ends[e] & 0xffff, high = s.ends[e] >> 16;
        s.ends[e] = offset | (offset + low) << 16;
        offset += low + high;
    }
    __syncthreads();
    u64* const mixed = lane->items + N;
    for (int i = m.thread; i < N; i += AT_ONCE * NT) {
        float value[AT_ONCE];
#pragma unroll
        for (int k = 0; k < AT_ONCE; ++k) value[k] = i + k * NT < N ? reliability[i + k * NT] : 0;
#pragma unroll
        for (int k = 0; k < AT_ONCE; ++k) {
            const int at = i + k * NT < N ? slot_of(value[k]) : -1;
            if (at < 0) continue;
            const u32 pair = atomicAdd(&s.ends[at >> 1], 1u << (16 * (at & 1)));
            mixed[pair >> (16 * (at & 1)) & 0xffff] = sort_key(value[k]) << 32 | (u32)(i + k * NT);
        }
    }
    __syncthreads();
    // now each number is the end of its slot
    const auto end_of = [&](int at) { return (int)(s.ends[at >> 1] >> (16 * (at & 1)) & 0xffff); };
    for (int i = m.thread; i < total; i += NT) {
        const u64 item = mixed[i];
        const int at = slot_of(value_of((u32)(item >> 32))), begin = at ? end_of(at - 1) : 0, end = end_of(at);
        int rank = begin;
        if (end - begin > 1)
            for (int k = begin; k < end; ++k) rank += mixed[k] < item;
        lane->items[rank] = item;
        lane->place[(u32)item] = rank;
    }
    __syncthreads();
    count = total;
    return true;
}

/// Sort the columns by (reliability, column). The sorted ones are the low halves of items[side]; place is the inverse. It
/// may stop after the first lane.sorted columns, at least `wanted`.
__device__ int sort_columns(Me m, const float* reliability, Lane& lane, int wanted, Shared& shared) {
    lane.sorted = N;
    if (slot_sort(m, reliability, lane, wanted, lane.sorted, shared.slots)) return 0;
    const int side = radix_sort(m, reliability, lane, wanted, lane.sorted, shared.sort);
    for (int i = m.thread; i < lane.sorted; i += NT) lane->place[(u32)lane->items[N * side + i]] = i;
    __syncthreads();
    return side;
}

// ---- information set ----------------------------------------------------------------------------

/// A fixed pseudorandom vector per row (splitmix64).
__device__ __forceinline__ u64 fingerprint(int row) {
    u64 z = (u64)(row + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return SHORT_PRINTS ? z & 0xffffffffffffull : z;
}

/// Call f(i) for the rows i without pivot in the image of unit vector t: t itself or its list.
template <typename F>
__device__ __forceinline__ void visit(const EliminationSpace& s, const Lane& lane, int t, F f) {
    if (!has(s.pivots, t)) {
        f(t);
        return;
    }
    for (int part = 0; part < LIST / 8; ++part) {
        const uint4 eight = ((const uint4*)lane->list)[M * part + t];
        const u64 half[2] = {(u64)eight.y << 32 | eight.x, (u64)eight.w << 32 | eight.z};
        for (int k = 0; k < 8; ++k) {
            const u32 i = (u32)((k < 4 ? half[0] : half[1]) >> (16 * (k & 3))) & 0xffff;
            if (i == END) return;
            f((int)i);
        }
    }
}

/// Gauss-Jordan elimination of the panel in one warp. A panel column is a set of panel rows, two columns per
/// lane. The pivot row is the first open row of the column, that is one with few holders. In place:
/// afterwards row r is in the set of pivot column j iff the elimination adds pivot row prow[j] to row r.
///
/// One step is one chain of dependent instructions (shuffle, isolate the pivot bit, test, add), so there
/// is no branch in it: a column without open row has no pivot bit and is added to nothing. A step changes only the 32
/// columns of its half. The other half follows when these are done.
template <int W>
__device__ __forceinline__ void eliminate(Me m, EliminationSpace& s, int rows, int columns) {
    u32 v[2][W], open[W];
    int before = 0;  // pivots
#pragma unroll
    for (int w = 0; w < W; ++w) {
        v[0][w] = s.V[m.lane][w], v[1][w] = s.V[32 + m.lane][w];
        open[w] = rows >= 32 * (w + 1) ? FULL : rows > 32 * w ? (1u << (rows - 32 * w)) - 1 : 0;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int end = min(32, columns - 32 * h);
        u32 x[W], pivot[W], closed[W];
#pragma unroll
        for (int w = 0; w < W; ++w) x[w] = v[h][w], pivot[w] = 0, closed[w] = open[w];
#pragma unroll 1
        for (int source = 0; source < end; ++source) {
            u32 u[W], bit[W], some = 0, hit = 0;
#pragma unroll
            for (int w = 0; w < W; ++w) u[w] = __shfl_sync(FULL, x[w], source);
#pragma unroll
            for (int w = 0; w < W; ++w) {
                const u32 y = u[w] & open[w];
                bit[w] = some ? 0 : y & (0u - y);
                some |= y;
            }
#pragma unroll
            for (int w = 0; w < W; ++w) hit |= x[w] & bit[w];
            const bool own = m.lane == source;
            const u32 add = hit && !own ? FULL : 0;
#pragma unroll
            for (int w = 0; w < W; ++w) {
                x[w] ^= u[w] & ~bit[w] & add;
                open[w] &= ~bit[w];
                pivot[w] = own ? bit[w] : pivot[w];
            }
        }
        int row = -1;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            if (pivot[w]) row = 32 * w + __ffs(pivot[w]) - 1;
            closed[w] &= ~open[w];
        }
        const int j = 32 * h + m.lane;
        const u32 found = __ballot_sync(FULL, row >= 0);
        s.prow[j] = row;
        if (row >= 0) s.pivotal[before + __popc(found & ((1u << m.lane) - 1))] = j, s.column_of[row] = j;
        before += __popc(found);
#pragma unroll
        for (int w = 0; w < W; ++w) s.V[j][w] = v[h][w] = x[w];
        __syncwarp();
        // the new pivot rows in the columns of the other half are replaced by what they stand for
#pragma unroll
        for (int w = 0; w < W; ++w) x[w] = v[1 - h][w] & ~closed[w];
#pragma unroll
        for (int w = 0; w < W; ++w)
            for (u32 hit = v[1 - h][w] & closed[w]; hit; hit &= hit - 1) {
                const u32* const by = s.V[s.column_of[32 * w + __ffs(hit) - 1]];
#pragma unroll
                for (int k = 0; k < W; ++k) x[k] ^= by[k];
            }
#pragma unroll
        for (int w = 0; w < W; ++w) v[1 - h][w] = x[w];
        __syncwarp();
    }
#pragma unroll
    for (int w = 0; w < W; ++w) s.V[m.lane][w] = v[0][w];
    u32 closed = 0;
#pragma unroll
    for (int w = 0; w < W; ++w)
        if (w == m.lane)
            closed = ~open[w] & (rows >= 32 * (w + 1) ? FULL : rows > 32 * w ? (1u << (rows - 32 * w)) - 1 : 0);
    if (m.lane < RW) s.done[m.lane] = closed;
    if (m.lane == 0) s.num_pivotal = before;
}

/// The lists after a panel, those of its pivot rows (the first `fresh_lists` ones) and the touched ones,
/// and their log entries.
/// An old list drops its new pivot rows and adds their panel columns, whose sum is z.
/// One thread per list: most have only a few entries.
template <int W>
__device__ __forceinline__ void rewrite(Me m, const Lane& lane, EliminationSpace& s, int fresh_lists, int count,
                                        int logged, int found, int round) {
    const Fingerprints H(lane, s);
    for (int e = m.thread; e < count; e += NT) {
        const bool is_new = e < fresh_lists;
        const int column = is_new ? s.pivotal[e] : 0;
        const int t = is_new ? s.row_of[s.prow[column]] : e - fresh_lists < TMAX ? s.touched[e - fresh_lists]
                                                                                    : lane->queue[e - fresh_lists];
        const auto list = [&](int k) -> u16& { return lane->list[8 * (M * (k / 8) + t) + k % 8]; };
        u32 z[W], held[W];  // held: the rows of the panel without pivot that are in the list
        int size = 0;
        u64 sum = 0, add = 0;
#pragma unroll
        for (int w = 0; w < W; ++w) z[w] = is_new ? s.V[column][w] : 0, held[w] = 0;
        for (int part = is_new ? LIST / 8 : 0; part < LIST / 8; ++part) {
            const uint4 eight = ((const uint4*)lane->list)[M * part + t];
            const u32 two[4] = {eight.x, eight.y, eight.z, eight.w};
            bool last = false;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int i = two[d / 2] >> (16 * (d % 2)) & 0xffff;
                last |= i == END;
                if (last) continue;
                if (!has(s.mark, i)) {
                    if (size != 8 * part + d) list(size) = i;
                    ++size;
                    sum ^= H[i];  // i has no pivot: its own fingerprint
                    continue;
                }
                const int r = s.place[i];
                if (has(s.done, r)) {
                    const u32* const v = s.V[s.column_of[r]];
#pragma unroll
                    for (int w = 0; w < W; ++w) z[w] ^= v[w];
                } else {
#pragma unroll
                    for (int w = 0; w < W; ++w) held[w] ^= w == r >> 5 ? 1u << (r & 31) : 0;
                }
            }
            if (last) break;
        }
        // append the open rows, log the closed ones
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const u32 done = s.done[w];
            for (u32 rest = (z[w] ^ held[w]) & ~done; rest; rest &= rest - 1) {
                const int bit = __ffs(rest) - 1, r = 32 * w + bit, i = s.row_of[r];
                if (size < LIST) list(size) = i;
                ++size;
                sum ^= H[i];
                if (held[w] >> bit & 1) continue;
                const u32 at = atomicAdd(&s.load[r], 1u);
                if (at < HOLD) lane->held[HOLD * i + at] = t;
            }
            for (u32 closed = z[w] & done; closed; closed &= closed - 1)
                add |= 1ull << s.column_of[32 * w + __ffs(closed) - 1];
        }
        if (size < LIST) list(size) = END;
        else if (size > LIST) s.overflow = 1;
        H.set(t, sum);
        lane->log_row[logged + e] = t;
        lane->log_add[logged + e] = add;
        if (is_new) {
            atomicOr(&s.pivots[t >> 5], 1u << (t & 31));
            lane->pivot[t] = s.col[column];
            lane->basis[found + e] = s.col[column];
            lane->seat[found + e] = PW * round + column;
            lane->log_panel[(DC + 2) * (PW * round + column)] = found + e;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void read_ahead(const Problem& p, const u64* sorted, EliminationSpace& s, int i) {
    const int c = (int)(u32)sorted[i], slot = i & (AHEAD - 1);
    s.ahead_col[slot] = (OUT)c;
    for (int d = 0; d < DC; ++d) s.ahead[slot][d] = p.checks[DC * c + d];
}

/// Whether the syndrome is not in the span of the pivots.
__device__ bool syndrome_left(Me m, const u8* syndrome, const Fingerprints& H, EliminationSpace& s) {
    if (m.thread == 0) s.bits[0] = s.bits[1] = 0;
    __syncthreads();
    u64 rest = 0;
    for (int t = m.thread; t < M; t += NT)
        if (syndrome[t]) rest ^= H[t];
    if ((u32)rest) atomicXor(&s.bits[0], (u32)rest);
    if ((u32)(rest >> 32)) atomicXor(&s.bits[1], (u32)(rest >> 32));
    __syncthreads();
    const bool left = (s.bits[0] | s.bits[1]) != 0;
    __syncthreads();
    return left;
}

/// The first independent columns in sorted order, and the log of the elimination.
///
/// Every pivot row has the list of the rows without pivot in its image. A column is dependent on the
/// pivots iff the lists of its checks cancel. The scan tests the sum of their 64-bit fingerprints instead; a
/// false zero has probability 2^-64, or 2^-48 with SHORT_PRINTS. Panels of up to PW columns pass this test and are eliminated
/// together; only the lists that have a new pivot row then change.
/// It ends once there are enough free columns, and pivots for the syndrome.
__device__ Status find_pivots(Me m, const Problem& p, Lane& lane, const u64* sorted, const u8* syndrome,
                              EliminationSpace& s) {
    const Fingerprints H(lane, s);
    clear(m, s.pivots, WM);
    for (int t = m.thread; t < M; t += NT) {
        H.set(t, fingerprint(t));
        lane->pivot[t] = -1;
        lane->load[t] = 0;
    }
    if (m.thread == 0) s.overflow = 0;
    __syncthreads();
    int num_pivots = 0, position = 0, loaded = 0, round = 0, logged = 0;
    bool enough = false;
    while (num_pivots < RANK && position < lane.sorted) {
        if (position - num_pivots >= max(SINGLES, PAIRS) && !syndrome_left(m, syndrome, H, s)) {
            enough = true;
            break;
        }
        // the next columns outside the span of the pivots
        int columns = 0;
        while (columns < PW && position < lane.sorted) {
            if (loaded < min(position + NT, lane.sorted)) {
                const int limit = min(position + AHEAD, lane.sorted);
                for (int i = loaded + m.thread; i < limit; i += NT) read_ahead(p, sorted, s, i);
                loaded = limit;
                __syncthreads();
            }
            const int i = position + m.thread, slot = i & (AHEAD - 1);
            u64 x = 0;
            if (i < lane.sorted)
                for (int d = 0; d < DC; ++d) {
                    const int t = s.ahead[slot][d];
                    if (t >= 0) x ^= H[t];
                }
            u32 found;
            const int j = columns + prefix_sum(m, (u32)(x != 0), found, s.sums);
            if (x != 0 && j < PW) {
                s.col[j] = s.ahead_col[slot];
                s.at[j] = i;
                for (int d = 0; d < DC; ++d) s.checks[j][d] = s.ahead[slot][d];
            }
            __syncthreads();
            if (columns + (int)found >= PW) {
                columns = PW;
                position = s.at[PW - 1] + 1;
            } else {
                columns += found;
                position += NT;
            }
        }
        if (columns == 0) break;

        // the rows of the panel: rows without pivot in the images of its checks
        int rows;
        for (;;) {
            clear(m, s.mark, WM);
            if (m.thread == 0) s.num_rows = 0;
            __syncthreads();
            for (int e = m.thread; e < columns * DC; e += NT) {
                const int t = s.checks[e / DC][e % DC];
                if (t < 0) continue;
                visit(s, lane, t, [&](int i) {
                    const u32 bit = 1u << (i & 31);
                    if (atomicOr(&s.mark[i >> 5], bit) & bit) return;
                    const u32 r = atomicAdd(&s.num_rows, 1u);
                    if (r < RMAX) s.found[r] = i;
                });
            }
            __syncthreads();
            rows = s.num_rows;
            __syncthreads();
            if (rows <= RMAX) break;
            if (columns == 1) return kLongList;
            columns >>= 1;  // rare: take fewer columns
            position = loaded = s.at[columns - 1] + 1;
        }
        {
            // those with the fewest holders first. This is what keeps the images small, as joining the smaller
            // set to the larger does in a union-find: a pivot then changes less than one older
            // list on average, against hundreds for a random row
            const bool valid = m.thread < rows;
            const int i = valid ? s.found[m.thread] : 0;
            const u32 load = valid ? lane->load[i] : 0;
            const int size = load < 1 ? 0 : load < 2 ? 1 : load < 4 ? 2 : load < 8 ? 3 : load < 32 ? 4 : 5;
            u64 total;
            const u64 before = prefix_sum(m, valid ? 1ull << (10 * size) : 0ull, total, s.wide_sums);
            int r = (int)(before >> (10 * size)) & 1023;
            for (int k = 0; k < size; ++k) r += (int)(total >> (10 * k)) & 1023;
            if (valid) {
                s.row_of[r] = i;
                s.load[r] = load;
                s.place[i] = r;
            }
            clear(m, &s.V[0][0], PW * RW);
        }
        __syncthreads();
        for (int e = m.thread; e < columns * DC; e += NT) {
            const int t = s.checks[e / DC][e % DC];
            if (t < 0) continue;
            visit(s, lane, t, [&](int i) {
                const int r = s.place[i];
                atomicXor(&s.V[e / DC][r >> 5], 1u << (r & 31));
            });
        }
        __syncthreads();
        const int ahead = min(position + AHEAD, lane.sorted);
        if (m.warp == 0) {
            if (rows <= 32) eliminate<1>(m, s, rows, columns);
            else if (rows <= 64) eliminate<2>(m, s, rows, columns);
            else if (rows <= 96) eliminate<3>(m, s, rows, columns);
            else if (rows <= 128) eliminate<4>(m, s, rows, columns);
            else eliminate<RW>(m, s, rows, columns);
        } else {
            for (int i = loaded + m.thread - 32; i < ahead; i += NT - 32) read_ahead(p, sorted, s, i);
        }
        loaded = max(loaded, ahead);
        clear(m, s.claimed, WM);
        if (m.thread == 0) s.num_touched = s.scan = 0;
        __syncthreads();

        // the older lists with a new pivot row: from the holders, or by a scan if some are not stored
        const int pivotal = s.num_pivotal;
        if (m.thread < pivotal && s.load[s.prow[s.pivotal[m.thread]]] > HOLD) s.scan = 1;
        __syncthreads();
        if (!s.scan) {
            for (int e = m.thread; e < pivotal * HOLD; e += NT) {
                const int r = s.prow[s.pivotal[e / HOLD]], row = s.row_of[r];
                if (e % HOLD >= (int)s.load[r]) continue;
                const int t = lane->held[HOLD * row + e % HOLD];
                bool holds = false;
                visit(s, lane, t, [&](int i) { holds |= i == row; });
                const u32 bit = 1u << (t & 31);
                if (!holds || (atomicOr(&s.claimed[t >> 5], bit) & bit)) continue;
                const u32 at = atomicAdd(&s.num_touched, 1u);
                touch(lane, s, at, t);
            }
        } else {
            for (int t = m.thread; t < M; t += NT) {
                if (!has(s.pivots, t)) continue;
                bool holds = false;
                visit(s, lane, t, [&](int i) { holds |= has(s.mark, i) && has(s.done, s.place[i]); });
                if (!holds) continue;
                const u32 at = atomicAdd(&s.num_touched, 1u);
                touch(lane, s, at, t);
            }
        }
        __syncthreads();
        const int changes = pivotal + s.num_touched;
        __syncthreads();
        if (logged + changes > LOG || round == ROUNDS) return kLongLog;
        if (rows <= 128) rewrite<4>(m, lane, s, pivotal, changes, logged, num_pivots, round);
        else rewrite<8>(m, lane, s, pivotal, changes, logged, num_pivots, round);
        for (int e = m.thread; e < PW * (DC + 2); e += NT) {
            const int j = e / (DC + 2), d = e % (DC + 2);
            const bool used = j < columns && s.prow[j] >= 0;
            if (d > DC || (used && d == 0)) continue;  // not used, or done by rewrite
            lane->log_panel[PW * (DC + 2) * round + e] = used ? s.checks[j][d - 1] : -1;
        }
        __syncthreads();
        if (m.thread < rows) lane->load[s.row_of[m.thread]] = s.load[m.thread];
        if (m.thread == 0) {
            lane->log_size[2 * round] = logged;
            lane->log_size[2 * round + 1] = changes;
        }
        logged += changes;
        num_pivots += pivotal;
        if (m.thread == 0) lane->reach[2 * round] = position, lane->reach[2 * round + 1] = num_pivots;
        ++round;
        if (FOLLOWED) publish(m, &lane->rounds, round);
        __syncthreads();
        if (s.overflow) return kLongList;
    }
    if (!FOLLOWED && m.thread == 0) lane->rounds = round;
    lane.pivots = num_pivots;
    if (num_pivots == RANK || enough) return kReady;
    if (lane.sorted == N) return kRankTooLow;
    return syndrome_left(m, syndrome, H, s) ? kFewColumns : kReady;
}

/// What the search needs besides the log: the pivot columns as a set, the first free columns, and
/// whether the syndrome is in the span of the pivots.
__device__ Status close_set(Me m, Lane& lane, const u64* sorted, const u8* syndrome, Shared& shared) {
    EliminationSpace& s = shared.elimination;
    const Fingerprints H(lane, s);
    clear(m, lane->taken, WN);
    __syncthreads();
    for (int t = m.thread; t < M; t += NT) {
        const int c = lane->pivot[t];
        if (c >= 0) atomicOr(&lane->taken[c >> 5], 1u << (c & 31));
    }
    const Status status = syndrome_left(m, syndrome, H, s) ? kInconsistent : kReady;
    FreeSpace& open = shared.open;
    lane.all_paired = min(PAIRS, N - lane.pivots);
    lane.num_paired = min(FIRST, lane.all_paired);
    const int wanted = min(max(SINGLES, PAIRS), N - lane.pivots);
    clear(m, open.pivot, N / 32 + 1);
    if (m.thread == 0) open.last = -1;
    __syncthreads();
    for (int k = m.thread; k < lane.pivots; k += NT) {
        const int place = lane->place[lane->basis[k]];
        atomicOr(&open.pivot[place >> 5], 1u << (place & 31));
    }
    __syncthreads();
    int before = 0;
    for (int start = 0; before < wanted; start += NT) {
        const int w = start + m.thread;
        const int rest = lane.sorted - 32 * w;
        u32 v = rest <= 0 ? 0 : ~open.pivot[w] & (rest >= 32 ? FULL : (1u << rest) - 1), found;
        int j = before + (int)prefix_sum(m, (u32)__popc(v), found, open.sums);
        if (j < wanted)
            for (; v; v &= v - 1, ++j) {
                const int place = 32 * w + __ffs(v) - 1;
                if (j < PAIRS) lane->paired[j] = (int)(u32)sorted[place];
                if (j == wanted - 1) open.last = place;
                else if (j >= PAIRS && j + __popc(v) < wanted) break;  // nothing here to note
            }
        before += found;
    }
    __syncthreads();
    lane.last_single = open.last;
    __syncthreads();
    return status;
}

// ---- costs --------------------------------------------------------------------------------------

/// Pair i of indices a > b, in the order (1, 0), (2, 0), (2, 1), ...
__device__ __forceinline__ void pair_of(int i, int& a, int& b) {
    a = (int)((1.0f + sqrtf(1.0f + 8.0f * i)) * 0.5f);
    while (a * (a - 1) / 2 > i) --a;
    while (a * (a + 1) / 2 <= i) ++a;
    b = i - a * (a - 1) / 2;
}

/// The cost of the pivots x of word w, those in the center counted negative: the change of cost by x.
template <typename Space>
__device__ __forceinline__ int signed_cost(const Space& s, int w, u32 x) {
    int sum = 0;
#pragma unroll
    for (int k = 0; k < SIGNS; ++k) sum += s.sign[SIGNS * w + k][(x >> (SIGN_BITS * k)) & ((1 << SIGN_BITS) - 1)];
    return sum;
}

/// Tables of signed costs from the cost of each pivot of the slice, stored at the powers of 2.
template <typename Space>
__device__ __forceinline__ void fill_signs(Me m, Space& s) {
    for (int e = m.thread; e < (int)(sizeof(s.sign) / sizeof(int)); e += NT) {
        const int part_of = e >> SIGN_BITS;
        const u32 value = e & ((1 << SIGN_BITS) - 1);
        if ((value & (value - 1)) == 0) continue;
        int sum = 0;
#pragma unroll
        for (int b = 0; b < SIGN_BITS; ++b) {
            const int part = s.sign[part_of][1 << b];
            if ((value >> b) & 1) sum += part;
        }
        s.sign[part_of][value] = sum;
    }
    __syncthreads();
}

// ---- search -------------------------------------------------------------------------------------

/// Keys order candidates by (cost, a, b): cost, sorted position of a plus 1, index of b plus 1.
__device__ __forceinline__ u64 make_key(i64 cost, int a, int b) {
#ifdef MOST_COST
    cost = min(cost, (i64)MOST_COST);
#endif
    return ((((u64)cost << AB) | (u64)(a + 1)) << BB) | (u64)(b + 1);
}

/// The KEEP smallest keys so far, sorted, in list[0 .. size).
struct Shortlist {
    int size;
    u64 limit;  // keys at or above it cannot enter
};

/// Offer one key per thread (NONE: none). Returns how many were below the limit.
__device__ __forceinline__ u32 offer(Me m, SearchSpace& s, Shortlist& best, u64 key) {
    u32 added;
    const bool enters = key < best.limit;
    const u32 at = prefix_sum(m, (u32)enters, added, s.sums);
    if (added == 0) return 0;
    if (enters) s.list[best.size + at] = key;
    __syncthreads();
    const int size = best.size + added;
    for (int k = m.thread; k < size; k += NT) {
        const u64 mine = s.list[k];
        int rank = 0;
#pragma unroll 8
        for (int e = 0; e < size; ++e) rank += s.list[e] < mine;
        if (rank < KEEP) s.next[rank] = mine;
    }
    __syncthreads();
    best.size = min(size, KEEP);
    if (m.thread < best.size) s.list[m.thread] = s.next[m.thread];
    best.limit = best.size == KEEP ? s.next[KEEP - 1] : NONE;
    __syncthreads();
    return added;
}

/// Order 0, and orders 1 and 2 of the paired columns; without COMMON, order 2 is left to search_groups().
__device__ void offer_pairs(Me m, const Problem& p, const Lane& lane, SearchSpace& s, Shortlist& best, i64 base) {
    const int paired = lane.num_paired;
    if (m.thread < paired) {
        const int c = lane->paired[m.thread];
        s.paired_cost[m.thread] = p.cost[c] + lane->change[c];
        s.paired_place[m.thread] = lane->place[c];
    }
    __syncthreads();
    offer(m, s, best, m.thread == 0 ? make_key(base, -1, -1)
                      : m.thread <= paired ? make_key(base + s.paired_cost[m.thread - 1],
                                                      s.paired_place[m.thread - 1], -1)
                                           : NONE);
    for (int start = 0; COMMON && start < paired * (paired - 1) / 2; start += NT) {
        const int i = start + m.thread;
        u64 key = NONE;
        if (i < paired * (paired - 1) / 2) {
            int a, b;
            pair_of(i, a, b);
            key = make_key(base + s.paired_cost[a] + s.paired_cost[b] - 2 * lane->common[i],
                           s.paired_place[a], b);
        }
        offer(m, s, best, key);
    }
}

// The images of all unit vectors in terms of the pivots would be a large matrix T, and most of the time would be spent on
// it, while few columns matter. So it is never formed:
// - The log applied backwards to 64 vectors at once gives the pivots in their solutions (solve).
// - This gives the center and all that concerns the paired columns, and so a limit for the shortlist.
// - The cost of any other column is bounded from below by the pivots of the center, which can lower it, and
//   some of the others, which cannot. Bounds grow slice by slice, and columns above the limit are dropped. The
//   pivots found first go first: they are in most images.
// - Those with the lowest bounds are solved for, 64 at a time, which lowers the limit.
// Nothing is approximate: a dropped column costs more than the last of the shortlist.

/// Two checks per load if possible.
__device__ __forceinline__ void load_checks(const Problem& p, int c, int (&check)[DC]) {
    if (DC % 2 == 0) {
        const u32* two = (const u32*)(p.checks + DC * c);
#pragma unroll
        for (int d = 0; d < DC; d += 2) {
            const u32 x = two[d / 2];
            check[d] = (short)(x & 0xffff);
            check[d + 1 < DC ? d + 1 : d] = (short)(x >> 16);
        }
    } else {
#pragma unroll
        for (int d = 0; d < DC; ++d) check[d] = p.checks[DC * c + d];
    }
}

/// log_size in shared memory, so that the loads of the log do not wait for it.
__device__ __forceinline__ void read_log(Me m, const Lane& lane, u16* log, int rounds) {
    for (int i = m.thread; i < 2 * rounds; i += NT) log[i] = lane->log_size[i];
}

/// Atomic, 32 bits at a time, which is faster.
__device__ __forceinline__ void xor_into(u32 (&word)[2], u64 x) {
    if ((u32)x) atomicXor(&word[0], (u32)x);
    if (x >> 32) atomicXor(&word[1], (u32)(x >> 32));
}
__device__ __forceinline__ u64 wide(const u32 (&word)[2]) { return word[0] | (u64)word[1] << 32; }

/// Replace the vectors, sets of checks with one vector per bit, by their solutions: image[number] tells which
/// of them contain this pivot. T is a sum over the log, T[t] += T[checks of j] + pivot of j for the
/// panel columns j added to row t, so a sum of rows of T follows by going through the log from the end.
__device__ void solve(Me m, const Lane& lane, SolveSpace& s, int rounds) {
    Pair* const vector = vectors(lane, s);
    clear(m, &s.a[0][0][0], 4 * PW);
    read_log(m, lane, s.log, rounds);
    __syncthreads();
    int start = s.log[2 * (rounds - 1)], changes = s.log[2 * (rounds - 1) + 1];
    int row = m.thread < changes ? lane->log_row[start + m.thread] : 0;
    u64 add = m.thread < changes ? lane->log_add[start + m.thread] : 0;
    for (int round = rounds - 1; round >= 0; --round) {
        auto& a = s.a[round & 1];
        const short* panel = lane->log_panel + PW * (DC + 2) * round;
        const int j = m.thread % PW, part = m.thread / PW;
        // loads for what follows the barrier, and for the next round
        const int pivot = panel[(DC + 2) * j];
        int check[(DC + NT / PW - 1) / (NT / PW)];
#pragma unroll
        for (int k = 0; k < (DC + NT / PW - 1) / (NT / PW); ++k) {
            const int d = k * (NT / PW) + part;
            check[k] = d < DC ? panel[(DC + 2) * j + 1 + d] : -1;
        }
        const int next_start = round ? s.log[2 * round - 2] : 0, next_changes = round ? s.log[2 * round - 1] : 0;
        const int next_row = m.thread < next_changes ? lane->log_row[next_start + m.thread] : 0;
        const u64 next_add = m.thread < next_changes ? lane->log_add[next_start + m.thread] : 0;
        for (int e = m.thread;;) {
            const u64 x = add ? wide(vector[row]) : 0;
            if (x)
                for (; add; add &= add - 1) xor_into(a[__ffsll(add) - 1], x);
            e += NT;
            if (e >= changes) break;
            row = lane->log_row[start + e];
            add = lane->log_add[start + e];
        }
        __syncthreads();
        const u64 x = pivot >= 0 ? wide(a[j]) : 0;
        if (part == 0 && pivot >= 0) lane->image[pivot] = x;
        if (x)
#pragma unroll
            for (int k = 0; k < (DC + NT / PW - 1) / (NT / PW); ++k)
                if (check[k] >= 0) xor_into(vector[check[k]], x);
        if (m.thread < 2 * PW) (&s.a[~round & 1][0][0])[m.thread] = 0;  // not in use since the last barrier
        __syncthreads();
        start = next_start, changes = next_changes, row = next_row, add = next_add;
    }
}

/// The center and the costs of the paired columns, alone and in pairs; signed_cost and queue.
/// Returns the cost of the center, and the number of its pivots.
__device__ i64 solve_pairs(Me m, const Problem& p, const Lane& lane, const u8* syndrome, int rounds,
                           SolveSpace& s, int& size) {
    Pair* const vector = vectors(lane, s);
    for (int t = m.thread; t < M; t += NT) vector[t][0] = syndrome[t] != 0, vector[t][1] = 0;
    for (int i = m.thread; i < 64; i += NT) s.sum.clear(i);
    for (int i = m.thread; i < NPAIRS; i += NT) s.common.clear(i);
    if (m.thread == 0) s.base = 0;
    __syncthreads();
    if (m.thread < lane.num_paired) {
        int check[DC];
        load_checks(p, lane->paired[m.thread], check);
        for (int d = 0; d < DC; ++d)
            if (check[d] >= 0) xor_into(vector[check[d]], 2ull << m.thread);
    }
    __syncthreads();
    solve(m, lane, s, rounds);
    for (int k = m.thread; k < lane.pivots; k += NT) {
        const u64 image = lane->image[k];
        const int column = lane->basis[k], cost = p.cost[column], change = image & 1 ? -cost : cost;
        lane->signed_cost[k] = change;
#if COSTS > 0
        lane->kind[k] = p.cost_kind[column];
#endif
        if (image & 1) atomicAdd((u64*)&s.base, (u64)cost);
        for (u64 rest = image >> 1; rest; rest &= rest - 1) {
            const int a = __ffsll(rest) - 1;
            s.sum.add(a, change);
            for (u64 other = COMMON ? (image >> 1) & ((1ull << a) - 1) : 0; other; other &= other - 1)
                s.common.add(a * (a - 1) / 2 + __ffsll(other) - 1, change);
        }
    }
    __syncthreads();
    if (m.thread < lane.num_paired) lane->change[lane->paired[m.thread]] = s.sum.get(m.thread);
    for (int i = m.thread; i < NPAIRS; i += NT) lane->common[i] = s.common.get(i);
    // the pivots of the center to the front, the others behind them
    size = 0;
    for (int pass = 0; pass < 2; ++pass) {
        int at = pass ? size : 0;
        for (int start = 0; start < lane.pivots; start += NT) {
            const int k = start + m.thread;
            const bool mine = k < lane.pivots && (lane->signed_cost[k] < 0 || (lane->image[k] & 1)) == (pass == 0);
            u32 found;
            const int to = at + prefix_sum(m, (u32)mine, found, s.sums);
            if (mine) lane->queue[to] = k;
            at += found;
        }
        if (pass == 0) size = at;
    }
    const i64 base = s.base;
    __syncthreads();
    return base;
}

/// The part of the pivots queue[first .. first + 32 BW) in T and in the costs of the columns still in play, of which
/// those above the limit are dropped. count < 0: no list yet, all columns. Returns the new count.
/// center: the cost of the pivots of the center in later slices, by which a cost may still fall.
__device__ int bound(Me m, const Problem& p, const Lane& lane, BoundSpace& s, int rounds, int first,
                     int last_paired, i64 base, i64 limit, i64& center, int count, const u64* sorted) {
    clear(m, &s.T[0][0], (M + 1) * BW);
    clear(m, (u32*)s.self, 2 * PW / 4);
    read_log(m, lane, s.log, rounds);
    if (m.thread == 0) s.first = rounds, s.center = 0;
    __syncthreads();
    // the pivots of the slice: where they enter, and their costs
    const int slot = m.thread;
    const bool mine = slot < 32 * BW && first + slot < lane.pivots;
    const int number = mine ? lane->queue[first + slot] : 0;
    const int seat = mine ? lane->seat[number] : -1, cost = mine ? lane->signed_cost[number] : 0;
    if (mine) {
        atomicMin(&s.first, (u32)(seat / PW));
        if (cost < 0) atomicAdd((u64*)&s.center, (u64)(i64)-cost);
    }
    if (slot < 32 * BW) {
        s.sign[slot / SIGN_BITS][1 << (slot % SIGN_BITS)] = cost;
        if (slot % SIGN_BITS == 0) s.sign[slot / SIGN_BITS][0] = 0;
    }
    __syncthreads();
    fill_signs(m, s);
    center -= s.center;
    const int begin = s.first;
    if (mine && seat / PW == begin) s.self[begin & 1][seat % PW] = slot + 1;
    int start = s.log[2 * begin], changes = s.log[2 * begin + 1];
    int target = m.thread < changes ? lane->log_row[start + m.thread] : 0;
    u64 add = m.thread < changes ? lane->log_add[start + m.thread] : 0;
    __syncthreads();
    int check[DC];
    const auto read_panel = [&](int round) {
        const short* entry = lane->log_panel + (DC + 2) * (PW * round + m.thread);
        const bool used = entry[0] >= 0;
#pragma unroll
        for (int d = 0; d < DC; ++d) check[d] = used && entry[1 + d] >= 0 ? entry[1 + d] : M;
    };
    if (m.thread < PW) read_panel(begin);
    for (int round = begin; round < rounds; ++round) {
        if (m.thread < PW) {
            const int j = m.thread, self = s.self[round & 1][j];
            u32 v[BW];
#pragma unroll
            for (int w = 0; w < BW; ++w) v[w] = self && (self - 1) >> 5 == w ? 1u << ((self - 1) & 31) : 0;
#pragma unroll
            for (int d = 0; d < DC; ++d)
#pragma unroll
                for (int w = 0; w < BW; ++w) v[w] ^= s.T[check[d]][w];
#pragma unroll
            for (int w = 0; w < BW; ++w) s.V[j][w] = v[w];
        }
        // loads for the next round
        const bool more = round + 1 < rounds;
        const int next_start = more ? s.log[2 * round + 2] : 0, next_changes = more ? s.log[2 * round + 3] : 0;
        const int next_target = m.thread < next_changes ? lane->log_row[next_start + m.thread] : 0;
        const u64 next_add = m.thread < next_changes ? lane->log_add[next_start + m.thread] : 0;
        if (more && m.thread < PW) read_panel(round + 1);
        __syncthreads();
        for (int e = m.thread;;) {
            if (add) {
                u32 v[BW];
#pragma unroll
                for (int w = 0; w < BW; ++w) v[w] = s.T[target][w];
                for (; add; add &= add - 1) {
                    const u32* column = s.V[__ffsll(add) - 1];
#pragma unroll
                    for (int w = 0; w < BW; ++w) v[w] ^= column[w];
                }
#pragma unroll
                for (int w = 0; w < BW; ++w) s.T[target][w] = v[w];
            }
            e += NT;
            if (e >= changes) break;
            target = lane->log_row[start + e];
            add = lane->log_add[start + e];
        }
        if (m.thread < PW / 4) ((u32*)s.self[round & 1])[m.thread] = 0;
        if (mine && seat / PW == round + 1) s.self[~round & 1][seat % PW] = slot + 1;
        start = next_start, changes = next_changes, target = next_target, add = next_add;
        __syncthreads();
    }
    const int size = count >= 0 ? count : lane.last_single - last_paired;
    int kept = 0;
    for (int from = 0; from < size; from += 4 * NT) {  // four columns at a time hide the latency
        int column[4], check[4][DC];
        i64 cost[4];
        bool valid[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = from + k * NT + m.thread;
            valid[k] = i < size;
            column[k] = !valid[k] ? 0 : count >= 0 ? lane->columns[i] : (int)(u32)sorted[last_paired + 1 + i];
            if (count >= 0) cost[k] = valid[k] ? lane->change[i] : 0;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (count < 0) {
                valid[k] = valid[k] && !has(lane->taken, column[k]);
                cost[k] = base + p.cost[column[k]];
            }
            load_checks(p, column[k], check[k]);
        }
        u32 stay = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            u32 v[BW];
#pragma unroll
            for (int w = 0; w < BW; ++w) v[w] = 0;
#pragma unroll
            for (int d = 0; d < DC; ++d) {
                const int t = check[k][d] < 0 ? M : check[k][d];
#pragma unroll
                for (int w = 0; w < BW; ++w) v[w] ^= s.T[t][w];
            }
            int sum = 0;
#pragma unroll
            for (int w = 0; w < BW; ++w) sum += signed_cost(s, w, v[w]);
            cost[k] += sum;
            if (valid[k] && cost[k] - center <= limit) stay |= 1u << k;
        }
        u32 found;
        int to = kept + prefix_sum(m, (u32)__popc(stay), found, s.sums);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if ((stay >> k) & 1) {
                lane->columns[to] = column[k];  // never past the entries read already
                lane->change[to++] = cost[k];
            }
        kept += found;
    }
    __syncthreads();
    return kept;
}

/// Keep the listed columns whose bound is within the limit and that pass a test.
template <typename Test>
__device__ int drop(Me m, const Lane& lane, u32* sums, int count, i64 limit, Test test) {
    int kept = 0;
    for (int from = 0; from < count; from += NT) {
        const int i = from + m.thread;
        const int column = i < count ? lane->columns[i] : 0;
        const i64 cost = i < count ? lane->change[i] : 0;
        const bool stays = i < count && cost <= limit && test(column, cost);
        u32 found;
        const int to = kept + prefix_sum(m, (u32)stays, found, sums);
        if (stays) {
            lane->columns[to] = column;
            lane->change[to] = cost;
        }
        kept += found;
    }
    __syncthreads();
    return kept;
}

__device__ __forceinline__ i64 cost_limit(const Shortlist& best) {
#ifdef MOST_COST  // such a cost may be any larger one, and NONE is above it
    if (best.limit >> (AB + BB) >= (u64)MOST_COST) return (i64)1 << 62;
#endif
    return best.limit == NONE ? (i64)1 << 62 : (i64)(best.limit >> (AB + BB));
}

/// Solve for up to 64 listed columns with the lowest bounds, offer them, and drop those above the new limit.
__device__ int try_lowest(Me m, const Problem& p, const Lane& lane, SolveSpace& s, Shortlist& best, int rounds,
                          i64 base, int count) {
    Pair* const vector = vectors(lane, s);
    const i64 limit = cost_limit(best);
    for (int i = m.thread; i < 64; i += NT) s.bins[i] = 0, s.sum.clear(i);
    for (int t = m.thread; t < M; t += NT) vector[t][0] = vector[t][1] = 0;
    if (m.thread == 0) s.low = (i64)1 << 62, s.taken = 0;
    __syncthreads();
    i64 low = (i64)1 << 62;
    for (int i = m.thread; i < count; i += NT) low = min(low, lane->change[i]);
    atomicMin((long long*)&s.low, low);
    __syncthreads();
    // 64 bins, the last one for all bounds far above the lowest if there is no limit yet
    low = s.low;
    const i64 width = (min(limit, low + ((i64)1 << 30)) - low) / 64 + 1;
    for (int i = m.thread; i < count; i += NT)
        atomicAdd(&s.bins[min((lane->change[i] - low) / width, (i64)63)], 1u);
    __syncthreads();
    int last = 0;
    u32 total = s.bins[0];
    while (last < 63 && total + s.bins[last + 1] <= 64) total += s.bins[++last];
    __syncthreads();
    // take them out of the list
    int kept = 0;
    for (int from = 0; from < count; from += NT) {
        const int i = from + m.thread;
        const int column = i < count ? lane->columns[i] : 0;
        const i64 cost = i < count ? lane->change[i] : 0;
        bool stays = i < count;
        if (stays && min((cost - low) / width, (i64)63) <= last) {
            const u32 at = atomicAdd(&s.taken, 1u);
            if (at < 64) {
                s.column[at] = column;
                stays = false;
            }
        }
        u32 found;
        const int to = kept + prefix_sum(m, (u32)stays, found, s.sums);
        if (stays) {
            lane->columns[to] = column;
            lane->change[to] = cost;
        }
        kept += found;
    }
    __syncthreads();
    const int taken = min((int)s.taken, 64);
    if (m.thread < taken) {
        int check[DC];
        load_checks(p, s.column[m.thread], check);
        for (int d = 0; d < DC; ++d)
            if (check[d] >= 0) xor_into(vector[check[d]], 1ull << m.thread);
    }
    __syncthreads();
    solve(m, lane, s, rounds);
    for (int k = m.thread; k < lane.pivots; k += NT) {
        const int change = lane->signed_cost[k];
        for (u64 rest = lane->image[k]; rest; rest &= rest - 1)
            s.sum.add(__ffsll(rest) - 1, change);
    }
    __syncthreads();
    u64 key = NONE;
    if (m.thread < taken) {
        const int c = s.column[m.thread];
        key = make_key(base + p.cost[c] + s.sum.get(m.thread), lane->place[c], -1);
    }
    offer(m, s.search, best, key);
    return drop(m, lane, s.sums, kept, cost_limit(best), [](int, i64) { return true; });
}

// ---- many paired columns ------------------------------------------------------------------------
//
// The log is applied to a group of 64 at a time. Each group gives rows of 64 bits, `holders`: which of its columns depend
// on a pivot. A pair of columns costs less than both flips by twice the cost of the pivots that they share. A warp forms
// these sums for one column a and all b of a group: for every pivot of a, a thread adds the cost for 2 of the b.

/// Bit b of the number in lane t becomes bit t of the number in lane b.
__device__ __forceinline__ u32 transpose(int in_warp, u32 x) {
    u32 mask = 0xffff;
#pragma unroll
    for (int o = 16; o; o >>= 1, mask ^= mask << o) {
        const u32 other = __shfl_xor_sync(FULL, x, o);
        x = in_warp & o ? (x & ~mask) | (other & ~mask) >> o : (x & mask) | (other & mask) << o;
    }
    return x;
}

#if COSTS > 0
/// The bits of the columns of a group, for the pivots of the matrix: number `part` of the rows.
__device__ void fill_rows(Me m, const Lane& lane, Matrix& d, int part, int group, int words) {
    u32* const bits = (u32*)(d.rows + 32 * words * part);
    for (int start = m.warp; start < words; start += AT_ONCE * WARPS) {
        u64 row[AT_ONCE];
#pragma unroll
        for (int i = 0; i < AT_ONCE; ++i) {
            const int w = start + i * WARPS, number = w < words ? d.pivot[32 * w + m.lane] : END;
            row[i] = number == END ? 0 : lane->holders[(size_t)M * group + number];
        }
#pragma unroll
        for (int i = 0; i < AT_ONCE; ++i) {
            const int w = start + i * WARPS;
            if (w >= words) break;
            u32* const to = bits + 128 * (w / 2) + w % 2;
            to[2 * m.lane] = transpose(m.lane, (u32)row[i]);
            to[64 + 2 * m.lane] = transpose(m.lane, (u32)(row[i] >> 32));
        }
    }
}

/// Notes the pivots that the columns of this group depend on, as list_pivots(), but in a matrix of bits. The entries of
/// a word have the same cost, so one with many costs has more words. Returns the words of a column, or 0 if there is no
/// room. s.cost, s.cost_low: the sums over the pivots of a column, of the costs and of the negative ones.
__device__ int fill_matrix(Me m, const Problem& p, const Lane& lane, PairsAndPivots& shared, int group, int pivots) {
    PairSpace& s = shared.pairs;
    Matrix& d = shared.matrix;
    if (m.thread < 2 * COSTS) s.of_cost[m.thread] = 0;
    if (m.thread < 64) s.cost[m.thread] = s.cost_low[m.thread] = s.length[m.thread] = 0;
    __syncthreads();
    u32* const listed = (u32*)d.rows;  // number and kind of the pivots: which cost, and its sign
    int active = 0;
    for (int start = 0; start < lane.pivots; start += AT_ONCE * NT) {
        int cost[AT_ONCE], kind[AT_ONCE];
        u64 image[AT_ONCE];
#pragma unroll
        for (int i = 0; i < AT_ONCE; ++i) {
            const int k = start + i * NT + m.thread;
            image[i] = k < pivots ? lane->image[k] : 0;
            cost[i] = k < pivots ? lane->signed_cost[k] : 0;
            kind[i] = k < pivots ? lane->kind[k] : 0;
        }
        int mine = 0;
#pragma unroll
        for (int i = 0; i < AT_ONCE; ++i) {
            const int k = start + i * NT + m.thread;
            kind[i] = image[i] ? 2 * kind[i] + (cost[i] < 0) : 0;
            if (k < lane.pivots) lane->holders[(size_t)M * group + k] = image[i];
            mine += image[i] != 0;
        }
        u32 all;
        int e = active + (int)prefix_sum(m, (u32)mine, all, s.sums);
        active += all;
#pragma unroll
        for (int i = 0; i < AT_ONCE; ++i) {
            if (!image[i]) continue;
            if (e < 64 * WORDS) listed[e] = (u32)kind[i] << 16 | (u32)(start + i * NT + m.thread);
            ++e;
            atomicAdd(&s.of_cost[kind[i]], 1u);
            s.value[kind[i]] = cost[i];
        }
    }
    __syncthreads();
    if (m.thread == 0) {
        int words = 0;
        for (int k = 0; k < 2 * COSTS; ++k) {
            const int size = (s.of_cost[k] + 31) / 32;
            s.of_cost[k] = 32 * words;
            for (int w = words; w < min(words + size, WORDS); ++w) d.cost[w] = s.value[k];
            words += size;
        }
        if (words % 2 && words < WORDS) d.cost[words++] = 0;
        s.task = words;
    }
    __syncthreads();
    const int words = s.task;
    if (words > WORDS || active > 64 * WORDS) return 0;
    for (int i = m.thread; i < 32 * words; i += NT) d.pivot[i] = END;
    __syncthreads();
    for (int e = m.thread; e < active; e += NT)
        d.pivot[atomicAdd(&s.of_cost[listed[e] >> 16], 1u)] = (u16)listed[e];
    __syncthreads();
    fill_rows(m, lane, d, 0, group, words);
    __syncthreads();
    const int c = m.thread % 64;
    i64 sum = 0, low = 0;
    int length = 0;
    for (int w = m.thread / 64; w < words; w += NT / 64) {
        const int size = __popc(((u32*)d.rows)[128 * (w / 2) + w % 2 + 2 * c]);
        const i64 part = (i64)d.cost[w] * size;
        length += size, sum += part, low += min(part, 0ll);
    }
    atomicAdd(&s.length[c], length);
    atomicAdd((u64*)&s.cost[c], (u64)sum);
    atomicAdd((u64*)&s.cost_low[c], (u64)low);
    __syncthreads();
    return words;
}
#endif

/// All pairs of the count columns from number `first` on, with the ones before in the Q groups from `other` on, as far
/// as there are so many. active: from list_pivots(); words: from fill_matrix(); here: whether the pivots have room.
template <int Q>
__device__ void search_group(Me m, const Lane& lane, PairsAndPivots& shared, Shortlist& best, i64 base, int first,
                             int count, int other, int active, int words, bool here) {
    typedef Shared_cost Sum;
    PairSpace& s = shared.pairs;
    const int in_warp = m.thread % 32, groups = min(Q, first / 64 + 1 - other);
    u64* const bits = (u64*)(shared.pivot + (active + 3) / 4 * 4);  // [active][Q]
#if COSTS > 0
    if (words)
        for (int q = 0; q < groups; ++q) fill_rows(m, lane, shared.matrix, 1 + q, other + q, words);
#endif
    if (here && !words)
        for (int start = m.thread; start < active; start += AT_ONCE * NT) {
            int number[AT_ONCE];
            u64 row[AT_ONCE][Q];
#pragma unroll
            for (int i = 0; i < AT_ONCE; ++i) number[i] = start + i * NT < active ? lane->active[start + i * NT] : -1;
#pragma unroll
            for (int i = 0; i < AT_ONCE; ++i)
#pragma unroll
                for (int q = 0; q < Q; ++q)
                    row[i][q] = number[i] >= 0 && q < groups ? lane->holders[(size_t)M * (other + q) + number[i]] : 0;
#pragma unroll
            for (int i = 0; i < AT_ONCE; ++i)
                if (number[i] >= 0)
#pragma unroll
                    for (int q = 0; q < Q; ++q) bits[Q * (start + i * NT) + q] = row[i][q];
        }
    i64 with[2 * Q], low = (i64)1 << 62;
#pragma unroll
    for (int h = 0; h < 2 * Q; ++h) {
        const int b = 64 * other + 32 * h + in_warp;
        with[h] = base + (b >= 1 && b <= lane.all_paired ? lane->pair_cost[b] : 0);
        if (h < groups) low = min(low, base + lane->pair_low[other + h]);
    }
    u64 left = (count == 64 ? ~0ull : (1ull << count) - 1) & (first ? ~0ull : ~1ull);  // column 0 is none
    while (left) {
        __syncthreads();
        if (m.thread == 0) s.again = 0, s.count = s.task = 0;
        __syncthreads();
        const i64 limit = cost_limit(best);
        while (true) {
            int j = in_warp == 0 ? (int)atomicAdd(&s.task, 1u) : 0;
            j = __shfl_sync(FULL, j, 0);
            if (j >= count) break;
            if (!(left >> j & 1) || low + s.cost_low[j] > limit) continue;
            const int a = first + j, length = words ? 0 : s.length[j];
            Sum sum[2 * Q];
#pragma unroll
            for (int h = 0; h < 2 * Q; ++h) sum[h] = 0;
#if COSTS > 0
            const u64* const rows = shared.matrix.rows;
            for (int from = 0; from < words; from += AT_ONCE) {
#pragma unroll
                for (int w = from; w < from + AT_ONCE; w += 2) {
                    if (w >= words) break;
                    const u64 mine = rows[32 * w + j];
                    const Sum one = shared.matrix.cost[w], two = shared.matrix.cost[w + 1];
#pragma unroll
                    for (int h = 0; h < 2 * Q; ++h)
                        if (h < 2 * groups) {
                            const u64 both = mine & rows[32 * (words * (1 + h / 2) + w) + h % 2 * 32 + in_warp];
                            sum[h] += one * __popc((u32)both) + two * __popc((u32)(both >> 32));
                        }
                }
            }
#endif
            for (int from = 0; from < length; from += 32) {
                const int size = min(32, length - from);
                const int e = in_warp >= size ? -1 : from < SHORT ? s.member[j][from + in_warp]
                                                                  : lane->members[(size_t)M * j + from + in_warp];
                const auto load = [&](int e, u32 (&columns)[2 * Q], Sum& cost) {
                    if (here) {
                        cost = shared.pivot[e];
                        if (Q % 2 == 0) {
#pragma unroll
                            for (int q = 0; q < Q; q += 2) {
                                const uint4 x = *(const uint4*)&bits[Q * e + q];
                                columns[2 * q] = x.x, columns[2 * q + 1] = x.y;
                                columns[(2 * q + 2) % (2 * Q)] = x.z, columns[(2 * q + 3) % (2 * Q)] = x.w;
                            }
                        } else {
                            const u64 x = bits[Q * e];
                            columns[0] = (u32)x, columns[1] = (u32)(x >> 32);
                        }
                    } else {
                        const int number = lane->active[e];
                        cost = lane->signed_cost[number];
#pragma unroll
                        for (int q = 0; q < Q; ++q) {
                            const u64 row = q < groups ? lane->holders[(size_t)M * (other + q) + number] : 0;
                            columns[2 * q] = (u32)row, columns[2 * q + 1] = (u32)(row >> 32);
                        }
                    }
                };
                u32 columns[2 * Q];
                Sum cost = 0;
                if (size < 16) {  // one pivot after the other, each with all columns b
                    for (int i = 0; i < size; ++i) {
                        load(__shfl_sync(FULL, e, i), columns, cost);
#pragma unroll
                        for (int h = 0; h < 2 * Q; ++h) sum[h] += cost & -(Sum)(columns[h] >> in_warp & 1);
                    }
                    continue;
                }
                // or each lane has a pivot, and then the pivots of its columns b; those of equal cost are counted
#pragma unroll
                for (int h = 0; h < 2 * Q; ++h) columns[h] = 0;
                if (e >= 0) load(e, columns, cost);
#pragma unroll
                for (int h = 0; h < 2 * Q; ++h) columns[h] = transpose(in_warp, columns[h]);
                for (u32 rest = size == 32 ? FULL : (1u << size) - 1; rest;) {
                    const Sum one = __shfl_sync(FULL, cost, __ffs(rest) - 1);
                    const u32 equal = __ballot_sync(FULL, cost == one) & rest;
#pragma unroll
                    for (int h = 0; h < 2 * Q; ++h) sum[h] += one * __popc(columns[h] & equal);
                    rest &= ~equal;
                }
            }
            u32 low_enough = 0;  // bit h
#pragma unroll
            for (int h = 0; h < 2 * Q; ++h) {
                const int b = 64 * other + 32 * h + in_warp;
                low_enough |= (u32)(b >= 1 && b < a && with[h] + s.cost[j] - 2 * (i64)sum[h] <= limit) << h;
            }
            if (!__any_sync(FULL, low_enough != 0)) continue;  // as most of the time
            const int place = lane->place[lane->paired[a - 1]];
            const auto key_of = [&](int h) {
                return low_enough >> h & 1 ? make_key(with[h] + s.cost[j] - 2 * (i64)sum[h], place,
                                                      64 * other + 32 * h + in_warp - 1) : NONE;
            };
            u32 enters[2 * Q], size = 0;
#pragma unroll
            for (int h = 0; h < 2 * Q; ++h) {
                enters[h] = __ballot_sync(FULL, key_of(h) < best.limit);
                size += __popc(enters[h]);
            }
            if (!size) continue;
            int to = __shfl_sync(FULL, in_warp == 0 ? (int)atomicAdd(&s.count, size) : 0, 0);
            const bool fits = to + (int)size <= FOUND;
            if (!fits && in_warp == 0) atomicOr(&s.again, 1ull << j);
#pragma unroll
            for (int h = 0; h < 2 * Q; ++h) {
                const int at = to + __popc(enters[h] & ((1u << in_warp) - 1));
                if (enters[h] >> in_warp & 1 && at < FOUND) s.found[at] = fits ? key_of(h) : NONE;
                to += __popc(enters[h]);
            }
        }
        __syncthreads();
        const int found = min((int)s.count, FOUND);
        left = s.again;
        __syncthreads();
        for (int i = m.thread; i - m.thread < found; i += NT) offer(m, s.search, best, i < found ? s.found[i] : NONE);
    }
    __syncthreads();
}

/// All pairs of the count columns from number `first` on, with the ones before.
__device__ void search_before(Me m, const Lane& lane, PairsAndPivots& shared, Shortlist& best, i64 base, int first,
                              int count, int active, int words) {
    // groups that fit into shared memory at once
    const int room = words ? (int)(sizeof(shared.matrix.rows) / 8) / (32 * words) - 1
                           : ((FREE_ROOM - 3) / max(active, 1) - 1) / 2;
    if (room >= 4)
        for (int other = 0; 64 * other <= first; other += 4)
            search_group<4>(m, lane, shared, best, base, first, count, other, active, words, true);
    else
        for (int other = 0; 64 * other <= first; ++other)
            search_group<1>(m, lane, shared, best, base, first, count, other, active, words, room > 0);
}

/// Notes the pivots that the columns of this group depend on: lane->holders, lane->active and shared.pivot by pivot, the
/// others by column. Returns how many there are.
__device__ int list_pivots(Me m, const Lane& lane, PairsAndPivots& shared, int group, int pivots) {
    PairSpace& t = shared.pairs;
    for (int i = m.thread; i < 64; i += NT) t.sum.clear(i), t.gain.clear(i), t.length[i] = 0;
    __syncthreads();
    int active = 0;
    for (int start = 0; start < lane.pivots; start += AT_ONCE * NT) {
        int change[AT_ONCE];
        u64 image[AT_ONCE];
        int mine = 0;
#pragma unroll
        for (int i = 0; i < AT_ONCE; ++i) {
            const int k = start + i * NT + m.thread;
            image[i] = k < pivots ? lane->image[k] : 0;
            change[i] = k < pivots ? lane->signed_cost[k] : 0;
        }
#pragma unroll
        for (int i = 0; i < AT_ONCE; ++i) {
            const int k = start + i * NT + m.thread;
            if (!group) image[i] &= ~1ull;
            if (k < lane.pivots) lane->holders[(size_t)M * group + k] = image[i];
            mine += image[i] != 0;
        }
        u32 all;
        int e = active + (int)prefix_sum(m, (u32)mine, all, t.sums);
        active += all;
#pragma unroll
        for (int i = 0; i < AT_ONCE; ++i) {
            if (!image[i]) continue;
            lane->active[e] = (u16)(start + i * NT + m.thread);
            if (e < FREE_ROOM) shared.pivot[e] = change[i];
            for (u64 rest = image[i]; rest; rest &= rest - 1) {
                const int j = __ffsll(rest) - 1;
                t.sum.add(j, change[i]);
                if (change[i] < 0) t.gain.add(j, change[i]);
                const int at = atomicAdd(&t.length[j], 1);
                if (at < SHORT) t.member[j][at] = (u16)e;
                else lane->members[(size_t)M * j + at] = (u16)e;
            }
            ++e;
        }
    }
    __syncthreads();
    const int c = m.thread;
    if (c < 64) t.cost[c] = t.sum.get(c), t.cost_low[c] = t.gain.get(c);
    __syncthreads();
    return active;
}

/// Orders 1 and 2 of the paired columns after the FIRST ones, whose images are there from solve_pairs().
__device__ Status search_groups(Me m, const Problem& p, const Lane& lane, Shared& shared, Shortlist& best, i64 base) {
    SolveSpace& s = shared.solve;
    Pair* const vector = vectors(lane, s);
    bool dense = false;  // whether a matrix would have been faster for the group before
    for (int group = 0; group == 0 || 64 * group <= lane.all_paired; ++group) {
        const int first = 64 * group, count = min(64, lane.all_paired + 1 - first);
        const int number = first + m.thread;  // of this thread's column
        const int column = m.thread < count && number > 0 ? lane->paired[number - 1] : -1;
        // the pivots that these columns can depend on: those up to the round that has read the last column
        int pivots = lane.pivots;
        if (group) {
            for (int k = m.thread; k < M; k += NT) vector[k][0] = vector[k][1] = 0;
            const int last = lane->place[lane->paired[first + count - 2]];
            int rounds = 1;
            while (rounds < (int)lane->rounds && lane->reach[2 * rounds - 2] <= last) ++rounds;
            pivots = lane->reach[2 * rounds - 1];
            __syncthreads();
            if (column >= 0) {
                int check[DC];
                load_checks(p, column, check);
                for (int d = 0; d < DC; ++d)
                    if (check[d] >= 0) xor_into(vector[check[d]], 1ull << m.thread);
            }
            __syncthreads();
            solve(m, lane, s, rounds);
        }
        PairSpace& t = shared.pairs.pairs;  // from here on in the place of s, but for the shortlist
        int words = 0, active = 0;
#if COSTS > 0
        if (dense) words = fill_matrix(m, p, lane, shared.pairs, group, pivots);
#endif
        if (!words) active = list_pivots(m, lane, shared.pairs, group, pivots);
        if (m.thread == 0) t.low = (i64)1 << 62;
        __syncthreads();
        i64 mine = 0, least = (i64)1 << 62;
        if (column >= 0) {
            mine = p.cost[column] + t.cost[m.thread];
            lane->pair_cost[number] = mine;
            least = p.cost[column] + t.cost_low[m.thread];
        }
#if OWN_COSTS  // as the largest cost of the shot is not known: the sum of the costs without their signs
        const bool heavy = !ROOMY && t.cost[m.thread % 64] - 2 * t.cost_low[m.thread % 64] >= 1ll << 31;
#else
        const bool heavy = !ROOMY && (u64)t.length[m.thread % 64] * WEIGHTIEST >= 1ull << 31;
#endif
        if (__syncthreads_or(heavy)) return kHeavySum;
        if (m.thread < 64) t.cost[m.thread] = mine, t.cost_low[m.thread] = least;
        atomicMin(&t.low, (long long)least);
        if (group) offer(m, t.search, best, column >= 0 ? make_key(base + mine, lane->place[column], -1) : NONE);
        __syncthreads();
        if (m.thread == 0) lane->pair_low[group] = t.low, t.task = 0;
#if COSTS > 0
        __syncthreads();
        {   // instructions of a warp for the pairs of a column: 100 for 32 of its pivots, or 10 for each word
            const int length = m.thread < count ? t.length[m.thread] : 0;
            if (length) atomicAdd(&t.task, (u32)(length / 32 * 100 + min(length % 32 * 12, 100)));
            __syncthreads();
            dense = t.task > (u32)(10 * count * (words ? words : active / 32 + 2 * COSTS));
        }
#endif
        __syncthreads();
        if (group || !COMMON)  // else the pairs are done
            search_before(m, lane, shared.pairs, best, base, first, count, active, words);
    }
    return kReady;
}

/// The shortlist: the KEEP best of the orders 0, 1 and 2.
__device__ Status search(Me m, const Problem& p, const Lane& lane, const u8* syndrome, const u64* sorted,
                               Shared& shared, Shortlist& best) {
    const int rounds = lane->rounds;
    best = {0, NONE};
    int in_center;
    const i64 base = solve_pairs(m, p, lane, syndrome, rounds, shared.solve, in_center);
    offer_pairs(m, p, lane, shared.solve.search, best, base);
    const Status status = search_groups(m, p, lane, shared, best, base);
    if (status != kReady) return status;
    const int last_paired = lane.all_paired ? lane->place[lane->paired[lane.all_paired - 1]] : -1;
    i64 center = base;
    bool tried = false;
    for (int first = 0, count = -1; count;) {
        const bool complete = first >= lane.pivots;
        if (first >= in_center && count >= 0 && !complete && (count <= 64 || (count <= MANY && !tried))) {
            count = try_lowest(m, p, lane, shared.solve, best, rounds, base, count);
            tried = true;
        } else if (!complete) {
            const u64 mine = m.thread < best.size ? shared.solve.search.list[m.thread] : NONE;
            __syncthreads();
            count = bound(m, p, lane, shared.bound, rounds, first, last_paired, base, cost_limit(best), center, count,
                          sorted);
            first += 32 * BW;
            tried = false;
            if (m.thread < best.size) shared.solve.search.list[m.thread] = mine;
            __syncthreads();
        } else {  // the bounds are the costs
            for (int from = 0; from < count; from += NT) {
                const int i = from + m.thread;
                offer(m, shared.solve.search, best,
                      i < count ? make_key(lane->change[i], lane->place[lane->columns[i]], -1) : NONE);
            }
            count = 0;
        }
    }
    return kReady;
}

/// image[number]: which words of the shortlist have the pivot.
__device__ void solve_words(Me m, const Problem& p, const Lane& lane, const u8* syndrome, const u64* sorted,
                            SolveSpace& s, int kept, u64 key) {
    Pair* const vector = vectors(lane, s);
    for (int t = m.thread; t < M; t += NT) vector[t][0] = syndrome[t] ? (u32)((1ull << kept) - 1) : 0, vector[t][1] = 0;
    __syncthreads();
    if (m.thread < kept) {
        const int at = (int)((key >> BB) & ((1u << AB) - 1)) - 1, b = (int)(key & ((1u << BB) - 1)) - 1;
        const int flips[2] = {at < 0 ? -1 : (int)(u32)sorted[at], b < 0 ? -1 : lane->paired[b]};
        for (int f = 0; f < 2; ++f) {
            if (flips[f] < 0) continue;
            int check[DC];
            load_checks(p, flips[f], check);
            for (int d = 0; d < DC; ++d)
                if (check[d] >= 0) xor_into(vector[check[d]], 1ull << m.thread);
        }
    }
    __syncthreads();
    solve(m, lane, s, lane->rounds);
}

// ---- descent ------------------------------------------------------------------------------------

/// Flip a column in candidate j. A column is listed when it enters its first candidate.
__device__ __forceinline__ void flip(const Lane& lane, DescentSpace& s, int column, int j) {
    if (atomicXor(&lane->member[column], 1u << j) == 0) {
        const u32 at = atomicAdd(&s.num_columns, 1u);
        if (at < UMAX) s.columns[at] = column;
    }
}

/// The columns of a move, their costs, and in which candidates they are.
struct Move {
    int column[MW], cost[MW];
    u32 member[MW];
    /// of(c): in which candidates column c is.
    template <typename F>
    __device__ __forceinline__ Move(const Problem& p, const F& of, int move) {
#pragma unroll
        for (int k = 0; k < MW; ++k) column[k] = p.move_columns[MW * move + k];
#pragma unroll
        for (int k = 0; k < MW; ++k)
            cost[k] = !OWN_COSTS ? p.move_costs[MW * move + k] : column[k] >= 0 ? p.cost[column[k]] : 0;
#pragma unroll
        for (int k = 0; k < MW; ++k) member[k] = column[k] >= 0 ? of(column[k]) : 0;
    }
    /// By how much it lowers the cost of candidate j.
    __device__ __forceinline__ int gain(int j) const {
        int sum = 0;
#pragma unroll
        for (int k = 0; k < MW; ++k) sum += (member[k] >> j) & 1 ? cost[k] : -cost[k];
        return sum;
    }
};
__device__ __forceinline__ u64 make_gain(int gain, int move) { return ((u64)gain << 32) | ~(u32)move; }

/// Greedy descent of candidate j by one warp: the move of largest gain, lowest index on ties, until none has a positive
/// gain. The first `size` of the `room` entries of `list` always hold exactly the moves of positive gain. Such a move has
/// two columns in the candidate, or one that costs more than its others: see pairs.py. own: the `length` columns of the
/// candidate, at most own_room. of: as in Move; flip(c): flips column c in the candidate. False if there is no room.
template <typename F, typename G>
__device__ bool descend(Me m, const Problem& p, const F& of, const G& flip, int j, u64* list, int room, OUT* own,
                        int own_room, int size, int length) {
    bool fits = length <= own_room;
    while (size > 0 && fits) {
        __syncwarp();
        u64 top = 0;
        for (int i = m.lane; i < size; i += 32) top = max(top, list[i]);
        for (int o = 16; o; o >>= 1) top = max(top, (u64)__shfl_xor_sync(FULL, top, o));
        const int move = (int)~(u32)top;
        int flipped[MW];
        for (int k = 0; k < MW; ++k) flipped[k] = p.move_columns[MW * move + k];
        int mine = -1;  // the one that this thread flips
        for (int k = 0; k < MW; ++k)
            if (m.lane == k) mine = flipped[k];
        if (mine >= 0) flip(mine);
        // the columns of the word
        u32 left = 0;  // flipped columns that left it
        int kept = 0;
        for (int start = 0; start < length; start += 32) {
            const int i = start + m.lane, c = i < length ? own[i] : -1;
            bool stays = c >= 0;
            for (int k = 0; k < MW; ++k)
                if (__any_sync(FULL, c >= 0 && c == flipped[k])) left |= 1u << k, stays &= c != flipped[k];
            const u32 all = __ballot_sync(FULL, stays);
            if (stays) own[kept + __popc(all & ((1u << m.lane) - 1))] = (OUT)c;
            __syncwarp();
            kept += __popc(all);
        }
        const bool enters = mine >= 0 && !(left >> m.lane & 1);
        const u32 entering = __ballot_sync(FULL, enters);
        length = kept + __popc(entering);
        fits = length <= own_room;
        if (!fits) break;
        if (enters) own[kept + __popc(entering & ((1u << m.lane) - 1))] = (OUT)mine;
        // drop the moves that meet a flipped column, then add those with a positive gain now
        kept = 0;
        for (int start = 0; start < size; start += 32) {
            const int i = start + m.lane;
            u64 entry = 0;
            if (i < size) {
                entry = list[i];
                const int* in_move = &p.move_columns[MW * (int)~(u32)entry];
                bool meets = false;
                for (int k = 0; k < MW; ++k)
                    for (int l = 0; l < MW; ++l) meets |= in_move[k] >= 0 && in_move[k] == flipped[l];
                if (meets) entry = 0;
            }
            const u32 stay = __ballot_sync(FULL, entry != 0);
            if (entry) list[kept + __popc(stay & ((1u << m.lane) - 1))] = entry;
            __syncwarp();
            kept += __popc(stay);
        }
        size = kept;
        const auto add = [&](u64 entry) {
            const u32 all = __ballot_sync(FULL, entry != 0);
            const int at = size + __popc(all & ((1u << m.lane) - 1));
            if (entry && at < room) list[at] = entry;
            size += __popc(all);
            fits = size <= room;
            return fits;
        };
        // each move from its first flipped column f, and the first other column c of the move in the word, if any
        const auto entry_of = [&](int next, int f, int c) -> u64 {
            const Move x(p, of, next);
            bool counts = true, before = true;  // whether f is still to come
            int first = -1;
#pragma unroll
            for (int k = MW - 1; k >= 0; --k)
                if (x.column[k] != f && (x.member[k] >> j) & 1) first = x.column[k];
            for (int l = 0; l < MW; ++l) {
                before &= flipped[l] != f;
#pragma unroll
                for (int k = 0; k < MW; ++k) counts &= !(before && x.column[k] >= 0 && x.column[k] == flipped[l]);
            }
            const int gain = x.gain(j);
            return counts && first == c && gain > 0 ? make_gain(gain, next) : 0;
        };
        // from the moves of each flipped column, if it has few of them; else from the pairs of a flipped column and one of the word
        const bool listed = DM < 2 * length;
        for (int start = 0; listed && start < MW * DM && fits; start += 32) {
            const int i = start + m.lane;
            int f = -1;
#pragma unroll
            for (int l = 0; l < MW; ++l)
                if (l == i / DM) f = flipped[l];
            const int next = f >= 0 ? p.column_moves[DM * f + i % DM] : -1;
            u64 entry = 0;
            if (next >= 0) {
                const Move x(p, of, next);
                bool counts = true, before = true;  // not a move that an earlier flipped column has as well
                for (int l = 0; l < MW; ++l) {
                    before &= flipped[l] != f;
#pragma unroll
                    for (int k = 0; k < MW; ++k) counts &= !(before && x.column[k] >= 0 && x.column[k] == flipped[l]);
                }
                const int gain = x.gain(j);
                if (counts && gain > 0) entry = make_gain(gain, next);
            }
            add(entry);
        }
        for (int start = 0; !listed && start < MW * length && fits; start += 32 * AT_ONCE) {
            int c[AT_ONCE], f[AT_ONCE], begin[AT_ONCE], size_of[AT_ONCE], all = 0;
            int4 slot[AT_ONCE];
#pragma unroll
            for (int n = 0; n < AT_ONCE; ++n) {
                const int i = start + 32 * n + m.lane, k = i / length;
                c[n] = i < MW * length ? own[i % length] : -1;
                f[n] = -1;
                for (int l = 0; l < MW; ++l)
                    if (l == k) f[n] = flipped[l];
                if (c[n] == f[n]) c[n] = -1;
            }
#pragma unroll
            for (int n = 0; n < AT_ONCE; ++n)
                if (c[n] >= 0 && f[n] >= 0) slot[n] = p.pairs.slots[slot_of_pair(c[n], f[n])];
#pragma unroll
            for (int n = 0; n < AT_ONCE; ++n) {
                begin[n] = size_of[n] = 0;
                if (c[n] >= 0 && f[n] >= 0) moves_of_pair(p.pairs, c[n], f[n], begin[n], size_of[n], slot[n]);
                all += size_of[n];
            }
            each_of_ranges(m.lane, 0, all, [&](int, int owner, int at) {
                int next = -1, column = -1, by = -1;
#pragma unroll
                for (int n = 0; n < AT_ONCE; ++n) {
                    const int size = __shfl_sync(FULL, size_of[n], owner), from = __shfl_sync(FULL, begin[n], owner);
                    const int one = __shfl_sync(FULL, c[n], owner), two = __shfl_sync(FULL, f[n], owner);
                    if (at >= 0 && at < size) next = from + at, column = one, by = two;
                    at = at < size ? -1 : at - size;
                }
                return add(next >= 0 ? entry_of(p.pairs.moves[next], by, column) : 0);
            });
        }
        if (SINGLE && fits && !listed) {
            const int begin = mine >= 0 ? p.lone_start(mine) : 0;
            const int count = enters ? p.lone_start(mine + 1) - begin : 0;
            each_of_ranges(m.lane, begin, count, [&](int at, int owner, int) {
                const int by = __shfl_sync(FULL, mine, owner);
                return add(at >= 0 && p.is_move(at) ? entry_of(p.lone_move(at), by, -1) : 0);
            });
        }
    }
    return fits;
}

/// The words from number `from` of the shortlist on, `kept` of them, and the optional extra word after them, lowered and
/// written out.
__device__ Status finish_some(Me m, const Args& a, const Problem& p, const Lane& lane, const u64* sorted, int index,
                              DescentSpace& s, int from, int kept, const u32* extra) {
    const int words = kept + (extra != 0);
    if (m.thread <= KEEP) s.count[m.thread] = 0;
    if (m.thread == 0) s.num_columns = s.overflow = 0;
    if (m.thread < kept) {
        const u64 key = s.key[from + m.thread];
        const int at = (int)((key >> BB) & ((1u << AB) - 1)) - 1, b = (int)(key & ((1u << BB) - 1)) - 1;
        const int flips[2] = {at < 0 ? -1 : (int)(u32)sorted[at], b < 0 ? -1 : lane->paired[b]};
        for (int f = 0; f < 2; ++f) s.flips[m.thread][f] = flips[f];
    }
    __syncthreads();
    if (kept) {
        for (int k = m.thread; k < lane.pivots; k += NT) {
            const u32 words_of = (u32)lane->image[k] >> from & ((1u << kept) - 1);
            if (!words_of) continue;
            const u32 at = atomicAdd(&s.num_columns, 1u);
            const int c = lane->basis[k];
            if (at < UMAX) s.columns[at] = c;
            lane->member[c] = words_of;
        }
        __syncthreads();
        for (int i = m.thread; i < 2 * kept; i += NT)
            if (s.flips[i / 2][i % 2] >= 0) flip(lane, s, s.flips[i / 2][i % 2], i / 2);
    }
    if (extra)
        for (int w = m.thread; w < WN; w += NT)
            for (u32 v = extra[w]; v; v &= v - 1) flip(lane, s, 32 * w + __ffs(v) - 1, kept);
    __syncthreads();
    const int columns = s.num_columns;
    __syncthreads();
    bool failed = columns > UMAX;
#if MOVES > 0
    if (!failed) {
        for (int i = m.thread; i < columns; i += NT) s.member[i] = lane->member[s.columns[i]];
        __syncthreads();
        const auto of = [&](int c) { return lane->member[c]; };
        const auto add = [&](const Move& x, int move, u32 active) {
            for (; active; active &= active - 1) {
                const int j = __ffs(active) - 1, gain = x.gain(j);
                if (gain <= 0) continue;
                const u32 at = atomicAdd(&s.count[j], 1u);
                if (at < (u32)(s.first[j + 1] - s.first[j])) s.gains[s.first[j] + at] = make_gain(gain, move);
                else s.overflow = 1;
            }
        };
        if (m.thread < KEEP + 2) s.first[m.thread] = PMAX * m.thread;
        __syncthreads();
        for (int attempt = 0; attempt < 2; ++attempt) {
            // all pairs of columns: number i and the one `apart` places further on, in a circle
            const int all = columns * (columns - 1) / 2;
            for (int start = 32 * m.warp; start < all; start += NT) {
                const int e = start + m.lane;
                int begin = 0, count = 0, c = 0, d = 0;
                if (e < all) {
                    const int i = e % columns, other = i + e / columns + 1, k = other < columns ? other : other - columns;
                    c = s.columns[i], d = s.columns[k];
                    if ((s.member[i] & s.member[k]) && c != d) 
                        moves_of_pair(p.pairs, c, d, begin, count, p.pairs.slots[slot_of_pair(c, d)]);
                }
                each_of_ranges(m.lane, begin, count, [&](int at, int owner, int) {
                    const int one = __shfl_sync(FULL, c, owner), two = __shfl_sync(FULL, d, owner);
                    if (at < 0) return true;
                    const int move = p.pairs.moves[at];
                    const Move x(p, of, move);
                    // in the candidates in which these are the first two of its columns
                    u32 active = FULL;
                    int met = 0;
#pragma unroll
                    for (int k = 0; k < MW; ++k) {
                        const bool is = x.column[k] == one || x.column[k] == two;
                        if (is) active &= x.member[k], ++met;
                        else if (met < 2) active &= ~x.member[k];
                    }
                    add(x, move, active);
                    return true;
                });
            }
            if (SINGLE)
                for (int i = m.thread; i < columns; i += NT) {
                    const int c = s.columns[i];
                    for (int at = p.lone_start(c); at < p.lone_start(c + 1) && p.is_move(at); ++at) {
                        const int move = p.lone_move(at);
                        const Move x(p, of, move);
                        u32 active = FULL;
#pragma unroll
                        for (int k = 0; k < MW; ++k) active &= x.column[k] == c ? x.member[k] : ~x.member[k];
                        add(x, move, active);
                    }
                }
            __syncthreads();
            const bool again = attempt == 0 && s.overflow;
            __syncthreads();
            if (!again) break;
            if (m.thread == 0) {
                int total = 0;
                for (int j = 0; j < words; ++j) total += s.count[j];
                const int more = ((KEEP + 1) * PMAX - total) / words;  // room for each to grow
                for (int j = 0; j < words && more > 0; ++j) s.first[j + 1] = s.first[j] + s.count[j] + more;
                for (int j = 0; j < words; ++j) s.count[j] = 0;
                s.overflow = 0;
            }
            __syncthreads();
        }
        __syncthreads();
        failed = s.overflow != 0;
        __syncthreads();
        if (!failed)
            for (int j = m.warp; j < words; j += WARPS) {
                if (!s.count[j]) continue;
                OUT* const own = s.own[j];
                int length = 0;
                for (int start = 0; start < columns; start += 32) {
                    const int i = start + m.lane;
                    const bool in = i < columns && (s.member[i] >> j) & 1;
                    const u32 all = __ballot_sync(FULL, in);
                    const int at = length + __popc(all & ((1u << m.lane) - 1));
                    if (in && at < OWN) own[at] = (OUT)s.columns[i];
                    length += __popc(all);
                }
                if (!descend(m, p, of, [&](int c) { flip(lane, s, c, j); }, j, s.gains + s.first[j],
                             s.first[j + 1] - s.first[j], own, OWN, s.count[j], length) && m.lane == 0) s.overflow = 1;
            }
    }
    __syncthreads();
#endif
    const int listed = s.num_columns;
    failed |= s.overflow != 0 || listed > UMAX;
    __syncthreads();
    if (failed) {
        clear(m, lane->member, N);
        return listed > UMAX ? kManyColumns : kManyMoves;
    }
    // the columns of all words in ascending order; a column listed twice counts once
    for (int i = m.thread; i < listed; i += NT) {
        const int c = s.columns[i];
        int rank = 0;
        for (int k = 0; k < listed; ++k) rank += s.columns[k] < c || (s.columns[k] == c && k < i);
        s.sorted[rank] = c;
    }
    __syncthreads();
    for (int i = m.thread; i < listed; i += NT) {
        const int c = s.sorted[i];
        s.member[i] = i > 0 && s.sorted[i - 1] == c ? 0 : lane->member[c];
        s.cost[i] = p.cost[c];
        s.label[i] = p.label[c];
    }
    __syncthreads();
    for (int i = m.thread; i < listed; i += NT) lane->member[s.sorted[i]] = 0;
    for (int j = m.warp; j < words; j += WARPS) {
        i64 cost = 0;
        u64 label = 0, hash = 0;
        int length = 0;
#if ON_HOST
        OUT* support = a.out_support + ((size_t)index * (KEEP + 1) + from + j) * CAP;
#else
        int size = 0;
        for (int i = m.lane; i < listed; i += 32) size += (s.member[i] >> j) & 1;
        for (int o = 16; o; o >>= 1) size += __shfl_xor_sync(FULL, size, o);
        u32 offset = m.lane == 0 ? atomicAdd(a.heap_used, (u32)size) : 0;
        offset = __shfl_sync(FULL, offset, 0);
        OUT* support = a.out_support + offset;
        if ((u64)offset + size > a.heap) {  // the lane is searched again
            if (m.lane == 0) s.overflow = 1;
            continue;
        }
        if (m.lane == 0) a.out_offset[index * (KEEP + 1) + from + j] = offset;
#endif
        for (int start = 0; start < listed; start += 32) {
            const int i = start + m.lane;
            const bool in = i < listed && (s.member[i] >> j) & 1;
            const u32 all = __ballot_sync(FULL, in);
            if (in) {
                const int at = length + __popc(all & ((1u << m.lane) - 1));
                if (at < CAP) support[at] = (OUT)s.sorted[i];
                cost += s.cost[i];
                label ^= s.label[i];
                hash ^= p.key[s.sorted[i]];
            }
            length += __popc(all);
        }
        for (int o = 16; o; o >>= 1) {
            cost += __shfl_xor_sync(FULL, cost, o);
            label ^= __shfl_xor_sync(FULL, label, o);
            hash ^= __shfl_xor_sync(FULL, hash, o);
        }
        if (m.lane == 0) {
            const int out = index * (KEEP + 1) + from + j;
            a.out_cost[out] = cost;
            a.out_label[out] = label;
            a.out_length[out] = length;
            a.out_hash[out] = hash;
            if (length > CAP) s.overflow = 1;
        }
    }
    __syncthreads();
    return s.overflow ? kLongSupport : kReady;
}

/// The words of the shortlist and the optional extra word, lowered and written out: all at once, or fewer at a time if
/// they need more room than there is.
__device__ Status finish(Me m, const Args& a, const Problem& p, const Lane& lane, const u64* sorted, int index,
                         DescentSpace& s, int kept, const u32* extra) {
    for (int from = 0, part = kept;;) {
        const int count = min(part, kept - from);
        const bool last = from + count == kept;
        const Status status = finish_some(m, a, p, lane, sorted, index, s, from, count, last ? extra : 0);
        if (status == kReady) {
            if (last) return kReady;
            from += count;
        } else if ((status == kManyColumns || status == kManyMoves) && part > 1) {
            part = (part + 1) / 2;
        } else {
            return status;
        }
    }
}

// ---- descent of a word from BP ------------------------------------------------------------------

constexpr int LOW_MOVES = 256, LOW_COLUMNS = 512;
struct LowerSpace {
    u64 gains[LOW_MOVES];
    u32 bits[WN];  // the word
    OUT own[LOW_COLUMNS];
};

/// The columns of the word in ascending order; how many there are, also if that is more than there is room for.
__device__ int list_word(int lane, LowerSpace& s) {
    int length = 0;
    for (int start = 0; start < WN; start += 32) {
        const int w = start + lane;
        u32 v = w < WN ? s.bits[w] : 0;
        if (!__any_sync(FULL, v)) continue;
        int at = __popc(v);
        for (int o = 1; o < 32; o <<= 1) {
            const int other = __shfl_up_sync(FULL, at, o);
            if (lane >= o) at += other;
        }
        const int all = __shfl_sync(FULL, at, 31);
        for (at += length - __popc(v); v; v &= v - 1, ++at)
            if (at < LOW_COLUMNS) s.own[at] = (OUT)(32 * w + __ffs(v) - 1);
        length += all;
    }
    __syncwarp();
    return length;
}

/// The word of lane `index`, lowered and written out, by a block of one warp. The same as finish() without a shortlist.
__device__ Status lower_word(Me m, const Args& a, const Problem& p, LowerSpace& s, int index) {
    const u32* const word = a.hard + (size_t)WN * a.row[index];
    for (int start = m.lane; start < WN; start += 32 * AT_ONCE) {
        u32 v[AT_ONCE];
#pragma unroll
        for (int i = 0; i < AT_ONCE; ++i) v[i] = start + 32 * i < WN ? word[start + 32 * i] : 0;
#pragma unroll
        for (int i = 0; i < AT_ONCE; ++i)
            if (start + 32 * i < WN) s.bits[start + 32 * i] = v[i];
    }
    __syncwarp();
    int length = list_word(m.lane, s);
    if (length > LOW_COLUMNS) return kManyColumns;
#if MOVES > 0
    const auto of = [&](int c) { return s.bits[c >> 5] >> (c & 31) & 1; };
    int size = 0;
    const auto add = [&](u64 entry) {
        const u32 all = __ballot_sync(FULL, entry != 0);
        const int at = size + __popc(all & ((1u << m.lane) - 1));
        if (entry && at < LOW_MOVES) s.gains[at] = entry;
        size += __popc(all);
        return size <= LOW_MOVES;
    };
    // all pairs of columns: number i and the one `apart` places further on, in a circle
    const int pairs = length * (length - 1) / 2;
    for (int e = m.lane; e - m.lane < pairs; e += 32 * AT_ONCE) {
        int c[AT_ONCE], d[AT_ONCE], begin[AT_ONCE], size_of[AT_ONCE], all = 0;
        int4 slot[AT_ONCE];
#pragma unroll
        for (int n = 0; n < AT_ONCE; ++n) {
            const int at = e + 32 * n;
            c[n] = d[n] = -1;
            if (at >= pairs) continue;
            const int i = at % length, other = i + at / length + 1;
            c[n] = s.own[i], d[n] = s.own[other < length ? other : other - length];
        }
#pragma unroll
        for (int n = 0; n < AT_ONCE; ++n)
            if (c[n] >= 0) slot[n] = p.pairs.slots[slot_of_pair(c[n], d[n])];
#pragma unroll
        for (int n = 0; n < AT_ONCE; ++n) {
            begin[n] = size_of[n] = 0;
            if (c[n] >= 0) moves_of_pair(p.pairs, c[n], d[n], begin[n], size_of[n], slot[n]);
            all += size_of[n];
        }
        if (!__any_sync(FULL, all)) continue;
        each_of_ranges(m.lane, 0, all, [&](int, int owner, int at) {
            int move = -1, one = -1, two = -1;
#pragma unroll
            for (int n = 0; n < AT_ONCE; ++n) {
                const int size = __shfl_sync(FULL, size_of[n], owner), from = __shfl_sync(FULL, begin[n], owner);
                const int x = __shfl_sync(FULL, c[n], owner), y = __shfl_sync(FULL, d[n], owner);
                if (at >= 0 && at < size) move = p.pairs.moves[from + at], one = x, two = y;
                at = at < size ? -1 : at - size;
            }
            u64 entry = 0;
            if (move >= 0) {
                const Move x(p, of, move);
                bool active = true;  // whether these are the first two of its columns in the word
                int met = 0;
#pragma unroll
                for (int k = 0; k < MW; ++k) {
                    if (x.column[k] == one || x.column[k] == two) ++met;
                    else if (met < 2) active &= !x.member[k];
                }
                const int gain = x.gain(0);
                if (active && gain > 0) entry = make_gain(gain, move);
            }
            return add(entry);
        });
    }
    if (SINGLE)
        for (int start = 0; start < length; start += 32) {
            const int c = start + m.lane < length ? s.own[start + m.lane] : -1;
            const int begin = c >= 0 ? p.lone_start(c) : 0, count = c >= 0 ? p.lone_start(c + 1) - begin : 0;
            each_of_ranges(m.lane, begin, count, [&](int at, int owner, int) {
                const int one = __shfl_sync(FULL, c, owner), move = at >= 0 ? p.lone_move(at) : -1;
                u64 entry = 0;
                if (move >= 0) {
                    const Move x(p, of, move);
                    bool active = true;
#pragma unroll
                    for (int k = 0; k < MW; ++k) active &= x.column[k] == one || !x.member[k];
                    const int gain = x.gain(0);
                    if (active && gain > 0) entry = make_gain(gain, move);
                }
                return add(entry);
            });
        }
    __syncwarp();
    if (size > LOW_MOVES) return kManyMoves;
    if (size) {
        const auto flip = [&](int c) { atomicXor(&s.bits[c >> 5], 1u << (c & 31)); };
        if (!descend(m, p, of, flip, 0, s.gains, LOW_MOVES, s.own, LOW_COLUMNS, size, length)) return kManyMoves;
        __syncwarp();
        length = list_word(m.lane, s);
        if (length > LOW_COLUMNS) return kManyColumns;
    }
#endif
    u32 offset = m.lane == 0 ? atomicAdd(a.heap_used, (u32)length) : 0;
    offset = __shfl_sync(FULL, offset, 0);
    if (length > CAP || (u64)offset + length > a.heap) return kLongSupport;  // the lane is searched again
    i64 cost = 0;
    u64 label = 0, hash = 0;
    for (int i = m.lane; i < length; i += 32) {
        const int c = s.own[i];
        a.out_support[offset + i] = (OUT)c;
        cost += p.cost[c], label ^= p.label[c], hash ^= p.key[c];
    }
    for (int o = 16; o; o >>= 1) {
        cost += __shfl_xor_sync(FULL, cost, o);
        label ^= __shfl_xor_sync(FULL, label, o);
        hash ^= __shfl_xor_sync(FULL, hash, o);
    }
    if (m.lane == 0) {
        const int out = a.searches * KEEP + index;
        a.out_offset[out] = offset, a.out_cost[out] = cost, a.out_label[out] = label, a.out_hash[out] = hash;
        a.out_length[out] = length;
    }
    return kReady;
}

#if !ON_HOST
/// Block b lowers the word of lane a.searches + b.
extern "C" __global__ void __launch_bounds__(32) osd_lower(const Args a) {
    __shared__ LowerSpace shared;
    Me m;
    m.thread = m.lane = threadIdx.x, m.warp = 0;
    const int index = a.searches + blockIdx.x;
    PROBLEM_OF(index)
    const Status status = lower_word(m, a, p, shared, index);
    if (m.thread == 0) {
        a.count[index] = status == kReady, a.status[index] = status;
        if (status != kReady) a.out_length[a.searches * KEEP + index] = 0;
    }
}
#endif

// ---- kernel -------------------------------------------------------------------------------------

__device__ void report(Me m, const Args& a, int index, Status status, int kept, bool extra) {
    if (m.thread == 0) a.count[index] = status == kReady ? kept + extra : 0;
    __threadfence_system();
    __syncthreads();
    if (m.thread == 0) a.status[index] = status;  // last, for a host that polls
}

/// Lane `index`, in the arrays of number `seat`.
__device__ __forceinline__ void decode(const Args& a, Shared& shared, int index, int seat) {
#if ROOMY
    DescentSpace& descent = *(DescentSpace*)(a.descent + (size_t)seat * DESCENT);
#else
    DescentSpace& descent = shared.descent;
#endif
    Me m;
    m.thread = threadIdx.x;
    m.warp = m.thread >> 5;
    m.lane = m.thread & 31;
    Lane lane;
    lane.arrays = (Arrays*)(a.arrays + (size_t)seat * LANE_BYTES);
    if (m.thread <= KEEP) a.out_length[index * (KEEP + 1) + m.thread] = 0;
    const int row = a.row[index];
    const float* reliability = a.reliability + (size_t)row * N;
    const u8* syndrome = a.syndromes + (size_t)a.shot[index] * M;
    PROBLEM_OF(index)

    if (a.extra[index]) {  // a word to be lowered, in place of a search
        const u32* const word = a.hard + (size_t)WN * row;
        report(m, a, index, finish(m, a, p, lane, 0, index, descent, 0, word), 0, true);
        return;
    }
    // the first free columns and all pivots that are not after them
    lane.side = sort_columns(m, reliability, lane, RANK + max(SINGLES, PAIRS), shared);
    const u64* sorted = lane->items + N * lane.side;
    Status status = find_pivots(m, p, lane, sorted, syndrome, shared.elimination);
    if (status == kFewColumns) {
        __syncthreads();
        sorted = lane->items + N * sort_columns(m, reliability, lane, N, shared);
        status = find_pivots(m, p, lane, sorted, syndrome, shared.elimination);
    }
    __syncthreads();
    if (status == kReady) status = close_set(m, lane, sorted, syndrome, shared);
    Shortlist best = {0, NONE};
    if (status == kReady) status = search(m, p, lane, syndrome, sorted, shared, best);
    if (status != kReady) {
        report(m, a, index, status, 0, false);
        return;
    }
    const u64 key = m.thread < best.size ? shared.solve.search.list[m.thread] : 0;
    __syncthreads();
    solve_words(m, p, lane, syndrome, sorted, shared.solve, best.size, key);
    if (m.thread < best.size) descent.key[m.thread] = key;
    __syncthreads();
    report(m, a, index, finish(m, a, p, lane, sorted, index, descent, best.size, 0), best.size, false);
}

extern "C" __global__ void __launch_bounds__(NT, TOGETHER) osd(const Args a) {
    __shared__ Shared shared;
    const int seat = blockIdx.x;
    for (int index = seat;;) {
        decode(a, shared, index, seat);
        if (!a.lanes) return;
        __syncthreads();
        if (threadIdx.x == 0) shared.task = gridDim.x + (atomicAdd(a.ticket, 1u) - a.first_ticket);
        __syncthreads();
        index = shared.task;
        __syncthreads();
        if (index >= a.lanes) return;
    }
}
