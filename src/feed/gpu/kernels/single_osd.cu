// The searches of single shots of the ensemble: one block for each run, which is on the GPU while the run is still
// in BP and starts as soon as the run ends. Compiled after bell.cu, pairs.cu, osd.cu,
// single_pivots.cu, single_word.cu and rounds.cu, see ../single_ensemble.py.
//
// One block sorts and eliminates. All the rest is shared: the block of a run puts the parts on a board, and it, the
// blocks without a run and those whose run is done take them from there, one after the other:
// - The matrix T: the pivots in the image of each check. Blocks make it slice by slice from the log of the elimination
//   while that still goes on, a few rounds at a time, so little is left at its end.
// - The pairs of paired columns, in groups of 64 columns (see "many paired columns" in osd.cu).
// - Order 1 of the other free columns, some at a time.
// - The words of the shortlist, see single_word.cu.
// The shortlist has the smallest keys, whoever finds them, so it does not depend on this.
//
// A group of runs is a round (rounds.cu). If it has more runs than there are blocks that wait for one each, any block
// takes the next run that is out of BP. Blocks that find nothing to do help the rounds of other groups. A part is taken
// by a change of a word that has the number of the round, and the block of a run waits for all parts that others have
// taken before it reports: so a block that comes late finds another number, or nothing left, and touches nothing.

constexpr int WIDE = 32 * BW;  // pivots of a slice
constexpr int SLICES_OF_T = (RANK + WIDE - 1) / WIDE;
constexpr int RANGE_OF_FREE = 2 * NT;  // free columns of a task for order 1
constexpr int SINGLE_TASKS = SINGLES > PAIRS ? (SINGLES - PAIRS + RANGE_OF_FREE - 1) / RANGE_OF_FREE : 0;
constexpr int LISTS = 1 + GROUPS + SINGLE_TASKS;  // one of what was there before the search, and one of each task
static_assert(LISTS <= MOST_LISTS, "single_ensemble.py keeps less room for the lists");
enum : u32 { BUSY = 1, WHOLE = 0xfffffffe };  // of the state of a slice, else it is twice the rounds that are in it
constexpr u32 NONE_LEFT = FULL;

struct Board {      // of a lane, on the GPU
    u64 ticket;     // number of the round << 32 | the next task that nobody has taken: groups, then ranges
    u64 listed;     // bit g: `holders` and the costs of group g are there
    u64 limit;      // keys at or above it do not enter the shortlist
    u64 word;       // number of the round << 32 | the next word of the shortlist that nobody has taken
    i64 base;       // cost of the center
    u32 tasks, over, problem;  // over: the tasks that are done
    u32 words, written, failed;
    u32 finished;   // the number of the round, once its lane is done
    u32 eliminated;  // the number of the round, once the elimination is over and `pivots` is there
    u32 closed;     // the same for the list of free columns and the numbers here
    int pivots, sorted, side, free, all_paired;  // free: for order 1
    u32 dense;      // whether matrices were faster for the last group. Only a guess, kept from shot to shot
    u32 center[SLICES_OF_T * BW];  // a bit for each pivot
    u64 slice[SLICES_OF_T];  // number of the round << 32 | its state
};
static_assert(sizeof(Board) <= BOARD_BYTES, "single_ensemble.py keeps less room for a board");
struct Follow {  // the layout is repeated in single_ensemble.py
    const u32* done;    // [lanes] of BP, see single_bp.cu
    const int* order;   // [most + 1] on the host, negative: cancelled; the last one: whether no failed run is searched
    u64* order_here;    // [most + 1] the same after the number of the round, see carry_orders()
    char* board;        // [lanes] of BOARD_BYTES
    u64* lists;         // [lanes][LISTS][KEEP]
    u32* T;             // [lanes][SLICES_OF_T][M][BW]
    char* spare;        // [blocks] of OWN_BYTES
    long long serial;   // of a round before the first one, see rounds.cu
    u32 number;         // of the round, set by the kernel
    int lanes;          // that have a run. Set by the kernel, as `number` is
    int most;           // lanes, at most 32
    int owners;         // blocks that each wait for the run of their own lane, if there are no more runs than that
    int group, groups;  // this one, and how many there are
    const u64* sizes;   // [groups] number of the round << 32 | runs, from BP
    u32* open;          // [groups] searches at work
    const Args* all_args; const Follow* all;  // [groups] the arguments of all, which help each other
    u32* taken;         // [lanes] else: the last round in which a block has taken the lane
    const u32* teams;   // see hold_back()
    __device__ __forceinline__ Board& at(int index) const { return *(Board*)(board + (size_t)index * BOARD_BYTES); }
    __device__ __forceinline__ u32* slice(int index, int k) const {
        return T + ((size_t)index * SLICES_OF_T + k) * (M * BW);
    }
};
static_assert(SLICES_OF_T * BW <= T_WORDS, "single_ensemble.py keeps less room for T");
static_assert(SLICES_OF_T <= NT && GROUPS <= 64 && NT >= 32 && NT % 64 == 0, "for the bits of a board");

// What a function that is a call of its own gets by reference is in slower memory for it, and what it gets a pointer to
// may be in any memory. So those here have the shared memory by its name, and the structs with pointers by value.
#define NEAR(Space, name) \
    extern __shared__ __align__(16) u64 near[]; \
    Space& name = *(Space*)near

template <typename T>
__device__ __forceinline__ T look(const T& x) { return *(const volatile T*)&x; }

__device__ __forceinline__ Wanted wanted_of(const Follow& f, int index) {
    return {f.order_here + index, f.order_here + f.most, f.number};
}
/// Takes the parts of a lane that are left, by one thread, as nobody needs them. Returns a number after the last one.
template <typename Skip>
__device__ u32 give_up(u64& ticket, u32 count, u32& over, u32& problem, Skip skip) {
    atomicMax(&problem, (u32)kCancelled);
    u32 next;
    while ((next = (u32)atomicAdd(&ticket, 1ull)) < count) skip(next), atomicAdd(&over, 1u);
    return next;
}

/// The arrays of a lane, as in decode(), and those of this block.
__device__ Lane arrays_of(const Args& a, const Follow& f, int seat) {
    Lane lane;
    lane.arrays = (Arrays*)(a.arrays + (size_t)seat * LANE_BYTES);
    lane.own = (Own*)(f.spare + (size_t)blockIdx.x * OWN_BYTES);
    lane.num_paired = min(PAIRS, N - RANK);
    lane.pivots = RANK;
    lane.side = 0;
    return lane;
}

/// What the board of a lane says once it is closed.
__device__ void read_board(Lane& lane, const Board& board) {
    lane.pivots = board.pivots, lane.sorted = board.sorted, lane.all_paired = board.all_paired, lane.side = board.side;
}
/// The free columns in sorted order, as many as are wanted: place << 32 | column. In the place that the sort has left.
__device__ __forceinline__ u64* free_columns(const Lane& lane) { return lane->items + N * (lane.side ^ 1); }

// ---- slices of T --------------------------------------------------------------------------------

struct PartSpace {  // in the place of Shared
    u32 T[M + 1][BW];  // the last row stays zero, for the checks that a column does not have
    u32 V[PW][BW];
    u32 center[BW];
    u32 first, rounds, over;
    i64 cost;
    u16 log[2 * ROUNDS];
};
static_assert(sizeof(PartSpace) <= SHARED_ROOM, "more shared memory than a block can have");

/// copy(k, i): number i of `count`, some at once so that they do not wait for each other.
template <typename Load, typename Store>
__device__ __forceinline__ void copy_all(Me m, int count, Load load, Store store) {
    for (int start = m.thread; start < count; start += 8 * NT) {
        u32 x[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = start + k * NT < count ? load(start + k * NT) : 0;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            if (start + k * NT < count) store(start + k * NT, x[k]);
    }
}

/// Rounds of the elimination so far, and whether there will be no more. By one thread.
__device__ __forceinline__ void look_at_log(const Lane& lane, const Board& board, u32 number, PartSpace& s) {
    s.over = look(board.eliminated) == number;  // before the rounds
    __threadfence();
    s.rounds = look(lane->rounds);
    __threadfence();
}

/// Which pivots of a slice of T that is whole are in the center, and their costs with a sign.
__device__ void find_center(Me m, const Problem& p, const Lane& lane, const u8* syndrome, PartSpace& s, Board& board,
                            int slice) {
    const int begin = WIDE * slice, pivots = board.pivots;
    for (int w = m.thread; w < BW; w += NT) s.center[w] = 0;
    if (m.thread == 0) s.cost = 0;
    __syncthreads();
    u32 v[BW];
#pragma unroll
    for (int w = 0; w < BW; ++w) v[w] = 0;
    for (int start = m.thread; start < M; start += AT_ONCE * NT) {
        bool in[AT_ONCE];
#pragma unroll
        for (int k = 0; k < AT_ONCE; ++k) in[k] = start + k * NT < M && syndrome[start + k * NT];
#pragma unroll
        for (int k = 0; k < AT_ONCE; ++k)
            if (in[k])
#pragma unroll
                for (int w = 0; w < BW; ++w) v[w] ^= s.T[start + k * NT][w];
    }
#pragma unroll
    for (int w = 0; w < BW; ++w)
        if (v[w]) atomicXor(&s.center[w], v[w]);
    __syncthreads();
    for (int bit = m.thread; bit < WIDE && begin + bit < pivots; bit += NT) {
        const int column = lane->basis[begin + bit], cost = p.cost[column];
        const bool flipped = has(s.center, bit);
        lane->signed_cost[begin + bit] = flipped ? -cost : cost;
#if COSTS > 0
        lane->kind[begin + bit] = p.cost_kind[column];
#endif
        if (flipped) atomicAdd((u64*)&s.cost, (u64)cost);
    }
    for (int w = m.thread; w < BW; w += NT) board.center[BW * slice + w] = s.center[w];
    __syncthreads();
    if (m.thread == 0) atomicAdd((u64*)&board.base, (u64)s.cost);
}

/// Brings slice `slice` of T, which has the first `from` rounds, as far as the elimination has got: the changes of the
/// log are repeated in shared memory. The block has taken it. A call of its own, as work() is.
__device__ __noinline__ void extend(Me m, const Problem p, const Lane lane, const u8* syndrome, Board& board, u32* T,
                                    int slice, int from, u32 number) {
    NEAR(PartSpace, s);
    const int begin = WIDE * slice;
    if (m.thread == 0) look_at_log(lane, board, number, s), s.first = ROUNDS;
    for (int w = m.thread; w < BW; w += NT) s.T[M][w] = 0;
    __syncthreads();
    if (from == 0) {
        for (int i = m.thread; i < M * BW; i += NT) s.T[i / BW][i % BW] = 0;
        for (int r = m.thread; r < (int)s.rounds; r += NT)  // it starts with the round of its first pivot
            if (lane->reach[2 * r + 1] > begin) atomicMin(&s.first, (u32)r);
        __syncthreads();
        from = min(s.first, s.rounds);
    } else {
        copy_all(m, M * BW, [&](int i) { return T[i]; }, [&](int i, u32 x) { s.T[i / BW][i % BW] = x; });
    }
    __syncthreads();
    bool over;
    while (true) {
        const int rounds = s.rounds;
        over = s.over;
        for (int i = 2 * from + m.thread; i < 2 * rounds; i += NT) s.log[i] = lane->log_size[i];
        __syncthreads();
        int start = 0, changes = 0, target = 0, pivot = -1, check[DC];
        u64 add = 0;
        const auto read_round = [&](int round) {
            start = s.log[2 * round], changes = s.log[2 * round + 1];
            target = m.thread < changes ? lane->log_row[start + m.thread] : 0;
            add = m.thread < changes ? lane->log_add[start + m.thread] : 0;
            if (m.thread >= PW) return;
            const short* entry = lane->log_panel + (DC + 2) * (PW * round + m.thread);
            pivot = entry[0];
#pragma unroll
            for (int d = 0; d < DC; ++d) check[d] = pivot >= 0 && entry[1 + d] >= 0 ? entry[1 + d] : M;
        };
        if (from < rounds) read_round(from);
        for (int round = from; round < rounds; ++round) {
            if (m.thread < PW) {
                const int bit = pivot < begin ? -1 : pivot - begin;
                u32 v[BW];
#pragma unroll
                for (int w = 0; w < BW; ++w) v[w] = bit >= 0 && bit >> 5 == w ? 1u << (bit & 31) : 0;
#pragma unroll
                for (int d = 0; d < DC; ++d)
#pragma unroll
                    for (int w = 0; w < BW; ++w) v[w] ^= s.T[check[d]][w];
#pragma unroll
                for (int w = 0; w < BW; ++w) s.V[m.thread][w] = v[w];
            }
            const int first = start, count = changes;
            int row = target;
            u64 rest = add;
            if (round + 1 < rounds) read_round(round + 1);  // these loads take place during the changes of this one
            __syncthreads();
            for (int e = m.thread;;) {
                if (rest) {
                    u32 v[BW];
#pragma unroll
                    for (int w = 0; w < BW; ++w) v[w] = s.T[row][w];
                    for (; rest; rest &= rest - 1) {
                        const u32* column = s.V[__ffsll(rest) - 1];
#pragma unroll
                        for (int w = 0; w < BW; ++w) v[w] ^= column[w];
                    }
#pragma unroll
                    for (int w = 0; w < BW; ++w) s.T[row][w] = v[w];
                }
                e += NT;
                if (e >= count) break;
                row = lane->log_row[first + e];
                rest = lane->log_add[first + e];
            }
            __syncthreads();
        }
        from = rounds;
        if (over) break;
        if (m.thread == 0) look_at_log(lane, board, number, s);
        __syncthreads();
        if ((int)s.rounds == from && !s.over) break;
    }
    copy_all(m, M * BW, [&](int i) { return s.T[i / BW][i % BW]; }, [&](int i, u32 x) { T[i] = x; });
    if (over) find_center(m, p, lane, syndrome, s, board, slice);
    __syncthreads();
    if (m.thread == 0) {
        __threadfence();
        atomicExch(&board.slice[slice], (u64)number << 32 | (over ? (u32)WHOLE : 2 * from));
    }
    __syncthreads();
}

constexpr int FEW_ROUNDS = 4;  // that a slice waits for, since it takes as long as one or two to bring it here

/// Whether slice `slice` of a lane that has the first `from` rounds is worth some work: 2 if the elimination is over, 1
/// if it lags behind.
__device__ __forceinline__ int is_behind(const Lane& lane, const Board& board, int slice, int from, u32 number) {
    if (look(board.eliminated) == number) {
        __threadfence();
        return WIDE * slice < look(board.pivots) ? 2 : 0;
    }
    const int rounds = (int)look(lane->rounds) - FEW_ROUNDS;
    if (rounds < from || rounds <= 0) return 0;
    __threadfence();
    return look(lane->reach[2 * rounds - 1]) > WIDE * slice;
}

/// By one thread: takes a slice, if it still is as it was.
__device__ __forceinline__ bool take_slice(Board& board, int slice, u64 state) {
    return atomicCAS(&board.slice[slice], state, state | BUSY) == state;
}
__device__ __forceinline__ bool is_free(u64 state, u32 number) {
    return (u32)(state >> 32) == number && !(state & BUSY) && (u32)state != WHOLE;
}

/// All slices of T, with the help of others.
__device__ void finish_slices(Me m, const Args& a, const Lane& lane, Shared& shared, const Follow& f, int index) {
    Board& board = f.at(index);
    const int slices = (lane.pivots + WIDE - 1) / WIDE;
    while (true) {
        __syncthreads();
        if (m.thread == 0) {
            u32 task = NONE_LEFT;
            for (int k = 0; k < slices && task == NONE_LEFT; ++k) {
                const u64 state = look(board.slice[k]);
                if (is_free(state, f.number) && take_slice(board, k, state)) task = k << 16 | (u32)state >> 1;
            }
            __threadfence();
            shared.task = task;
        }
        __syncthreads();
        const u32 task = shared.task;
        __syncthreads();
        if (task != NONE_LEFT) {
            extend(m, a.problem, lane, a.syndromes, board, f.slice(index, task >> 16), task >> 16,
                   task & 0xffff, f.number);
            continue;
        }
        // those that others have taken: whole at the end, or put back if the block had seen too little of the log
        bool whole = true;
        if (m.thread < slices) {
            u64 state;
            while ((u32)(state = look(board.slice[m.thread])) != WHOLE && !is_free(state, f.number)) {}
            whole = (u32)state == WHOLE;
        }
        if (__syncthreads_and(whole)) break;
    }
    __threadfence();
    __syncthreads();
}

/// Nobody works on the slices of a lane any more, whose elimination has failed.
__device__ void close_slices(Me m, Board& board) {
    __syncthreads();
    for (int k = m.thread; k < SLICES_OF_T; k += NT)
        for (u64 state = look(board.slice[k]); state & BUSY || atomicCAS(&board.slice[k], state, 0ull) != state;)
            state = look(board.slice[k]);
    __syncthreads();
}

/// The elimination begins, and others may follow it.
__device__ void open_slices(Me m, const Lane& lane, Board& board, u32 number) {
    if (m.thread == 0) lane->rounds = 0;
    if (m.thread == 0) board.base = 0, board.limit = NONE;
    __syncthreads();
    if (m.thread == 0) __threadfence();
    __syncthreads();
    for (int k = m.thread; k < SLICES_OF_T; k += NT) atomicExch(&board.slice[k], (u64)number << 32);
}

// ---- order 1 ------------------------------------------------------------------------------------

struct FlipSpace {  // in the place of Shared
    SearchSpace search;  // the shortlist stays
    i64 cost[RANGE_OF_FREE];
    u64 column[RANGE_OF_FREE];  // place << 32 | column, as in free_columns()
    int signed_cost[RANK];
    int sign[SIGNS * BW][1 << SIGN_BITS];
    i64 center;  // cost of the pivots of a slice that are in the center
    u32 sums[WARPS];
};
static_assert(sizeof(FlipSpace) <= SHARED_ROOM, "more shared memory than a block can have");
static_assert(RANGE_OF_FREE >= 64, "for the first group");

/// The keys of `count` free columns from number `first` on. A cost is the sum over the slices of T, and columns are
/// dropped as soon as the pivots of the center that are still to come cannot bring them below the limit any more.
__device__ __noinline__ void work_on_flips(Me m, const Problem p, const Lane lane, const Board& board, const u32* T,
                                           Shortlist& shortlist, int first, int count) {
    NEAR(FlipSpace, s);
    Shortlist best = shortlist;
    const i64 base = board.base;
    const u64* const columns = free_columns(lane);
    copy_all(m, lane.pivots, [&](int k) { return (u32)lane->signed_cost[k]; },
             [&](int k, u32 x) { s.signed_cost[k] = (int)x; });
    for (int i = m.thread; i < count; i += NT) {
        const u64 column = columns[first + i];
        s.column[i] = column, s.cost[i] = base + p.cost[(u32)column];
    }
    __syncthreads();
    i64 center = base;
    int slice = 0;
    // all columns, slice by slice
    for (; count > 64 && WIDE * slice < lane.pivots; ++slice) {
        if (m.thread == 0) s.center = 0;
        __syncthreads();
        for (int bit = m.thread; bit < WIDE; bit += NT) {
            const int k = WIDE * slice + bit, cost = k < lane.pivots ? s.signed_cost[k] : 0;
            s.sign[bit / SIGN_BITS][1 << (bit % SIGN_BITS)] = cost;
            if (bit % SIGN_BITS == 0) s.sign[bit / SIGN_BITS][0] = 0;
            if (cost < 0) atomicAdd((u64*)&s.center, (u64)(i64)-cost);
        }
        __syncthreads();
        fill_signs(m, s);
        center -= s.center;
        if (m.thread == 0) s.search.next[0] = look(board.limit);
        __syncthreads();
        const i64 limit = cost_limit({KEEP, min(best.limit, s.search.next[0])});
        const u32* const part = T + (size_t)slice * (M * BW);
        int kept = 0;
        for (int start = 0; start < count; start += NT) {
            const int i = start + m.thread;
            const u64 column = i < count ? s.column[i] : 0;
            i64 cost = i < count ? s.cost[i] : 0;
            int check[DC];
            load_checks(p, (int)(u32)column, check);
            u32 v[BW];
#pragma unroll
            for (int w = 0; w < BW; ++w) v[w] = 0;
#pragma unroll
            for (int d = 0; d < DC; ++d)
                if (check[d] >= 0)
#pragma unroll
                    for (int w = 0; w < BW; ++w) v[w] ^= part[BW * check[d] + w];
#pragma unroll
            for (int w = 0; w < BW; ++w) cost += signed_cost(s, w, v[w]);
            const bool stays = i < count && cost - center <= limit;
            u32 found;
            const int at = kept + prefix_sum(m, (u32)stays, found, s.sums);
            if (stays) s.column[at] = column, s.cost[at] = cost;
            kept += found;
        }
        __syncthreads();
        count = kept;
    }
    // the few that are left, all other slices at once
    if (WIDE * slice < lane.pivots && count) {
        const int i = m.thread % 64;
        int check[DC];
        load_checks(p, i < count ? (int)(u32)s.column[i] : 0, check);
        i64 sum = 0;
        for (int start = BW * slice + m.thread / 64; i < count && 32 * start < lane.pivots;
             start += AT_ONCE * (NT / 64)) {
            u32 v[AT_ONCE];
#pragma unroll
            for (int k = 0; k < AT_ONCE; ++k) {
                const int w = start + k * (NT / 64);
                const u32* const part = T + (size_t)(w / BW) * (M * BW) + w % BW;
                v[k] = 0;
#pragma unroll
                for (int d = 0; d < DC; ++d)
                    if (check[d] >= 0 && 32 * w < lane.pivots) v[k] ^= part[BW * check[d]];
            }
#pragma unroll
            for (int k = 0; k < AT_ONCE; ++k)
                for (; v[k]; v[k] &= v[k] - 1) sum += s.signed_cost[32 * (start + k * (NT / 64)) + __ffs(v[k]) - 1];
        }
        __syncthreads();
        if (sum) atomicAdd((u64*)&s.cost[i], (u64)sum);
        __syncthreads();
    }
    for (int start = 0; start < count; start += NT) {
        const int i = start + m.thread;
        offer(m, s.search, best, i < count ? make_key(s.cost[i], (int)(s.column[i] >> 32), -1) : NONE);
    }
    shortlist = best;
}

// ---- pairs --------------------------------------------------------------------------------------

/// image[pivot] of up to 64 paired columns from number `first` on: which of them depend on it.
__device__ void read_images(Me m, const Problem& p, const Lane& lane, const u32* T, int first, int count, int pivots) {
    int check[2][DC];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int number = first + 32 * h + m.lane;
        const bool valid = 32 * h + m.lane < count && number > 0;  // column 0 is none
        load_checks(p, valid ? lane->paired[number - 1] : 0, check[h]);
#pragma unroll
        for (int d = 0; d < DC; ++d)
            if (!valid) check[h][d] = -1;
    }
    for (int start = m.warp; 32 * start < pivots; start += 2 * WARPS) {
        u32 v[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int word = start + i * WARPS;
            const u32* const slice = T + (size_t)(word / BW) * (M * BW) + word % BW;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                v[i][h] = 0;
#pragma unroll
                for (int d = 0; d < DC; ++d)
                    if (check[h][d] >= 0 && 32 * word < pivots) v[i][h] ^= slice[BW * check[h][d]];
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int number = 32 * (start + i * WARPS) + m.lane;
            const u32 low = transpose(m.lane, v[i][0]), high = transpose(m.lane, v[i][1]);
            if (number < pivots) lane.own->image[number] = (u64)high << 32 | low;
        }
    }
    __syncthreads();
}

/// Order 1 of the paired columns of group `group`, but for the first group, and all their pairs with the columns
/// before, as in search_groups().
__device__ void work_on_group(Me m, const Problem& p, const Lane& lane, Shared& shared, Board& board,
                              const u32* T, Shortlist& best, int group) {
    const i64 base = board.base;
    const int first = 64 * group, count = min(64, lane.all_paired + 1 - first);
    const int number = first + m.thread;  // of this thread's column
    const int column = m.thread < count && number > 0 ? lane->paired[number - 1] : -1;
    // the pivots that these columns can depend on: those up to the round that has read the last column
    const int last = first + count > 1 ? lane->place[lane->paired[first + count - 2]] : 0;
    int rounds = 1;
    while (rounds < (int)lane->rounds && lane->reach[2 * rounds - 2] <= last) ++rounds;
    const int pivots = lane->reach[2 * rounds - 1];
    read_images(m, p, lane, T, first, count, pivots);
    PairSpace& t = shared.pairs.pairs;
    int words = 0, active = 0;
#if COSTS > 0
    if (m.thread == 0) t.task = look(board.dense);
    __syncthreads();
    const bool dense = t.task;
    __syncthreads();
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
    const bool heavy = __syncthreads_or((u64)t.length[m.thread % 64] * WEIGHTIEST >= 1ull << 31);
    if (heavy && m.thread == 0) atomicMax(&board.problem, (u32)kHeavySum);
    if (m.thread < 64) t.cost[m.thread] = mine, t.cost_low[m.thread] = least;
    atomicMin(&t.low, (long long)least);
    if (group) offer(m, t.search, best, column >= 0 ? make_key(base + mine, lane->place[column], -1) : NONE);
    __syncthreads();
    if (m.thread == 0) lane->pair_low[group] = t.low, t.task = 0;
#if COSTS > 0
    __syncthreads();
    // instructions of a warp for the pairs of a column: 100 for 32 of its pivots, or 10 for each word
    const int length = m.thread < count ? t.length[m.thread] : 0;
    if (length) atomicAdd(&t.task, (u32)(length / 32 * 100 + min(length % 32 * 12, 100)));
    __syncthreads();
    if (m.thread == 0) board.dense = t.task > (u32)(10 * count * (words ? words : active / 32 + 2 * COSTS));
#endif
    __syncthreads();
    if (m.thread == 0) {
        __threadfence();
        atomicOr(&board.listed, 1ull << group);
        const u64 before = (1ull << group) - 1;  // taken before this one, so they will be there
        while ((look(board.listed) & before) != before) {}
        __threadfence();
    }
    __syncthreads();
    if (!heavy) search_before(m, lane, shared.pairs, best, base, first, count, active, words);
}

/// Takes tasks of a search until there are none. best: the shortlist so far, which stays in shared memory.
/// own: whether this is the block of the lane, which keeps what it finds; else the new keys go to the lists.
/// A call of its own, as work() is.
__device__ __noinline__ void take_tasks(Me m, const Problem p, const Lane lane, Board& board, const u32* T, u64* lists,
                                        const Wanted still, Shortlist& shortlist, int task, bool own) {
    NEAR(Shared, shared);
    Shortlist best = shortlist;
    SearchSpace& s = shared.solve.search;
    const int tasks = board.tasks, groups = lane.all_paired / 64 + 1;
    if (task < 0) {
        __syncthreads();
        if (m.thread == 0) s.task = (u32)atomicAdd(&board.ticket, 1ull);
        __syncthreads();
        task = s.task;
        __syncthreads();
    }
    while (task < tasks) {
        const bool over = m.thread == 0 && still.is_over();
        if (!own) {  // what the block of the lane had when it asked for help
            best.size = 0;
            const u64 key = m.thread < KEEP ? lists[m.thread] : NONE;
            best.limit = NONE;
            offer(m, s, best, key);
            if (m.thread == 0) s.next[0] = look(board.limit);
            __syncthreads();
            best.limit = min(best.limit, s.next[0]);
            __syncthreads();
        }
        if (task < groups) {
            work_on_group(m, p, lane, shared, board, T, best, task);
        } else {
            const int first = lane.all_paired + RANGE_OF_FREE * (task - groups);
            work_on_flips(m, p, lane, board, T, best, first, min(RANGE_OF_FREE, board.free - first));
        }
        if (m.thread < KEEP) {  // the first row has the keys from the start
            u64 key = own || m.thread >= best.size ? NONE : s.list[m.thread];
            for (int k = 0; k < KEEP; ++k)
                if (lists[k] == key) key = NONE;
            lists[KEEP * (task + 1) + m.thread] = key;
        }
        __syncthreads();
        if (m.thread == 0) {
            if (best.size == KEEP) atomicMin(&board.limit, best.limit);
            // First the ticket: once all tasks are over, the board can be used for another round.
            s.task = over ? give_up(board.ticket, tasks, board.over, board.problem,
                                    [&](u32 k) { if (k < (u32)groups) atomicOr(&board.listed, 1ull << k); })
                          : (u32)atomicAdd(&board.ticket, 1ull);
            __threadfence();
            atomicAdd(&board.over, 1u);
        }
        __syncthreads();
        task = s.task;
        __syncthreads();
    }
    shortlist = best;
}

/// The shortlist, with the help of other blocks.
__device__ Status search_together(Me m, const Args& a, const Lane& lane, Shared& shared, const Follow& f, int index,
                                  Shortlist& best) {
    Board& board = f.at(index);
    u64* const lists = f.lists + (size_t)index * LISTS * KEEP;
    SearchSpace& s = shared.solve.search;
    finish_slices(m, a, lane, shared, f, index);
    // the center, and order 1 of the first group, for a limit
    best = {0, NONE};
    offer(m, s, best, m.thread == 0 ? make_key(board.base, -1, -1) : NONE);
    work_on_flips(m, a.problem, lane, board, f.slice(index, 0), best, 0, min(63, lane.all_paired));
    const int rest = max(0, board.free - lane.all_paired);
    const int tasks = lane.all_paired / 64 + 1 + (rest + RANGE_OF_FREE - 1) / RANGE_OF_FREE;
    if (m.thread < KEEP) lists[m.thread] = m.thread < best.size ? s.list[m.thread] : NONE;
    if (m.thread == 0) {
        board.listed = 0, board.over = board.problem = 0, board.limit = best.limit;
        board.tasks = tasks;
    }
    __syncthreads();
    if (m.thread == 0) {
        __threadfence();
        atomicExch(&board.ticket, (u64)f.number << 32);
    }
    take_tasks(m, a.problem, lane, board, f.slice(index, 0), lists, wanted_of(f, index), best, -1, true);
    if (m.thread == 0) {
        while (look(board.over) < (u32)tasks) {}
        __threadfence();
        s.task = board.problem;
    }
    __syncthreads();
    const Status status = (Status)s.task;
    __syncthreads();
    if (status != kReady) return status;
    for (int k = KEEP + m.thread; k - m.thread < KEEP * (tasks + 1); k += NT)
        offer(m, s, best, k < KEEP * (tasks + 1) ? lists[k] : NONE);
    return kReady;
}

// ---- words --------------------------------------------------------------------------------------

/// Takes words of a lane until there are none. word: the first one, or negative.
__device__ __noinline__ void take_words(Me m, const Args& a, const Lane lane, const Follow& f, int index, int word) {
    NEAR(Shared, shared);
    Board& board = f.at(index);
    const u64* const lists = f.lists + (size_t)index * LISTS * KEEP;
    const int words = board.words;
    if (word < 0) {
        __syncthreads();
        if (m.thread == 0) shared.task = (u32)atomicAdd(&board.word, 1ull);
        __syncthreads();
        word = shared.task;
        __syncthreads();
    }
    while (word < words) {
        const bool over = m.thread == 0 && wanted_of(f, index).is_over();
        const Status status = write_word(m, a, lane, board.center, f.slice(index, 0), index, word, lists[word],
                                         (OneSpace&)shared);
        __threadfence_system();
        __syncthreads();
        if (m.thread == 0) {
            if (status != kReady) atomicMax(&board.failed, (u32)status);
            shared.task = over ? give_up(board.word, words, board.written, board.failed, [](u32) {})
                               : (u32)atomicAdd(&board.word, 1ull);
            __threadfence();
            atomicAdd(&board.written, 1u);
        }
        __syncthreads();
        word = shared.task;
        __syncthreads();
    }
}

/// The words of the shortlist, lowered and written to the host, with the help of others.
__device__ Status finish_words(Me m, const Args& a, const Lane& lane, Shared& shared, const Follow& f, int index,
                               int count) {
    Board& board = f.at(index);
    u64* const lists = f.lists + (size_t)index * LISTS * KEEP;
    if (m.thread < count) lists[m.thread] = shared.solve.search.list[m.thread];
    if (m.thread == 0) board.words = count, board.written = board.failed = 0;
    __syncthreads();
    if (m.thread == 0) {
        __threadfence();
        atomicExch(&board.word, (u64)f.number << 32);
    }
    take_words(m, a, lane, f, index, -1);
    if (m.thread == 0) {
        while (look(board.written) < (u32)count) {}
        __threadfence();
        shared.task = board.failed;
    }
    __syncthreads();
    const Status status = (Status)shared.task;
    __syncthreads();
    if (status == kReady || status == kCancelled) return status;
    // one of them has too many columns or moves: fewer words at a time, with all the room that one word leaves here
    DescentSpace& descent = shared.descent;
    const u64 key = m.thread < count ? lists[m.thread] : 0;
    solve_words(m, a.problem, lane, a.syndromes, lane->items + N * lane.side, shared.solve, count, key);
    if (m.thread < count) descent.key[m.thread] = key;
    __syncthreads();
    return finish(m, a, a.problem, lane, lane->items + N * lane.side, index, descent, count, 0);
}

// ---- blocks -------------------------------------------------------------------------------------

// ns, for BP. Longer than kLongest of the host: a lane that is given up looks done, while its BP may still be at work.
constexpr long long LONGEST = 12000000000ll;

/// Brings what the host wants to the memory of the GPU until every lane is done, as others would wait long for it.
__device__ void carry_orders(const Follow& f, const Relay* relay) {
    const int t = threadIdx.x;
    bool over;
    do {
        if (t < f.lanes || t == f.most) *(volatile u64*)&f.order_here[t] = (u64)f.number << 32 | (u32)look(f.order[t]);
        over = !__syncthreads_or(t < f.lanes && look(f.at(t).finished) != f.number) ||
               __syncthreads_or(t == 0 && is_past(relay, f.serial));
        if (!over) __nanosleep(300);
    } while (!over);
}

/// The free columns for orders 1 and 2, once the pivots are known. False if the syndrome is not in their span.
__device__ bool list_free(Me m, Lane& lane, const u8* syndrome, Shared& shared, bool quick, int& count) {
    constexpr int SOME = 8;  // loads that do not wait for each other
    const bool left = quick ? syndrome_left(m, syndrome, (PivotSpace&)shared)
                            : syndrome_left(m, syndrome, Fingerprints(lane, shared.elimination), shared.elimination);
    FreeSpace& s = shared.open;
    clear(m, s.pivot, N / 32 + 1);
    __syncthreads();
    for (int start = m.thread; start < lane.pivots; start += SOME * NT) {
        int at[SOME];
#pragma unroll
        for (int k = 0; k < SOME; ++k) at[k] = start + k * NT < lane.pivots ? lane->basis[start + k * NT] : -1;
#pragma unroll
        for (int k = 0; k < SOME; ++k) at[k] = at[k] >= 0 ? lane->place[at[k]] : -1;
#pragma unroll
        for (int k = 0; k < SOME; ++k)
            if (at[k] >= 0) atomicOr(&s.pivot[at[k] >> 5], 1u << (at[k] & 31));
    }
    __syncthreads();
    const u64* const sorted = lane->items + N * lane.side;
    u64* const columns = free_columns(lane);
    const int wanted = min(max(SINGLES, PAIRS), N - lane.pivots);
    lane.all_paired = min(PAIRS, N - lane.pivots);
    int before = 0;
    for (int start = 0; before < wanted; start += NT) {
        const int w = start + m.thread, rest = lane.sorted - 32 * w;
        u32 v = rest <= 0 ? 0 : ~s.pivot[w] & (rest >= 32 ? FULL : (1u << rest) - 1), found;
        int j = before + (int)prefix_sum(m, (u32)__popc(v), found, s.sums);
        while (v && j < wanted) {
            int place[SOME], column[SOME];
#pragma unroll
            for (int k = 0; k < SOME; ++k) place[k] = v ? 32 * w + __ffs(v) - 1 : -1, v &= v - 1;
#pragma unroll
            for (int k = 0; k < SOME; ++k) column[k] = place[k] >= 0 ? (int)(u32)sorted[place[k]] : 0;
#pragma unroll
            for (int k = 0; k < SOME; ++k, ++j) {
                if (place[k] < 0 || j >= wanted) continue;
                columns[j] = (u64)place[k] << 32 | (u32)column[k];
                if (j < PAIRS) lane->paired[j] = column[k];
            }
        }
        before += found;
    }
    count = wanted;
    return !left;
}

/// The search of a failed run, as in decode().
__device__ void search_run(Me m, const Args& a, Shared& shared, const Follow& f, Lane& lane, int index) {
    const u8* const syndrome = a.syndromes;
    Board& board = f.at(index);
    if (m.thread <= KEEP) a.out_length[index * (KEEP + 1) + m.thread] = 0;
    open_slices(m, lane, board, f.number);
    const float* const reliability = a.reliability + (size_t)index * N;
    lane.side = sort_columns(m, reliability, lane, RANK + max(SINGLES, PAIRS), shared);
    bool quick = QUICK;
    const auto eliminate = [&] {
        const u64* const sorted = lane->items + N * lane.side;
        if (quick) {
            const Status status = find_quickly(m, a.problem, lane, sorted, syndrome, (PivotSpace&)shared,
                                               wanted_of(f, index));
            if (status != kLongList && status != kLongLog) return status;
            quick = false;
            close_slices(m, board);
            open_slices(m, lane, board, f.number);
        }
        return find_pivots(m, a.problem, lane, sorted, syndrome, shared.elimination);
    };
    Status status = eliminate();
    if (status == kFewColumns) {
        close_slices(m, board);
        open_slices(m, lane, board, f.number);
        lane.side = sort_columns(m, reliability, lane, N, shared);
        status = eliminate();
    }
    __syncthreads();
    int free = 0;
    if (status == kReady) {
        if (m.thread == 0) board.pivots = lane.pivots;
        publish(m, &board.eliminated, f.number);
        if (!list_free(m, lane, syndrome, shared, quick, free)) status = kInconsistent, free = 0;
        if (m.thread == 0)
            board.sorted = lane.sorted, board.side = lane.side, board.free = free, board.all_paired = lane.all_paired;
        publish(m, &board.closed, f.number);
    }
    if (status != kReady) close_slices(m, board);
    Shortlist best = {0, NONE};
    if (status == kReady) status = search_together(m, a, lane, shared, f, index, best);
    if (status == kReady) status = finish_words(m, a, lane, shared, f, index, best.size);
    report(m, a, index, status, best.size, false);
}

/// The search of a run, once its BP is over, if it has failed and is still wanted. A call of its own, as work() is.
__device__ __noinline__ void do_lane(Me m, const Args& a, const Follow& f, int index) {
    NEAR(Shared, shared);
    if (m.thread == 0) {
        const u32 state = look(f.done[index]);
        const bool failed = state >> 2 == f.number && (state & 3) == 0;  // the host lowers the other words itself
        shared.task = !failed || wanted_of(f, index).is_over();
    }
    __syncthreads();
    const bool skip = shared.task;
    __syncthreads();
    Lane lane = arrays_of(a, f, index);
    if (!skip) {
        if (m.thread == 0) atomicAdd(&f.open[f.group], 1u);
        search_run(m, a, shared, f, lane, index);
        if (m.thread == 0) atomicSub(&f.open[f.group], 1u);
    } else if (m.thread == 0) {
        *(volatile int*)&a.status[index] = kCancelled;
    }
    __syncthreads();
    if (m.thread == 0) {
        __threadfence();
        atomicExch(&f.at(index).finished, f.number);
    }
    __syncthreads();
}

struct TaskSpace {  // in the place of Shared
    u32 task, slice;
    u64 other;
};

/// Does something for a lane of the round: WAIT if there is nothing to do, LEAVE once every lane is done. since: when
/// the block began to. mine: whether this is the round of the block, else it only helps. A call of its own, as work().
enum : u32 { LEAVE, WAIT, WORD, GROUP, SLICE, SEARCH };
__device__ __noinline__ u32 do_task(Me m, const Args& a, const Follow& f, long long since, bool mine) {
    NEAR(TaskSpace, s);
    const u32 all = f.lanes == 32 ? FULL : (1u << f.lanes) - 1;
    const bool shares = mine && f.lanes > f.owners;  // the runs
    {
        __syncthreads();
        if (m.thread == 0) s.slice = 0;
        __syncthreads();
        // A slice that is behind, best one of a lane whose elimination is over. Of these any one, so that not all
        // blocks try to take the same.
        u32 best = 0;
        for (int i = m.thread; i < f.lanes * SLICES_OF_T; i += NT) {
            const int index = i / SLICES_OF_T, slice = i % SLICES_OF_T;
            const u64 state = look(f.at(index).slice[slice]);
            if (!is_free(state, f.number)) continue;
            __threadfence();
            const u32 behind = is_behind(arrays_of(a, f, index), f.at(index), slice, (u32)state >> 1, f.number);
            const u32 any = (i + 1) * (blockIdx.x + 1) * 0x9E3779B1u >> 16 & 0x3fff;
            if (behind) best = max(best, behind << 30 | any << 16 | (i + 1));
        }
        if (best) atomicMax(&s.slice, best);
        u32 word = 0, group = 0, finished = 0, ready = 0;
        if (m.warp == 0) {
            const bool lane = m.thread < f.lanes;
            const Board& board = f.at(lane ? m.thread : 0);
            const u64 tickets[2] = {lane ? look(board.word) : 0, lane ? look(board.ticket) : 0};
            __threadfence();
            const u32 counts[2] = {look(board.words), look(board.tasks)};
            word = __ballot_sync(FULL, (u32)(tickets[0] >> 32) == f.number && (u32)tickets[0] < counts[0]);
            group = __ballot_sync(FULL, (u32)(tickets[1] >> 32) == f.number && (u32)tickets[1] < counts[1]);
            finished = __ballot_sync(FULL, lane && look(board.finished) == f.number);
            if (shares) {
                const u32 taken = lane ? look(f.taken[m.thread]) : f.number;
                __threadfence();
                ready = __ballot_sync(FULL, taken != f.number && (look(f.done[m.thread]) >> 2 == f.number ||
                                                                  time_ns() - since > LONGEST));
            }
        }
        __syncthreads();
        if (m.thread == 0) {
            const auto take = [&](u64& ticket, const u32& count) {
                for (u64 next = look(ticket); (u32)(next >> 32) == f.number;) {
                    __threadfence();
                    if ((u32)next >= look(count)) break;
                    const u64 seen = atomicCAS(&ticket, next, next + 1);
                    if (seen == next) return (int)(u32)next;
                    next = seen;
                }
                return -1;
            };
            u32 task = mine && (finished == all || is_past(a.relay, f.serial)) ? LEAVE : WAIT;
            for (; ready && task == WAIT; ready &= ready - 1) {
                const int index = __ffs(ready) - 1;
                const u32 taken = look(f.taken[index]);
                __threadfence();
                // the number of a later round would be there only after its BP
                if (taken != f.number && (look(f.done[index]) >> 2 == f.number || time_ns() - since > LONGEST) &&
                    atomicCAS(&f.taken[index], taken, f.number) == taken)
                    task = SEARCH | index << 3;
            }
            if (task == WAIT && word) {
                Board& board = f.at(__ffs(word) - 1);
                if (const int k = take(board.word, board.words); k >= 0) task = WORD | (__ffs(word) - 1) << 3 | k << 8;
            }
            if (task == WAIT && group) {
                Board& board = f.at(__ffs(group) - 1);
                if (const int k = take(board.ticket, board.tasks); k >= 0)
                    task = GROUP | (__ffs(group) - 1) << 3 | k << 8;
            }
            if (task == WAIT && s.slice) {
                const int i = (s.slice & 0xffff) - 1, index = i / SLICES_OF_T, slice = i % SLICES_OF_T;
                Board& board = f.at(index);
                const u64 state = look(board.slice[slice]);
                if (is_free(state, f.number) && take_slice(board, slice, state)) {
                    task = SLICE | index << 3 | slice << 8;
                    s.slice = (u32)state >> 1;
                }
            }
            __threadfence();
            s.task = task;
        }
        __syncthreads();
        const u32 task = s.task, from = s.slice;
        __syncthreads();
        if (task <= WAIT) return task;
        const int index = task >> 3 & 31, number = task >> 8;
        if ((task & 7) == SEARCH) {
            do_lane(m, a, f, index);
            return task;
        }
        Board& board = f.at(index);
        Lane lane = arrays_of(a, f, index);
        read_board(lane, board);
        if ((task & 7) == SLICE) {
            extend(m, a.problem, lane, a.syndromes, board, f.slice(index, number), number, from,
                   f.number);
        } else if ((task & 7) == GROUP) {
            Shortlist best;
            take_tasks(m, a.problem, lane, board, f.slice(index, 0),
                        f.lists + (size_t)index * LISTS * KEEP, wanted_of(f, index), best, number, false);
        } else {
            take_words(m, a, lane, f, index, number);
        }
        return task;
    }
}

/// Another group with searches at work, the one whose round has begun first: its number << 32 | group; or NONE.
__device__ u64 other_group(Me m, const Follow& f) {
    NEAR(TaskSpace, s);
    __syncthreads();
    if (m.warp == 0) {
        const int g = m.thread;
        u64 x = NONE;
        if (g < f.groups && g != f.group && look(f.open[g])) x = look(f.sizes[g]) >> 32 << 32 | g;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) x = min(x, __shfl_xor_sync(FULL, x, o));
        if (m.thread == 0) s.other = x;
    }
    __syncthreads();
    return s.other;
}
/// Does something for that group. False if there is nothing.
__device__ bool help_other(Me m, const Follow& f, u64 which) {
    Follow other = f.all[(u32)which];
    const u64 size = look(f.sizes[(u32)which]);
    other.number = which >> 32, other.lanes = size >> 32 == which >> 32 ? (int)(u32)size : 0;
    other.spare = f.spare;
    __syncthreads();
    // the threads may have seen different sizes, if the next round has just begun
    if (!__syncthreads_and(other.lanes != 0)) return false;
    return do_task(m, f.all_args[(u32)which], other, 0, false) != WAIT;
}

/// Works on the boards until every lane of the round is done; on those of an earlier round first, as the host needs it
/// first.
__device__ void help(Me m, const Args& a, const Follow& f) {
    const long long since = time_ns();
    while (true) {
        const u64 which = other_group(m, f);
        const bool first = which >> 32 < f.number;
        if (first && help_other(m, f, which)) continue;
        const u32 task = do_task(m, a, f, since, true);
        if (task == LEAVE) return;
        if (task == WAIT && (which == NONE || first || !help_other(m, f, which))) __nanosleep(300);
    }
}

/// What a block does in a round. A call of its own: within the loop over the rounds the compiler makes code of it that
/// stops with an illegal instruction where blocks help each other.
__device__ __noinline__ void work(Me m, const Args& a, Follow& f) {
    NEAR(Shared, shared);
    const int index = blockIdx.x;
    if (m.thread == 0) {
        const long long start = time_ns();
        u64 size = look(f.sizes[f.group]);
        // The first block, which passes the bell on, may be so late that the round is over and the next one in BP.
        while (size >> 32 != f.number && !is_later(size >> 32, f.number) && !is_past(a.relay, f.serial) &&
               time_ns() - start < LONGEST) {
            __nanosleep(200);  // unlike a loop, this leaves the processor to the runs
            size = look(f.sizes[f.group]);
        }
        shared.task = size >> 32 == f.number ? (u32)size : 0;
    }
    __syncthreads();
    f.lanes = shared.task;
    __syncthreads();
    if (index == f.owners) {
        if (f.lanes) carry_orders(f, a.relay);
        return;
    }
    if (f.lanes <= f.owners && index < f.lanes) {
        if (m.thread == 0) {
            const long long start = time_ns();
            while (look(f.done[index]) >> 2 != f.number && time_ns() - start < LONGEST) __nanosleep(200);
            __threadfence();
        }
        __syncthreads();
        do_lane(m, a, f, index);
    }
    if (f.lanes) help(m, a, f);
}

extern "C" __global__ void __launch_bounds__(NT, BESIDE) osd_single(const Args a, const Follow given) {
    Me m;
    m.thread = threadIdx.x, m.warp = m.thread >> 5, m.lane = m.thread & 31;
    Follow f = given;
    const long long since = time_ns();
    // Until the next round begins, the blocks that have no lane help the other groups.
    const auto meanwhile = [&] {
        const u64 which = (int)blockIdx.x > f.owners ? other_group(m, f) : NONE;
        return which != NONE && help_other(m, f, which);
    };
    while (next_round(a.bell, a.relay, f.serial, since, f.teams, meanwhile)) {
        f.number = number_of(f.serial);
        work(m, a, f);
    }
}
