// The elimination of a run in single shots, by one block. The same pivots and the same log as by find_pivots() of
// osd.cu, but no round waits for the memory of the GPU: all lists are in shared memory, and while one warp eliminates a
// panel, the others look for the lists that it may change, read the next columns and pass the round before on to the
// blocks that follow the log. Compiled after osd.cu.

constexpr u32 EMPTY = 0xffff;
#if M > 2048
typedef u16 High;  // fingerprints of 48 bits, to save room
#else
typedef u32 High;
#endif
struct alignas(16) Slots {  // rows without pivot in the image of a pivot row, in any order, with EMPTY between them
    u16 row[8];
};
struct PivotBase {  // in the place of Shared
    Slots list[M];       // of the pivot rows. Those with more than 8 rows go on in a chunk
    u32 low[M];          // with `high` the fingerprint of a list, or of the row itself without pivot
    High high[M];
    u16 next[M];         // the chunk of a list, 0: none
    u16 may_change[M];   // pivot rows whose list has a row of the panel
    u8 place[M];         // of a marked row among the panel rows
    u8 load[M];          // number of the lists that have had this row, at most 255
    u32 pivots[WM], mark[WM];
    u32 V[PW][RW], done[RW];  // panel columns and pivot rows as sets of panel rows
    u32 row_low[RMAX], row_high[RMAX];  // the fingerprints of the panel rows
    u32 row_load[RMAX];
    u16 row_of[RMAX], found[RMAX];
    u8 column_of[RMAX];
    int col[PW], at[PW];
    short prow[PW], pivotal[PW], checks[PW][DC];
    OUT ahead_col[NT];
    short ahead[NT][DC];
    u32 masks[2][WARPS];
    u32 num_rows, num_may_change, num_changed, num_pivotal, num_chunks, overflow, cancelled, bits[2];
    u64 wide_sums[WARPS];
};
constexpr int CHUNK_ROOM = (SHARED_ROOM - (int)sizeof(PivotBase) - 64) / 18;
constexpr bool QUICK = CHUNK_ROOM >= 32 && DC * PW <= NT;  // else find_pivots() has to do it
constexpr int CHUNKS = CHUNK_ROOM < 1 ? 1 : CHUNK_ROOM < 4096 ? CHUNK_ROOM : 4096;
struct PivotSpace : PivotBase {
    Slots chunk[CHUNKS];
    u16 more[CHUNKS];  // the next one of a list, 0: none
};
static_assert(!QUICK || sizeof(PivotSpace) <= SHARED_ROOM, "more shared memory than a block can have");

__device__ __forceinline__ u32 row_in(const uint4& x, int k) {
    return (k < 2 ? x.x : k < 4 ? x.y : k < 6 ? x.z : x.w) >> (16 * (k & 1)) & 0xffff;
}
__device__ __forceinline__ uint4 slots_of(const Slots& slots) { return *(const uint4*)&slots; }

/// Call f(i) for the rows i without pivot in the image of unit vector t: t itself or its list.
template <typename F>
__device__ __forceinline__ void visit(const PivotSpace& s, int t, F f) {
    if (!has(s.pivots, t)) {
        f(t);
        return;
    }
    const Slots* part = &s.list[t];
    for (int next = s.next[t];; next = s.more[next - 1]) {
        const uint4 x = slots_of(*part);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            if (const u32 i = row_in(x, k); i != EMPTY) f((int)i);
        if (!next) break;
        part = &s.chunk[next - 1];
    }
}

/// The lists after a panel, those of its pivot rows and the others that have one of these, and their log entries, as by
/// rewrite() of osd.cu. One thread per list.
template <int W>
__device__ __forceinline__ void change_lists(Me m, const Lane& lane, PivotSpace& s, int logged, int before, int round) {
    const int fresh = s.num_pivotal, count = fresh + s.num_may_change;
    for (int e = m.thread; e < count; e += NT) {
        const bool is_new = e < fresh;
        const int column = is_new ? s.pivotal[e] : 0;
        const int t = is_new ? s.row_of[s.prow[column]] : s.may_change[e - fresh];
        u32 z[W], held[W], low = 0, high = 0;  // z: the sum of the columns of its new pivot rows. held: its open rows
#pragma unroll
        for (int w = 0; w < W; ++w) z[w] = is_new ? s.V[column][w] : 0, held[w] = 0;
        // a row of the panel or -1
        const auto place_of = [&](u32 i) { return i != EMPTY && has(s.mark, (int)i) ? (int)s.place[i] : -1; };
        int place[8];
        uint4 first = {FULL, FULL, FULL, FULL};
#pragma unroll
        for (int k = 0; k < 8; ++k) place[k] = -1;
        if (!is_new) {
            bool changes = false;
            const auto read = [&](int r) {
                if (r < 0) return;
                if (has(s.done, r)) {
                    const u32* const v = s.V[s.column_of[r]];
#pragma unroll
                    for (int w = 0; w < W; ++w) z[w] ^= v[w];
                    low ^= s.row_low[r], high ^= s.row_high[r];
                    changes = true;
                } else {
#pragma unroll
                    for (int w = 0; w < W; ++w) held[w] |= w == r >> 5 ? 1u << (r & 31) : 0;
                }
            };
            first = slots_of(s.list[t]);
#pragma unroll
            for (int k = 0; k < 8; ++k) place[k] = place_of(row_in(first, k));
#pragma unroll
            for (int k = 0; k < 8; ++k) read(place[k]);
            for (int next = s.next[t]; next; next = s.more[next - 1])
                for (int k = 0; k < 8; ++k) read(place_of(s.chunk[next - 1].row[k]));
            if (!changes) continue;
        }
        u64 add = 0;
        u32 enter[W], leave[W];  // rows of the panel
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const u32 done = s.done[w];
            for (u32 closed = z[w] & done; closed; closed &= closed - 1)
                add |= 1ull << s.column_of[32 * w + __ffs(closed) - 1];
            enter[w] = z[w] & ~done & ~held[w];
            leave[w] = done | (z[w] & held[w]);
            for (u32 x = z[w] & ~done; x; x &= x - 1) {
                const int r = 32 * w + __ffs(x) - 1;
                low ^= s.row_low[r], high ^= s.row_high[r];
            }
        }
        const auto next_row = [&]() -> u32 {  // that enters the list
#pragma unroll
            for (int w = 0; w < W; ++w)
                if (enter[w]) {
                    const int r = 32 * w + __ffs(enter[w]) - 1;
                    enter[w] &= enter[w] - 1;
                    atomicAdd(&s.row_load[r], 1u);
                    return s.row_of[r];
                }
            return EMPTY;
        };
        // the free slots are filled first
        u32 row = next_row();
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const bool left = place[k] >= 0 && has(leave, place[k]);
            if (is_new || left || (row != EMPTY && row_in(first, k) == EMPTY)) {
                s.list[t].row[k] = row;
                if (row != EMPTY) row = next_row();
            }
        }
        u16* link = &s.next[t];
        while (*link) {
            const int chunk = *link - 1;
            for (int k = 0; k < 8; ++k) {
                const u32 i = s.chunk[chunk].row[k];
                const int r = place_of(i);
                if ((r >= 0 && has(leave, r)) || (row != EMPTY && i == EMPTY)) {
                    s.chunk[chunk].row[k] = row;
                    if (row != EMPTY) row = next_row();
                }
            }
            link = &s.more[chunk];
        }
        while (row != EMPTY) {
            const u32 chunk = atomicAdd(&s.num_chunks, 1u);
            if (chunk >= CHUNKS) {
                s.overflow = 1;
                break;
            }
            s.more[chunk] = 0;
            for (int k = 0; k < 8; ++k) {
                s.chunk[chunk].row[k] = row;
                if (row != EMPTY) row = next_row();
            }
            *link = chunk + 1;
            link = &s.more[chunk];
        }
        if (is_new) s.low[t] = low, s.high[t] = high;
        else s.low[t] ^= low, s.high[t] ^= high;
        const int at = logged + (is_new ? e : fresh + (int)atomicAdd(&s.num_changed, 1u));
        if (at >= LOG) {
            s.overflow = 1;
            continue;
        }
        lane->log_row[at] = t;
        lane->log_add[at] = add;
        if (is_new) {
            atomicOr(&s.pivots[t >> 5], 1u << (t & 31));
            lane->pivot[t] = s.col[column];
            lane->basis[before + e] = s.col[column];
            lane->seat[before + e] = PW * round + column;
            lane->log_panel[(DC + 2) * (PW * round + column)] = before + e;
        }
    }
}

__device__ __forceinline__ void read_ahead(const Problem& p, const u64* sorted, PivotSpace& s, int i) {
    const int c = (int)(u32)sorted[i], slot = i & (NT - 1);
    int check[DC];
    load_checks(p, c, check);
    s.ahead_col[slot] = (OUT)c;
#pragma unroll
    for (int d = 0; d < DC; ++d) s.ahead[slot][d] = check[d];
}

/// Whether the syndrome is not in the span of the pivots.
__device__ bool syndrome_left(Me m, const u8* syndrome, PivotSpace& s) {
    if (m.thread == 0) s.bits[0] = s.bits[1] = 0;
    __syncthreads();
    u32 low = 0, high = 0;
    for (int t = m.thread; t < M; t += NT)
        if (syndrome[t]) low ^= s.low[t], high ^= s.high[t];
    if (low) atomicXor(&s.bits[0], low);
    if (high) atomicXor(&s.bits[1], high);
    __syncthreads();
    const bool left = (s.bits[0] | s.bits[1]) != 0;
    __syncthreads();
    return left;
}

/// Whether the host still wants the search of a run.
struct Wanted {
    const u64 *order, *idle;  // see Follow in single_osd.cu
    u32 number;
    __device__ __forceinline__ bool is_over() const {
        const u64 x = *(const volatile u64*)order, y = *(const volatile u64*)idle;
        return (x >> 32 == number && (int)(u32)x < 0) || (y >> 32 == number && (u32)y);
    }
};

/// As find_pivots() of osd.cu. kLongList or kLongLog: there is not enough room here, but find_pivots() may have it.
/// kCancelled: the search is not wanted any more.
__device__ Status find_quickly(Me m, const Problem& problem, Lane& given, const u64* sorted, const u8* syndrome,
                               PivotSpace& s, const Wanted wanted_still) {
    const Problem p = problem;  // in registers: loads from the stack would be as slow as those from other memory
    const Lane lane = given;
    clear(m, s.pivots, WM);
    for (int t = m.thread; t < M; t += NT) {
        const u64 x = fingerprint(t);
        s.low[t] = (u32)x, s.high[t] = (High)(x >> 32);
        s.load[t] = 0, s.next[t] = 0;
        lane->pivot[t] = -1;
    }
    if (m.thread == 0) s.overflow = s.cancelled = s.num_chunks = 0;
    __syncthreads();
    int num_pivots = 0, position = 0, loaded = 0, round = 0, logged = 0, turn = 0;
    bool enough = false;
    while (num_pivots < RANK && position < lane.sorted) {
        if (position - num_pivots >= max(SINGLES, PAIRS) && !syndrome_left(m, syndrome, s)) {
            enough = true;
            break;
        }
        // the next columns outside the span of the pivots
        int columns = 0;
        while (columns < PW && position < lane.sorted) {
            if (loaded < min(position + NT, lane.sorted)) {
                const int limit = min(position + NT, lane.sorted);
                for (int i = loaded + m.thread; i < limit; i += NT) read_ahead(p, sorted, s, i);
                loaded = limit;
                __syncthreads();
            }
            const int i = position + m.thread, slot = i & (NT - 1), c = s.ahead_col[slot];
            int check[DC];
            u32 low = 0, high = 0;
#pragma unroll
            for (int d = 0; d < DC; ++d) check[d] = i < lane.sorted ? s.ahead[slot][d] : -1;
#pragma unroll
            for (int d = 0; d < DC; ++d)
                if (check[d] >= 0) low ^= s.low[check[d]], high ^= s.high[check[d]];
            const u32 mask = __ballot_sync(FULL, (low | high) != 0);
            u32* const masks = s.masks[turn++ & 1];
            if (m.lane == 0) masks[m.warp] = mask;
            __syncthreads();
            int before = columns, all = columns, last = 0, wanted = 0;
            u32 rest = 0;  // the word with column PW - 1 of the panel, whose place is `last`
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                const u32 x = masks[w];
                const int here = __popc(x);
                before += w < m.warp ? here : 0;
                if (all < PW && all + here >= PW) rest = x, wanted = PW - all, last = 32 * w;
                all += here;
            }
#pragma unroll
            for (int half = 16; half; half >>= 1) {
                const int below = __popc(rest & ((1u << half) - 1));
                if (wanted > below) wanted -= below, last += half, rest >>= half;
            }
            const int j = before + __popc(mask & ((1u << m.lane) - 1));
            if ((mask >> m.lane & 1) && j < PW) {
                s.col[j] = c, s.at[j] = i;
#pragma unroll
                for (int d = 0; d < DC; ++d) s.checks[j][d] = check[d];
            }
            columns = min(all, PW);
            position += all >= PW ? last + 1 : NT;
        }
        if (columns == 0) break;

        // the rows of the panel: rows without pivot in the images of its checks
        int rows;
        for (;;) {
            clear(m, s.mark, WM);
            if (m.thread == 0) s.num_rows = s.num_may_change = s.num_changed = 0;
            __syncthreads();
            if (const int t = m.thread < columns * DC ? s.checks[m.thread / DC][m.thread % DC] : -1; t >= 0)
                visit(s, t, [&](int i) {
                    const u32 bit = 1u << (i & 31);
                    if (atomicOr(&s.mark[i >> 5], bit) & bit) return;
                    const u32 r = atomicAdd(&s.num_rows, 1u);
                    if (r < RMAX) s.found[r] = i;
                });
            __syncthreads();
            rows = s.num_rows;
            __syncthreads();
            if (rows <= RMAX) break;
            if (columns == 1) return kLongList;
            columns >>= 1;  // rare: take fewer columns
            position = loaded = s.at[columns - 1] + 1;
        }
        {
            // those with the fewest holders first, as in find_pivots()
            const bool valid = m.thread < rows;
            const int i = valid ? s.found[m.thread] : 0;
            const u32 load = valid ? s.load[i] : 0;
            const int size = load < 1 ? 0 : load < 2 ? 1 : load < 4 ? 2 : load < 8 ? 3 : load < 32 ? 4 : 5;
            u64 total;
            const u64 before = prefix_sum(m, valid ? 1ull << (10 * size) : 0ull, total, s.wide_sums);
            int r = (int)(before >> (10 * size)) & 1023;
            for (int k = 0; k < size; ++k) r += (int)(total >> (10 * k)) & 1023;
            if (valid) {
                s.row_of[r] = i, s.row_load[r] = load, s.place[i] = r;
                s.row_low[r] = s.low[i], s.row_high[r] = s.high[i];
            }
            clear(m, &s.V[0][0], PW * RW);
        }
        __syncthreads();
        if (const int j = m.thread / DC, t = m.thread < columns * DC ? s.checks[j][m.thread % DC] : -1; t >= 0)
            visit(s, t, [&](int i) {
                const int r = s.place[i];
                atomicXor(&s.V[j][r >> 5], 1u << (r & 31));
            });
        __syncthreads();
        const int ahead = min(position + NT, lane.sorted);
        if (m.warp == 0) {
            if (rows <= 32) eliminate<1>(m, s, rows, columns);
            else if (rows <= 64) eliminate<2>(m, s, rows, columns);
            else if (rows <= 96) eliminate<3>(m, s, rows, columns);
            else if (rows <= 128) eliminate<4>(m, s, rows, columns);
            else eliminate<RW>(m, s, rows, columns);
        } else {
            if (m.thread == 32 && round) {
                __threadfence();  // the others have passed a barrier since they wrote the log
                atomicExch(&lane->rounds, (u32)round);
            }
            if (m.thread == 33 && wanted_still.is_over()) s.cancelled = 1;
            for (int i = loaded + m.thread - 32; i < ahead; i += NT - 32) read_ahead(p, sorted, s, i);
            for (int start = 32 * (m.warp - 1); start < M; start += NT - 32) {
                const int t = start + m.lane;
                bool may = false;
                if (t < M && has(s.pivots, t)) visit(s, t, [&](int i) { may |= has(s.mark, i); });
                const u32 mask = __ballot_sync(FULL, may);
                if (!mask) continue;
                u32 at = m.lane == 0 ? atomicAdd(&s.num_may_change, (u32)__popc(mask)) : 0;
                at = __shfl_sync(FULL, at, 0);
                if (may) s.may_change[at + __popc(mask & ((1u << m.lane) - 1))] = t;
            }
        }
        loaded = max(loaded, ahead);
        __syncthreads();
        if (round == ROUNDS) return kLongLog;
        if (rows <= 64) change_lists<2>(m, lane, s, logged, num_pivots, round);
        else if (rows <= 128) change_lists<4>(m, lane, s, logged, num_pivots, round);
        else change_lists<RW>(m, lane, s, logged, num_pivots, round);
        for (int e = m.thread; e < PW * (DC + 2); e += NT) {
            const int j = e / (DC + 2), d = e % (DC + 2);
            const bool used = j < columns && s.prow[j] >= 0;
            if (d > DC || (used && d == 0)) continue;  // not used, or done by change_lists
            lane->log_panel[PW * (DC + 2) * round + e] = used ? s.checks[j][d - 1] : -1;
        }
        __syncthreads();
        const int pivotal = s.num_pivotal, changes = pivotal + s.num_changed;
        if (s.cancelled) return kCancelled;
        if (s.overflow) return kLongList;
        if (m.thread < rows) s.load[s.row_of[m.thread]] = min(s.row_load[m.thread], 255u);
        num_pivots += pivotal;
        if (m.thread == 0) {
            lane->log_size[2 * round] = logged, lane->log_size[2 * round + 1] = changes;
            lane->reach[2 * round] = position, lane->reach[2 * round + 1] = num_pivots;
        }
        logged += changes;
        ++round;
    }
    publish(m, &lane->rounds, round);
    given.pivots = num_pivots;
    if (num_pivots == RANK || enough) return kReady;
    if (lane.sorted == N) return kRankTooLow;
    return syndrome_left(m, syndrome, s) ? kFewColumns : kReady;
}
