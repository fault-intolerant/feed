// A word of the shortlist by a whole block: from the matrix T, lowered as in finish_some() of osd.cu, and written to
// the host. Compiled between osd.cu and single_osd.cu.

constexpr int WORD_ROOM = 1024, WORD_GAINS = 2048;  // columns and moves, those that have left included
struct OneSpace {  // in the place of Shared
    u64 gains[WORD_GAINS];  // as in DescentSpace; 0: not possible any more
    int of_move[MOVES > 0 ? WORD_GAINS : 1][MW];  // the columns of the move
    u64 tops[WARPS], label, hash, cost;
    u32 bits[WN];
    int columns[WORD_ROOM];  // -1: has left
    int flipped[MW];  // by the last move
    bool left[MW];    // which of them were in the word
    u32 num_columns, count, sums[WARPS];
};
static_assert(sizeof(OneSpace) <= SHARED_ROOM, "more shared memory than a block can have");

/// Calls visit(move, c, d) for the moves of the pairs that pair_of(i, c, d) gives for i < count, c = -1: none.
template <typename P, typename V>
__device__ __forceinline__ void each_of_pairs(Me m, const Problem& p, int count, P pair_of, V visit) {
    constexpr int SOME = 2;
    for (int start = m.thread - m.lane; start < count; start += SOME * NT) {
        int c[SOME], d[SOME], begin[SOME], size[SOME], all = 0;
        int4 slot[SOME];
#pragma unroll
        for (int n = 0; n < SOME; ++n) {
            c[n] = d[n] = -1;
            if (start + n * NT + m.lane < count) pair_of(start + n * NT + m.lane, c[n], d[n]);
        }
#pragma unroll
        for (int n = 0; n < SOME; ++n)
            if (c[n] >= 0) slot[n] = p.pairs.slots[slot_of_pair(c[n], d[n])];
#pragma unroll
        for (int n = 0; n < SOME; ++n) {
            begin[n] = size[n] = 0;
            if (c[n] >= 0) moves_of_pair(p.pairs, c[n], d[n], begin[n], size[n], slot[n]);
            all += size[n];
        }
        each_of_ranges(m.lane, 0, all, [&](int, int owner, int at) {
            int next = -1, one = -1, two = -1;
#pragma unroll
            for (int n = 0; n < SOME; ++n) {
                const int many = __shfl_sync(FULL, size[n], owner), from = __shfl_sync(FULL, begin[n], owner);
                const int x = __shfl_sync(FULL, c[n], owner), y = __shfl_sync(FULL, d[n], owner);
                if (at >= 0 && at < many) next = from + at, one = x, two = y;
                at = at < many ? -1 : at - many;
            }
            if (next >= 0) visit(p.pairs.moves[next], one, two);
            return true;
        });
    }
}

/// Word j of the shortlist, that of the key. center: a bit for each pivot; T: [slices][M][BW].
__device__ Status write_word(Me m, const Args& a, const Lane& lane, const u32* center, const u32* T, int index, int j,
                             u64 key, OneSpace& s) {
    const Problem& p = a.problem;
    clear(m, s.bits, WN);
    if (m.thread == 0) s.num_columns = s.count = 0, s.label = s.hash = s.cost = 0;
    __syncthreads();
    const auto enter = [&](int c) {
        atomicOr(&s.bits[c >> 5], 1u << (c & 31));
        const u32 at = atomicAdd(&s.num_columns, 1u);
        if (at < WORD_ROOM) s.columns[at] = c;
    };
    {
        const int at = (int)((key >> BB) & ((1u << AB) - 1)) - 1, b = (int)(key & ((1u << BB) - 1)) - 1;
        const int flips[2] = {at < 0 ? -1 : (int)(u32)lane->items[N * lane.side + at], b < 0 ? -1 : lane->paired[b]};
        int check[2][DC];
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            load_checks(p, max(flips[f], 0), check[f]);
#pragma unroll
            for (int d = 0; d < DC; ++d)
                if (flips[f] < 0) check[f][d] = -1;
        }
        for (int w = m.thread; 32 * w < lane.pivots; w += NT) {
            const u32* const slice = T + (size_t)(w / BW) * (M * BW) + w % BW;
            u32 v = center[w];
#pragma unroll
            for (int d = 0; d < 2 * DC; ++d)
                if (check[d / DC][d % DC] >= 0) v ^= slice[BW * check[d / DC][d % DC]];
            for (; v; v &= v - 1) enter(lane->basis[32 * w + __ffs(v) - 1]);
        }
        if (m.thread < 2 && flips[m.thread] >= 0) enter(flips[m.thread]);
    }
    __syncthreads();
    int length = s.num_columns;
    if (length > WORD_ROOM) return kManyColumns;
#if MOVES > 0
    const auto in_word = [&](int c) { return c >= 0 && has(s.bits, c); };
    /// Notes a move of positive gain that `counts`, given its columns and which of them are in the word.
    const auto look_at = [&](int move, auto counts) {
        int column[MW], cost[MW], gain = 0;
        bool in[MW];
#pragma unroll
        for (int k = 0; k < MW; ++k) column[k] = p.move_columns[MW * move + k];
#pragma unroll
        for (int k = 0; k < MW; ++k) cost[k] = p.move_costs[MW * move + k];
#pragma unroll
        for (int k = 0; k < MW; ++k) in[k] = in_word(column[k]), gain += in[k] ? cost[k] : -cost[k];
        if (gain <= 0 || !counts(column, in)) return;
        const u32 at = atomicAdd(&s.count, 1u);
        if (at >= WORD_GAINS) return;
        s.gains[at] = make_gain(gain, move);
#pragma unroll
        for (int k = 0; k < MW; ++k) s.of_move[at][k] = column[k];
    };
    if (DM < length) {  // the moves of each column, each move from its first column in the word
        constexpr int SOME = 4;
        for (int start = m.thread; start < DM * length; start += SOME * NT) {
            int next[SOME], c[SOME];
#pragma unroll
            for (int k = 0; k < SOME; ++k) {
                const int i = start + k * NT;
                c[k] = i < DM * length ? s.columns[i / DM] : -1;
                next[k] = c[k] >= 0 ? p.column_moves[DM * c[k] + i % DM] : -1;
            }
#pragma unroll
            for (int k = 0; k < SOME; ++k)
                if (next[k] >= 0)
                    look_at(next[k], [&](const int* column, const bool* in) {
                        int first = -1;
#pragma unroll
                        for (int l = MW - 1; l >= 0; --l) first = in[l] ? column[l] : first;
                        return first == c[k];
                    });
        }
    } else {
        // all pairs of columns, each move from the first two: number i and the one `apart` places on, in a circle
        each_of_pairs(m, p, length * (length - 1) / 2,
            [&](int e, int& c, int& d) {
                const int i = e % length, other = i + e / length + 1;
                c = s.columns[i], d = s.columns[other < length ? other : other - length];
            },
            [&](int move, int c, int d) {
                look_at(move, [&](const int* column, const bool* in) {
                    bool first = true;
                    int met = 0;
#pragma unroll
                    for (int k = 0; k < MW; ++k) {
                        if (column[k] == c || column[k] == d) ++met;
                        else if (met < 2) first &= !in[k];
                    }
                    return first;
                });
            });
        for (int i = m.thread; SINGLE && i < length; i += NT) {
            const int c = s.columns[i];
            for (int at = p.pairs.lone_start[c]; at < p.pairs.lone_start[c + 1]; ++at)
                look_at(p.pairs.lone_move[at], [&](const int* column, const bool* in) {
                    bool alone = true;
#pragma unroll
                    for (int k = 0; k < MW; ++k) alone &= column[k] == c || !in[k];
                    return alone;
                });
        }
    }
    // as descend(), but moves that are not possible any more stay in the list as 0
    const bool listed = DM < 2 * length;
    while (true) {
        __syncthreads();
        const int size = s.count;
        if (size > WORD_GAINS) return kManyMoves;
        u64 top = 0, mine = 0;
        int at = -1;
        for (int i = m.thread; i < size; i += NT)
            if (const u64 gain = s.gains[i]; gain > mine) mine = gain, at = i;
        top = mine;
        for (int o = 16; o; o >>= 1) top = max(top, (u64)__shfl_xor_sync(FULL, top, o));
        if (m.lane == 0) s.tops[m.warp] = top;
        __syncthreads();
        for (int w = 0; w < WARPS; ++w) top = max(top, s.tops[w]);
        if (top == 0) break;
        if (top == mine) {  // one thread
            int entering = 0;
            for (int k = 0; k < MW; ++k) {
                const int c = s.of_move[at][k];
                s.flipped[k] = c, s.left[k] = false;
                if (c < 0) continue;
                const bool was = has(s.bits, c);
                s.bits[c >> 5] ^= 1u << (c & 31);
                s.left[k] = was;
                if (!was && length + entering < WORD_ROOM) s.columns[length + entering] = c;
                entering += !was;
            }
            s.num_columns = length + entering;
        }
        __syncthreads();
        length = s.num_columns;
        if (length > WORD_ROOM) return kManyColumns;
        int flipped[MW];
        bool left[MW];
#pragma unroll
        for (int k = 0; k < MW; ++k) flipped[k] = s.flipped[k], left[k] = s.left[k];
        const auto has_left = [&](int c) {
            bool is = false;
#pragma unroll
            for (int k = 0; k < MW; ++k) is |= left[k] && c == flipped[k];
            return is;
        };
        for (int i = m.thread; i < length; i += NT)
            if (has_left(s.columns[i])) s.columns[i] = -1;
        for (int i = m.thread; i < size; i += NT) {
            bool meets = false;
#pragma unroll
            for (int k = 0; k < MW; ++k) {
                const int c = s.of_move[i][k];
#pragma unroll
                for (int l = 0; l < MW; ++l) meets |= c >= 0 && c == flipped[l];
            }
            if (meets) s.gains[i] = 0;
        }
        // Each new move from its first flipped column f; if from a pair, also from its first other column in the word.
        const auto add = [&](int move, int f, bool paired, int c) {
            look_at(move, [&](const int* column, const bool* in) {
                bool is = true, before = true;  // before: whether f is still to come
                int first = -1;
#pragma unroll
                for (int k = MW - 1; k >= 0; --k)
                    if (column[k] != f && in[k]) first = column[k];
#pragma unroll
                for (int l = 0; l < MW; ++l) {
                    before &= flipped[l] != f;
#pragma unroll
                    for (int k = 0; k < MW; ++k) is &= !(before && column[k] >= 0 && column[k] == flipped[l]);
                }
                return is && (!paired || first == c);
            });
        };
        if (listed) {
            for (int i = m.thread; i < MW * DM; i += NT) {
                const int f = flipped[i / DM], next = f >= 0 ? p.column_moves[DM * f + i % DM] : -1;
                if (next >= 0) add(next, f, false, -1);
            }
        } else {
            each_of_pairs(m, p, MW * length,
                [&](int e, int& c, int& d) {
                    d = flipped[e / length], c = d < 0 ? -1 : s.columns[e % length];
                    if (c == d || has_left(c)) c = -1;
                },
                [&](int next, int c, int f) { add(next, f, true, c); });
            if (SINGLE && m.thread < MW && flipped[m.thread] >= 0 && !left[m.thread]) {
                const int f = flipped[m.thread];
                for (int k = p.pairs.lone_start[f]; k < p.pairs.lone_start[f + 1]; ++k)
                    add(p.pairs.lone_move[k], f, true, -1);
            }
        }
    }
#endif
    __syncthreads();
    // the columns in ascending order
    const int out = index * (KEEP + 1) + j;
    OUT* const support = a.out_support + (size_t)out * CAP;
    i64 cost = 0;
    u64 label = 0, hash = 0;
    length = 0;
    for (int start = 0; start < WN; start += NT) {
        const int w = start + m.thread;
        u32 v = w < WN ? s.bits[w] : 0, found;
        int at = length + (int)prefix_sum(m, (u32)__popc(v), found, s.sums);
        for (; v; v &= v - 1, ++at) {
            const int c = 32 * w + __ffs(v) - 1;
            if (at < CAP) support[at] = (OUT)c;
            cost += p.cost[c], label ^= p.label[c], hash ^= p.key[c];
        }
        length += found;
    }
    if (cost) atomicAdd((u64*)&s.cost, (u64)cost);
    if (label) atomicXor(&s.label, label);
    if (hash) atomicXor(&s.hash, hash);
    __syncthreads();
    if (m.thread == 0) {
        a.out_cost[out] = (i64)s.cost;
        a.out_label[out] = s.label;
        a.out_length[out] = length;
        a.out_hash[out] = s.hash;
    }
    return length > CAP ? kLongSupport : kReady;
}
