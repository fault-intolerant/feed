// Recombination and local entropy, see ../estimator.py for the design.
//
// Sizes set by estimator.py: M checks, N columns, DC checks per column, MW columns per move (a multiple of
// 4), WN words of N bits; HASH entries of the table of words (a power of 2); the capacities WORDS (of the
// store), RECORDS, CAP (columns of a word), DMAX (columns in which two parents differ), PMAX (moves that
// lower a word); for a class: STATES, SLOTS (stored words), SEEDS and VISITED (its table, a power of 2);
// AHEAD, the states expanded at once; TRIES, the neighbours looked at together (a multiple of 32 NT); NT
// threads of a block of explore (a multiple of 32); STATE_BITS of the number of a state in a key with its
// cost; COLUMN, the type of a stored column; ROW_BITS and ROW, bits and words of a row of Problem::rows; FACTS,
// width of Problem::facts; WEIGHTS, whether there is Problem::weight; ROOM_CAP, columns of a stored state.
// The file is compiled in three variants. With SIFT, the columns in which two parents may differ, for sift_pairs. With LONG,
// the columns of a word, for compare_classes: TEAM warps of a block, SEATS blocks on a processor, and in a block QUEUE
// open states, KEPT new states of a warp, EARLIEST entries to find equal ones.
// A shot that exceeds a capacity reports which one and is left to the CPU.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

#define FULL 0xffffffffu
#define NONE 0xffffffffffffffffull
#define INFINITE 0x7fffffffffffffffll

enum Status { kReady, kLongDifference, kManyMoves, kLongSupport, kManyWords, kManyStates, kAgain = 100 };

/// A move for a word with some of its columns, to be judged with one load.
struct alignas(16) Entry {
    COLUMN other[MW - 1];  // its other columns, d first; c: none
    COLUMN more;
    int change;            // of the cost, if none of the other ones but d is in the word
    int move;
    int first;             // the first of its `more` other entries
    int next;              // the next pair of c with the same bit; 0: none
    u64 key;               // of the move
};

// Tables of the problem.
struct Problem {
    const short* checks;      // [N][DC], -1: none
    const int* cost;          // [N]
    const u64* label;         // [N]
    const u64* key;           // [N] of the hash of a word
    const int* near_start;    // [N + 1] entries of a column in the arrays below, by move
    const int* near_move;     // a move that contains the column
    const int* near_columns;  // [entries][MW] its columns, its costs and its key once more, to load all at once
    const int* near_costs;
    const u64* near_key;
    const int* move_columns;  // [moves][MW], -1: none
    const int* move_costs;    // [moves][MW], 0: none
    const u64* move_key;      // [moves] change of the hash
    const int* near_of;       // [moves][MW] its entry above for each of its columns
    const int* cheap_start;   // [N + 1] entries of a column below
    const int* cheap;         // the entries above that cost at most the collect window if the column is alone in the word
    PairTables pairs;
    // the same pairs by their first column c < d, for a word at once: a row of bits for every c, the bit bit_of(d) for each
    // of its pairs
    const u32* rows;     // [N][ROW]
    const u32* filters;  // [N][8] the bits filter_of(d), so that few of the common bits of rows and words are no pairs
    const int4* about;   // [N] the entry of its first bit, the first entry of cheap_move, and the numbers of its entries whose
                         // change of the cost is at most a quarter, two quarters, ... of the collect window, 16 bits each
    // For each bit of the rows a pair and the first of its moves, then the pairs that share the bit with one of them, then
    // the other moves of the pairs, then the moves that are cheap if c is alone in the word, the cheapest first, with any
    // other column in place of d.
    const struct Entry* entries;
    const ushort4* facts;  // [N][FACTS] cost and checks of a column
    const u64* weight;   // exp(-x) for all costs x up to the collect window, in units of 2^-40
};

__device__ __forceinline__ bool has(const u32* set, int i) { return (set[i >> 5] >> (i & 31)) & 1; }

/// Entry i of a table with rows of MW, a multiple of 4.
__device__ __forceinline__ void load(const int* table, int i, int (&row)[MW]) {
#pragma unroll
    for (int k = 0; k < MW / 4; ++k) {
        const int4 x = reinterpret_cast<const int4*>(table)[i * (MW / 4) + k];
        row[4 * k] = x.x, row[4 * k + 1] = x.y, row[4 * k + 2] = x.z, row[4 * k + 3] = x.w;
    }
}

/// By one warp: visit(entry, i) for the entries of the columns column_at(i), i < count; entry -1 at the end.
template <typename C, typename V>
__device__ __forceinline__ bool each_entry(int lane, const Problem& p, int count, C column_at, V visit) {
    for (int start = 0; start < count; start += 32) {
        const int column = start + lane < count ? column_at(start + lane) : -1;
        const int begin = column >= 0 ? p.near_start[column] : 0;
        const int own = column >= 0 ? p.near_start[column + 1] - begin : 0;
        int sum = own;
        for (int o = 1; o < 32; o <<= 1) {
            const int other = __shfl_up_sync(FULL, sum, o);
            if (lane >= o) sum += other;
        }
        const int total = __shfl_sync(FULL, sum, 31), shift = begin - (sum - own);
        for (int base = 0; base < total; base += 32) {
            int at = 0;  // the first lane with sum > base + lane
            for (int o = 16; o; o >>= 1)
                if (__shfl_sync(FULL, sum, at + o - 1) <= base + lane) at += o;
            const int entry = base + lane + __shfl_sync(FULL, shift, at);
            if (!visit(base + lane < total ? entry : -1, start + at)) return false;
        }
    }
    return true;
}

/// The bits of a column d in Problem::filters and Problem::rows.
__device__ __forceinline__ u32 filter_of(int d) { return (u32)d * 0x85EBCA77u >> 24; }
__device__ __forceinline__ u32 bit_of(int d) { return (u32)d * 0x9E3779B1u >> (32 - ROW_BITS); }

// ---- table of words -----------------------------------------------------------------------------

/// Place of a key in a table with linear probing, all bits set if empty; -1 if there is no room near its
/// place. `added`: it was not there.
__device__ __forceinline__ u32 home(u32 size, u64 key) { return (u32)(key >> 7) & (size - 1); }

__device__ __forceinline__ int insert(u64* table, u32 size, u64 key, bool& added) {
    added = false;
    if (key == NONE) key = 0;
    u32 at = home(size, key);
    for (int probe = 0; probe < 256; ++probe) {
        u64 found = table[at];
        if (found == NONE) {
            found = atomicCAS(&table[at], NONE, key);
            if (found == NONE) {
                added = true;
                return (int)at;
            }
        }
        if (found == key) return (int)at;
        at = (at + 1) & (size - 1);
    }
    return -1;
}

/// The table of states of a class: an entry is the upper 56 bits of a hash and the number of the use of the table, 1 ..
/// 255. Those with another number are empty, so that the table need not be emptied for each class.
__device__ __forceinline__ u64 as_visited(u64 hash, u32 use) { return (hash & ~0xffull) | use; }

__device__ __forceinline__ bool known(const u64* visited, u64 key, u64 found) {  // found: visited[home(VISITED, key)]
    for (u32 at = home(VISITED, key);; found = visited[at = (at + 1) & (VISITED - 1)]) {
        if (found == key) return true;
        if ((found ^ key) & 0xff) return false;
    }
}

__device__ __forceinline__ void visit(u64* visited, u64 key) {
    for (u32 at = home(VISITED, key);; at = (at + 1) & (VISITED - 1)) {
        u64 found = visited[at];
        while (found != key && (found ^ key) & 0xff) {
            const u64 now = atomicCAS(&visited[at], found, key);
            if (now == found) return;
            found = now;
        }
        if (found == key) return;
    }
}

/// A word is entered under two keys: as a child before its descent, and as a lowered word.
__device__ __forceinline__ u64 child_key(u64 hash, u64 salt) { return hash ^ salt; }
__device__ __forceinline__ u64 word_key(u64 hash, u64 salt) { return (hash ^ salt) * 0x9e3779b97f4a7c15ull + 1; }

// ---- greedy descent by one warp -----------------------------------------------------------------

/// The move of largest gain, lowest index on ties, until none has a positive gain. list: gain << 32 | ~move
/// of all moves of positive gain, repeats allowed. Updates the word, its cost and its hash; false if the
/// list gets longer than `most`.
__device__ bool lower(int lane, const Problem& p, u32* bits, u64* list, int size, i64& cost, u64& hash,
                      int most = PMAX) {
    while (size > 0) {
        u64 top = 0;
        for (int i = lane; i < size; i += 32) top = max(top, list[i]);
        for (int o = 16; o; o >>= 1) top = max(top, (u64)__shfl_xor_sync(FULL, top, o));
        const int move = (int)~(u32)top;
        cost -= (i64)(top >> 32);
        hash ^= p.move_key[move];
        int flipped[MW];
        for (int k = 0; k < MW; ++k) flipped[k] = p.move_columns[MW * move + k];
        for (int k = 0; k < MW; ++k)
            if (lane == k && flipped[k] >= 0) atomicXor(&bits[flipped[k] >> 5], 1u << (flipped[k] & 31));
        __syncwarp();
        // drop the moves that meet a flipped column, then add those with a positive gain now
        int kept = 0;
        for (int start = 0; start < size; start += 32) {
            const int i = start + lane;
            u64 entry = 0;
            if (i < size) {
                entry = list[i];
                const int* columns = &p.move_columns[MW * (int)~(u32)entry];
                bool meets = false;
                for (int k = 0; k < MW; ++k)
                    for (int l = 0; l < MW; ++l) meets |= columns[k] >= 0 && columns[k] == flipped[l];
                if (meets) entry = 0;
            }
            const u32 stay = __ballot_sync(FULL, entry != 0);
            if (entry) list[kept + __popc(stay & ((1u << lane) - 1))] = entry;
            __syncwarp();
            kept += __popc(stay);
        }
        size = kept;
        const auto column_at = [&](int k) {
            int column = -1;
            for (int l = 0; l < MW; ++l)
                if (l == k) column = flipped[l];
            return column;
        };
        const bool fits = each_entry(lane, p, MW, column_at, [&](int near, int k) {
            u64 entry = 0;
            if (near >= 0) {
                int columns[MW], costs[MW], gain = 0;
                load(p.near_columns, near, columns);
                load(p.near_costs, near, costs);
                bool seen = false;  // from an earlier flipped column
                for (int q = 0; q < MW; ++q) {
                    const int c = columns[q];
                    if (c < 0) continue;
                    for (int l = 0; l < MW; ++l) seen |= l < k && c == flipped[l];
                    gain += has(bits, c) ? costs[q] : -costs[q];
                }
                if (!seen && gain > 0) entry = ((u64)gain << 32) | ~(u32)p.near_move[near];
            }
            const u32 add = __ballot_sync(FULL, entry != 0);
            const int at = size + __popc(add & ((1u << lane) - 1));
            if (entry && at < most) list[at] = entry;
            __syncwarp();
            size += __popc(add);
            return size <= most;
        });
        if (!fits) return false;
    }
    return true;
}

/// The columns of a bit mask in ascending order, by one warp. Returns their number, which may exceed `most`.
__device__ int write_support(int lane, const u32* bits, COLUMN* support, int most = CAP) {
    int length = 0;
    for (int start = 0; start < WN; start += 32) {
        const int w = start + lane;
        u32 v = w < WN ? bits[w] : 0;
        int sum = __popc(v);
        const int own = sum;
        for (int o = 1; o < 32; o <<= 1) {
            const int other = __shfl_up_sync(FULL, sum, o);
            if (lane >= o) sum += other;
        }
        for (int at = length + sum - own; v; v &= v - 1, ++at)
            if (at < most) support[at] = (COLUMN)(32 * w + __ffs(v) - 1);
        length += __shfl_sync(FULL, sum, 31);
    }
    return length;
}

// ---- recombination ------------------------------------------------------------------------------

struct Pairs {
    Problem problem;
    u64* table;      // [HASH]
    u32* first;      // [HASH] first pair that gave a child
    u32* word;       // [HASH] number of a lowered word
    COLUMN* support;  // [WORDS][CAP] store of words
    int* length;     // [WORDS]
    u32* record;     // [RECORDS][2] places of a child and of its lowered word
    u32* counters;   // next pair, words in the store, records, keys in the table; blocks that are done if number > 0,
                     // else see `queue`
    // of the shots of the call
    const i64* pairs;      // [shots + 1] pairs before each shot
    const int* parents;    // [shots + 1] parents before each shot
    const u64* salt;       // [shots]
    // of the parents
    const int* parent_word;
    const i64* parent_cost;
    const u64* parent_hash;
    const u64* parent_label;
    const u8* parent_old;  // was a parent in the last pass
    // of the words to enter
    const u64* new_hash; const int* new_shot;
    // results
    int* status;           // [shots]
    i64* out_cost; u64* out_hash; u64* out_label; int* out_shot;  // [WORDS] of the words found
    u32* out_record;       // [RECORDS][2] word and first pair of a child
    u32* out_counters;
    int shots, num_new;
    int number;  // > 0: the last block collects the children, and writes this after them for a host that polls
    // With number > 0, the blocks first copy from page-locked memory, without a call of the driver for it: `heads`
    // chunks to `target`, those after it to the store of words, and in the last one the lengths of num_new words.
    int heads, chunks;
    const uint4* staged; uint4* target;
    const uint4* staged_words; const int* staged_length;
    u32* turns;  // [2] chunks that are taken, that are done; zero between launches
    u32 begin, end;  // pairs of this launch; end 0: up to the last
    u32* queue;  // not null: what sift_pairs has left, counted from begin; kClaimed: the child is new
    u32* origin;  // [WORDS] for hand_over: the first pair of a word that is found
};

#ifndef LONG
/// Enters the words of the call: they are numbered from 0.
extern "C" __global__ void enter_words(const Pairs a) {
    const int threads = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < a.num_new; i += threads) {
        const u64 salt = a.salt[a.new_shot[i]], hash = a.new_hash[i];
        bool added;
        insert(a.table, HASH, child_key(hash, salt), added);
        const int at = insert(a.table, HASH, word_key(hash, salt), added);
        if (at >= 0) a.word[at] = i;
        else a.status[a.new_shot[i]] = kManyWords;
    }
}

/// The store gets the words of the call from where the OSD stage has left them.
extern "C" __global__ void fetch_words(const u64* address, const int* length, int count, COLUMN* support,
                                       int* lengths) {
    const int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;  // a warp per word
    if (i >= count) return;
    const COLUMN* const word = (const COLUMN*)address[i];
    const int size = min(length[i], CAP);
    COLUMN* const target = support + (size_t)i * CAP;
    for (int k = threadIdx.x % 32; k < size; k += 32) target[k] = word[k];
    if (threadIdx.x % 32 == 0) lengths[i] = length[i];
}

#endif

/// Lowers a new child, whose word is `bits`, and enters the word that it becomes. The first parent is a local minimum:
/// only moves that meet one of the `kept` columns that have changed can lower the child. list: room for `most` moves;
/// with less than PMAX, kManyMoves only means that more room is needed.
__device__ int settle(int lane, const Pairs& a, int shot, int child, u32* bits, const COLUMN* column, int kept, u64* list,
                      int most, i64 cost, u64 hash, u64 label) {
    const Problem& p = a.problem;
    int size = 0;
    const bool fits = each_entry(lane, p, kept, [&](int i) { return (int)column[i]; }, [&](int near, int) {
        u64 entry = 0;
        if (near >= 0) {
            int columns[MW], costs[MW], gain = 0;
            load(p.near_columns, near, columns);
            load(p.near_costs, near, costs);
            for (int k = 0; k < MW; ++k)
                if (columns[k] >= 0) gain += has(bits, columns[k]) ? costs[k] : -costs[k];
            if (gain > 0) entry = ((u64)gain << 32) | ~(u32)p.near_move[near];
        }
        const u32 add = __ballot_sync(FULL, entry != 0);
        const int at = size + __popc(add & ((1u << lane) - 1));
        if (entry && at < most) list[at] = entry;
        size += __popc(add);
        return size <= most;
    });
    if (!fits) return kManyMoves;
    __syncwarp();
    if (!lower(lane, p, bits, list, size, cost, hash, most)) return kManyMoves;

    int id = -1;
    if (lane == 0) {
        bool added;
        const int at = insert(a.table, HASH, word_key(hash, a.salt[shot]), added);
        const u32 record = atomicAdd(&a.counters[2], 1u);
        if (record < RECORDS) a.record[2 * record] = child, a.record[2 * record + 1] = at;  // -1: the table is full
        if (at < 0 || record >= RECORDS) id = -2;
        else {
            if (added) {
                atomicAdd(&a.counters[3], 1u);
                id = (int)atomicAdd(&a.counters[1], 1u);
                a.word[at] = id;
                if (id >= WORDS) id = -2;
            }
        }
    }
    id = __shfl_sync(FULL, id, 0);
    if (id == -2) return kManyWords;
    if (id < 0) return kReady;
    const int length = write_support(lane, bits, a.support + (size_t)id * CAP);
    if (lane == 0) {
        a.length[id] = length;
        if (a.origin) a.origin[id] = FULL;
        a.out_cost[id] = cost;
        a.out_hash[id] = hash;
        a.out_label[id] = label;
        a.out_shot[id] = shot;
    }
    return length > CAP ? kLongSupport : kReady;
}

struct WarpSpace {
    COLUMN column[DMAX];
    u16 group[DMAX];
    union {
        u16 check[M];     // smallest group met at a check
        i64 gain[DMAX];   // cost of the first parent minus that of the second in a fragment
        u32 bits[WN];
    };
    u64 list[PMAX];
};

/// The child of parents u and v by one warp: the cheaper side of every fragment, that of u on ties.
/// claimed: it is new, and in the table already.
__device__ int combine(int lane, const Pairs& a, WarpSpace& s, int shot, u32 pair, int pu, int pv, bool claimed) {
    const Problem& p = a.problem;
    const int wu = a.parent_word[pu], wv = a.parent_word[pv];
    const COLUMN* su = a.support + (size_t)wu * CAP;
    const COLUMN* sv = a.support + (size_t)wv * CAP;
    const int lu = a.length[wu], lv = a.length[wv];
    // the columns of only one parent, those of u first
    int count = 0, of_u = 0;
    for (int side = 0; side < 2; ++side) {
        const COLUMN *mine = side ? sv : su, *other = side ? su : sv;
        const int size = side ? lv : lu, others = side ? lu : lv;
        for (int start = 0; start < size; start += 32) {
            const int i = start + lane;
            int column = -1;
            if (i < size) {
                column = mine[i];
                int low = 0, high = others;
                while (low < high) {
                    const int middle = (low + high) / 2;
                    if (other[middle] < column) low = middle + 1;
                    else high = middle;
                }
                if (low < others && other[low] == column) column = -1;
            }
            const u32 all = __ballot_sync(FULL, column >= 0);
            const int at = count + __popc(all & ((1u << lane) - 1));
            if (column >= 0 && at < DMAX) s.column[at] = (COLUMN)column;
            count += __popc(all);
        }
        if (side == 0) of_u = count;
    }
    if (count > DMAX) return kLongDifference;
    __syncwarp();
    // fragments: the smallest index is passed through shared checks until nothing changes. The writes
    // race, but a value only decreases, and a round without any wish to write has nothing left to pass.
    for (int i = lane; i < count; i += 32) {
        s.group[i] = (u16)i;
        const short* checks = &p.checks[DC * s.column[i]];
        for (int d = 0; d < DC; ++d)
            if (checks[d] >= 0) s.check[checks[d]] = 0xffff;
    }
    __syncwarp();
    for (bool changed = true; changed;) {
        changed = false;
        for (int start = 0; start < count; start += 32) {
            const int i = start + lane;
            if (i < count) {
                const short* checks = &p.checks[DC * s.column[i]];
                const u16 old = s.group[i];
                u16 group = s.group[old] < old ? s.group[old] : old;
                for (int d = 0; d < DC; ++d)
                    if (checks[d] >= 0 && s.check[checks[d]] < group) group = s.check[checks[d]];
                if (group < old) {
                    s.group[i] = group;
                    changed = true;
                }
                for (int d = 0; d < DC; ++d)
                    if (checks[d] >= 0 && s.check[checks[d]] > group) {
                        s.check[checks[d]] = group;
                        changed = true;
                    }
            }
            __syncwarp();
        }
        changed = __any_sync(FULL, changed);
    }
    for (int i = lane; i < count; i += 32) s.gain[i] = 0;
    __syncwarp();
    for (int i = lane; i < count; i += 32) {
        const i64 cost = p.cost[s.column[i]];
        atomicAdd((u64*)&s.gain[s.group[i]], (u64)(i < of_u ? cost : -cost));
    }
    __syncwarp();
    // keep the columns of the fragments that change to v
    int kept = 0;
    bool stays = false;
    i64 cost = 0;
    u64 hash = 0, label = 0;
    for (int start = 0; start < count; start += 32) {
        const int i = start + lane;
        bool take = false;
        int column = 0;
        if (i < count) {
            column = s.column[i];
            take = s.gain[s.group[i]] > 0;
            stays |= !take;
            if (take) {
                cost += i < of_u ? -(i64)p.cost[column] : (i64)p.cost[column];
                hash ^= p.key[column];
                label ^= p.label[column];
            }
        }
        const u32 all = __ballot_sync(FULL, take);
        if (take) s.column[kept + __popc(all & ((1u << lane) - 1))] = (COLUMN)column;
        __syncwarp();
        kept += __popc(all);
    }
    if (kept == 0 || !__any_sync(FULL, stays)) return kReady;
    for (int o = 16; o; o >>= 1) {
        cost += __shfl_xor_sync(FULL, cost, o);
        hash ^= __shfl_xor_sync(FULL, hash, o);
        label ^= __shfl_xor_sync(FULL, label, o);
    }
    cost += a.parent_cost[pu];
    hash ^= a.parent_hash[pu];
    label ^= a.parent_label[pu];

    int child = -1, is_new = 0;
    if (lane == 0) {
        bool added;
        child = insert(a.table, HASH, child_key(hash, a.salt[shot]), added);
        if (child >= 0) atomicMin(&a.first[child], pair);
        is_new = added || claimed;
        if (added) atomicAdd(&a.counters[3], 1u);
    }
    child = __shfl_sync(FULL, child, 0);
    if (child < 0) return kManyWords;
    if (!__shfl_sync(FULL, is_new, 0)) return kReady;

    // the first parent is a local minimum: only moves that meet a changed column can lower the child
    for (int w = lane; w < WN; w += 32) s.bits[w] = 0;
    __syncwarp();
    for (int i = lane; i < lu; i += 32) atomicXor(&s.bits[su[i] >> 5], 1u << (su[i] & 31));
    for (int i = lane; i < kept; i += 32) atomicXor(&s.bits[s.column[i] >> 5], 1u << (s.column[i] & 31));
    __syncwarp();
    return settle(lane, a, shot, child, s.bits, s.column, kept, s.list, PMAX, cost, hash, label);
}

template <typename T>
__device__ __forceinline__ T fresh(const T& x) {  // as other blocks and atomics have left it
    return *(const volatile T*)&x;
}

/// After all pairs: which word every child became, and the first pair that gave the child.
__device__ __forceinline__ void collect(const Pairs& a, u32 me, u32 threads) {
    if (me == 0)
        for (int i = 0; i < (a.number > 0 ? 4 : 5); ++i) a.out_counters[i] = fresh(a.counters[i]);
    const u32 records = min(fresh(a.counters[2]), (u32)RECORDS);
    for (u32 i = me; i < records; i += threads) {
        const int at = fresh(a.record[2 * i + 1]);
        a.out_record[2 * i] = at < 0 ? FULL : fresh(a.word[at]);
        a.out_record[2 * i + 1] = fresh(a.first[fresh(a.record[2 * i])]);
    }
}

#define PART 4  // of 16 bytes, that a thread copies at a time

/// Whoever comes first copies; the others wait for that only.
__device__ __forceinline__ void copy_in(const Pairs& a, int& mine) {
    const int me = threadIdx.x, threads = blockDim.x;
    for (;;) {
        __syncthreads();
        if (me == 0) mine = atomicAdd(&a.turns[0], 1u);
        __syncthreads();
        const int chunk = mine;
        if (chunk >= a.chunks) break;
        if (chunk == a.chunks - 1) {
            for (int i = me; i < a.num_new; i += threads) a.length[i] = a.staged_length[i];
        } else {
            const bool head = chunk < a.heads;
            const size_t from = (size_t)(head ? chunk : chunk - a.heads) * (PART * threads) + me;
            const uint4* source = (head ? a.staged : a.staged_words) + from;
            uint4* target = (head ? a.target : (uint4*)a.support) + from;
            uint4 part[PART];
#pragma unroll
            for (int k = 0; k < PART; ++k) part[k] = source[k * threads];
#pragma unroll
            for (int k = 0; k < PART; ++k) target[k * threads] = part[k];
        }
        __threadfence();
        __syncthreads();
        if (me == 0) atomicAdd(&a.turns[1], 1u);
    }
    if (me == 0)
        while (fresh(a.turns[1]) < (u32)a.chunks) {}
    __threadfence();
    __syncthreads();
}

#ifndef LONG
constexpr u32 kClaimed = 1u << 31;  // of an entry of the queue
enum { kTurn = 5, kQueued = 6 };     // counters: the next entry of the queue, their number

/// The last shot >= low with pairs[shot] <= pair.
__device__ __forceinline__ int shot_of(const Pairs& a, i64 pair, int low) {
    int high = a.shots;
    while (high - low > 1) {
        const int middle = (low + high) / 2;
        if (a.pairs[middle] <= pair) low = middle;
        else high = middle;
    }
    return low;
}

/// Pair number `rest` of (0, 1), (0, 2), ..., (1, 2), ... of the parents of a shot.
__device__ __forceinline__ void pair_of(i64 rest, i64 parents, i64& u, i64& v) {
    const double b = 2.0 * parents - 1;
    u = (i64)((b - sqrt(b * b - 8.0 * rest)) / 2);
    while (u > 0 && u * (2 * parents - u - 1) / 2 > rest) --u;
    while ((u + 1) * (2 * parents - u - 2) / 2 <= rest) ++u;
    v = rest - u * (2 * parents - u - 1) / 2 + u + 1;
}

/// Each warp takes the next pair until none is left.
extern "C" __global__ void combine_pairs(const Pairs a) {
    __shared__ WarpSpace space[WARPS];
    __shared__ int last;
    if (a.number > 0) copy_in(a, last);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const u32 end = a.queue ? fresh(a.counters[kQueued]) : a.end ? a.end : (u32)a.pairs[a.shots];
    for (;;) {
        u32 pair = 0;
        if (lane == 0) pair = a.queue ? atomicAdd(&a.counters[kTurn], 1u) : a.begin + atomicAdd(&a.counters[0], 1u);
        pair = __shfl_sync(FULL, pair, 0);
        if (pair >= end) break;
        bool claimed = false;
        if (a.queue) pair = a.queue[pair], claimed = pair & kClaimed, pair = a.begin + (pair & ~kClaimed);
        const int shot = shot_of(a, pair, 0);
        i64 u, v;
        pair_of(pair - a.pairs[shot], a.parents[shot + 1] - a.parents[shot], u, v);
        const int pu = a.parents[shot] + (int)u, pv = a.parents[shot] + (int)v;
        if (a.parent_old[pu] && a.parent_old[pv]) continue;  // done in the last pass
        const int status = combine(lane, a, space[warp], shot, (u32)(u << 16 | v), pu, pv, claimed);
        if (status != kReady && lane == 0) a.status[shot] = status;
    }
    if (a.number <= 0) return;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&a.counters[4], 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    collect(a, threadIdx.x, blockDim.x);
    if (threadIdx.x < 2) a.turns[threadIdx.x] = 0;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) a.out_counters[4] = a.number;
}

#ifdef SIFT
#define AT_A_TIME 16                          // most pairs that a warp takes
#define BESIDE (int)(16 / sizeof(COLUMN))     // columns that a thread loads together
#define CHUNKS ((SIFT + 31) / 32)

/// A pair that a warp has taken. first_length 0: nothing to do.
struct Taken {
    int shot, first, second, first_word, second_word, first_length, second_length;
    u32 pair;
};

/// What a warp needs to find the child of a pair.
struct Sieve {
    Taken taken[AT_A_TIME];
    union {
        COLUMN own[CAP];  // the first parent
        u64 list[CAP * sizeof(COLUMN) / 8];
    };
    COLUMN column[SIFT];  // of only one parent, those of the second first
    u8 group[SIFT];
    union {
        u8 check[M];     // smallest group met at a check
        int gain[SIFT];  // cost of the first parent minus that of the second in a fragment
        u32 bits[WN];
    };
};

/// The same as combine() with little shared memory, so that a processor holds many warps. Pairs with more than SIFT columns
/// of only one parent go to the queue, as do children that more moves lower than there is room for.
extern "C" __global__ void sift_pairs(const Pairs a) {
    __shared__ Sieve s;
    static_assert(SIFT <= 255, "a group is a byte");  // and the sum of so many costs an int
    const int lane = threadIdx.x;
    const Problem& p = a.problem;
    const u32 end = a.end ? a.end : (u32)a.pairs[a.shots];
    const u32 batch = min(max((end - a.begin) / (4 * gridDim.x), 1u), (u32)AT_A_TIME);
    int held = -1;
    for (;;) {
        u32 begin = 0;
        if (lane == 0) begin = a.begin + atomicAdd(&a.counters[0], batch);
        begin = __shfl_sync(FULL, begin, 0);
        if (begin >= end) break;
        const int number = (int)min(batch, end - begin);
        if (lane < number) {
            Taken x = {};
            const u32 pair = begin + lane;
            x.shot = shot_of(a, pair, 0);
            const int first = a.parents[x.shot], parents = a.parents[x.shot + 1] - first;
            i64 u, v;
            pair_of(pair - a.pairs[x.shot], parents, u, v);
            x.first = first + (int)u, x.second = first + (int)v, x.pair = (u32)(u << 16 | v);
            const bool done = a.parent_old[x.first] && a.parent_old[x.second];  // in the last pass
            x.first_word = a.parent_word[x.first], x.second_word = a.parent_word[x.second];
            x.first_length = min(a.length[x.first_word], CAP), x.second_length = min(a.length[x.second_word], CAP);
            if (done) x.first_length = 0;
            s.taken[lane] = x;
        }
        __syncwarp();
        for (int k = 0; k < number; ++k) {
            const Taken x = s.taken[k];
            const int lu = x.first_length, lv = x.second_length;
            if (!lu) continue;
            const uint4* const second = (const uint4*)(a.support + (size_t)x.second_word * CAP);
            uint4 ahead = {0, 0, 0, 0};
            if (BESIDE * lane < lv) ahead = second[lane];
            if (held != x.first_word) {
                const uint4* const row = (const uint4*)(a.support + (size_t)x.first_word * CAP);
                held = x.first_word;
                for (int i = lane; i * BESIDE < lu; i += 32) ((uint4*)s.own)[i] = row[i];
            }
            // the columns of only one parent
            for (int w = lane; w < WN; w += 32) s.bits[w] = 0;
            __syncwarp();
            for (int i = lane; i < lu; i += 32) atomicOr(&s.bits[s.own[i] >> 5], 1u << (s.own[i] & 31));
            __syncwarp();
            int count = 0;
            const auto append = [&](bool is, COLUMN column) {
                const u32 all = __ballot_sync(FULL, is);
                const int at = count + __popc(all & ((1u << lane) - 1));
                if (is && at < SIFT) s.column[at] = column;
                count += __popc(all);
            };
            for (int start = 0; start < lv; start += 32 * BESIDE) {
                const int from = start + BESIDE * lane;
                uint4 part = ahead;
                if (start) part = from < lv ? second[from / BESIDE] : uint4{0, 0, 0, 0};
                const u32 words[4] = {part.x, part.y, part.z, part.w};
                u32 mine[BESIDE], before[BESIDE];
#pragma unroll
                for (int n = 0; n < BESIDE; ++n) {
                    mine[n] = (COLUMN)(words[n * 4 / BESIDE] >> (n % (BESIDE / 4) * 16)), before[n] = FULL;
                    if (from + n < lv) before[n] = atomicXor(&s.bits[mine[n] >> 5], 1u << (mine[n] & 31));
                }
#pragma unroll
                for (int n = 0; n < BESIDE; ++n) append(!(before[n] >> (mine[n] & 31) & 1), (COLUMN)mine[n]);
            }
            const int of_v = count;
            __syncwarp();
            for (int start = 0; start < lu; start += 32) {
                const int i = start + lane, column = i < lu ? s.own[i] : 0;
                append(i < lu && has(s.bits, column), (COLUMN)column);
            }
            __syncwarp();
            const auto leave = [&](u32 what) {
                if (lane == 0) a.queue[atomicAdd(&a.counters[kQueued], 1u)] = what | (begin + k - a.begin);
            };
            if (count > SIFT) {
                leave(0);
                continue;
            }

            // fragments, as in combine()
            const int own = count > lane ? (count - lane + 31) / 32 : 0;  // of this thread
            const int chunks = (count + 31) / 32;
            short checks[CHUNKS][4 * FACTS];
            int cost[CHUNKS];
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                if (c >= own) break;
                const uint4* const facts = reinterpret_cast<const uint4*>(p.facts + (size_t)FACTS * s.column[32 * c + lane]);
#pragma unroll
                for (int q = 0; q < FACTS / 2; ++q) {
                    const uint4 x = facts[q];
                    const u32 words[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
                    for (int w = 0; w < 4; ++w)
                        checks[c][8 * q + 2 * w] = (short)words[w], checks[c][8 * q + 2 * w + 1] = (short)(words[w] >> 16);
                    if (q == 0) cost[c] = (int)x.x;
                }
            }
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                if (c >= own) break;
                s.group[32 * c + lane] = (u8)(32 * c + lane);
#pragma unroll
                for (int d = 0; d < DC; ++d)
                    if (checks[c][d + 2] >= 0) s.check[checks[c][d + 2]] = (u8)(32 * c + lane);
            }
            __syncwarp();
            for (bool changed = true; changed;) {
                changed = false;
#pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    if (c >= chunks) break;
                    if (c < own) {
                        const int i = 32 * c + lane;
                        u32 met[DC];
                        const u32 old = fresh(s.group[i]);
#pragma unroll
                        for (int d = 0; d < DC; ++d) met[d] = checks[c][d + 2] >= 0 ? fresh(s.check[checks[c][d + 2]]) : 0u;
                        u32 group = min((u32)fresh(s.group[old]), old);
#pragma unroll
                        for (int d = 0; d < DC; ++d)
                            if (checks[c][d + 2] >= 0) group = min(group, met[d]);
                        if (group < old) s.group[old] = s.group[i] = (u8)group, changed = true;
#pragma unroll
                        for (int d = 0; d < DC; ++d)
                            if (met[d] > group) s.check[checks[c][d + 2]] = (u8)group, changed = true;
                    }
                    __syncwarp();
                }
                changed = __any_sync(FULL, changed);
            }
            for (int i = lane; i < count; i += 32) s.gain[i] = 0;
            __syncwarp();
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                if (c >= own) break;
                const int i = 32 * c + lane;
                atomicAdd(&s.gain[s.group[i]], i < of_v ? -cost[c] : cost[c]);
            }
            __syncwarp();
            u32 taken = 0;  // a bit per chunk
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                if (c >= own) break;
                taken |= (u32)(s.gain[s.group[32 * c + lane]] > 0) << c;
            }
            if (!__any_sync(FULL, taken) || __all_sync(FULL, taken == (1u << own) - 1)) continue;
            u64 hash = 0;
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c)
                if (taken >> c & 1) hash ^= p.key[s.column[32 * c + lane]];
            for (int o = 16; o; o >>= 1) hash ^= __shfl_xor_sync(FULL, hash, o);
            hash ^= a.parent_hash[x.first];
            int child = -1;  // if it is new
            if (lane == 0) {
                bool added;
                child = insert(a.table, HASH, child_key(hash, a.salt[x.shot]), added);
                if (child < 0) a.status[x.shot] = kManyWords;
                else atomicMin(&a.first[child], x.pair);
                if (added) atomicAdd(&a.counters[3], 1u);
                else child = -1;
            }
            child = __shfl_sync(FULL, child, 0);
            if (child < 0) continue;

            // the columns that change, and the word
            i64 change = 0;
            u64 label = 0;
            int kept = 0;
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                if (c >= chunks) break;
                const bool take = taken >> c & 1;
                const int i = 32 * c + lane, column = take ? s.column[i] : 0;
                if (take) change += i < of_v ? cost[c] : -cost[c], label ^= p.label[column];
                const u32 all = __ballot_sync(FULL, take);
                if (take) s.column[kept + __popc(all & ((1u << lane) - 1))] = (COLUMN)column;
                __syncwarp();
                kept += __popc(all);
            }
            for (int o = 16; o; o >>= 1) change += __shfl_xor_sync(FULL, change, o), label ^= __shfl_xor_sync(FULL, label, o);
            for (int w = lane; w < WN; w += 32) s.bits[w] = 0;
            __syncwarp();
            for (int i = lane; i < lu; i += 32) atomicXor(&s.bits[s.own[i] >> 5], 1u << (s.own[i] & 31));
            for (int i = lane; i < kept; i += 32) atomicXor(&s.bits[s.column[i] >> 5], 1u << (s.column[i] & 31));
            __syncwarp();
            held = -1;
            const int status = settle(lane, a, x.shot, child, s.bits, s.column, kept, s.list, sizeof(s.list) / 8,
                                      a.parent_cost[x.first] + change, hash, a.parent_label[x.first] ^ label);
            if (status == kManyMoves) leave(kClaimed);
            else if (status != kReady && lane == 0) a.status[x.shot] = status;
            __syncwarp();
        }
    }
}
#endif

/// After all pairs: the first pair of every word that they have found.
extern "C" __global__ void find_origins(const Pairs a) {
    const u32 me = blockIdx.x * blockDim.x + threadIdx.x, records = min(a.counters[2], (u32)RECORDS);
    for (u32 i = me; i < records; i += gridDim.x * blockDim.x) {
        const int at = a.record[2 * i + 1];
        const u32 word = at < 0 ? FULL : a.word[at];
        if (word < WORDS) atomicMin(&a.origin[word], a.first[a.record[2 * i]]);  // else there was no room for it
    }
}

/// The words from `before` on, for the host: page-locked memory is slow for single values.
extern "C" __global__ void hand_over(const Pairs a, i64* cost, u64* hash, u64* label, int* shot, u32 before) {
    const u32 me = blockIdx.x * blockDim.x + threadIdx.x, threads = gridDim.x * blockDim.x;
    if (me < 5) a.out_counters[me] = a.counters[me];
    const u32 words = min(a.counters[1], (u32)WORDS);
    const auto copy = [&](auto* to, const auto* from) {
        for (u32 i = before + me; i < words; i += threads) to[i] = from[i];
    };
    copy(cost, a.out_cost);
    copy(hash, a.out_hash);
    copy(label, a.out_label);
    copy(shot, a.out_shot);
    copy(a.out_record, a.origin);
}

#endif

// ---- local entropy ------------------------------------------------------------------------------

__device__ __forceinline__ u64 exact_weight(i64 x) { return (u64)llrint(exp(-(double)x / 1048576.0) * 1099511627776.0); }

__device__ __forceinline__ u64 weight_of(const Problem& p, i64 x) {
#if WEIGHTS
    return p.weight[x];
#else
    return exact_weight(x);
#endif
}

#ifndef LONG
extern "C" __global__ void fill_weights(u64* weight, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) weight[i] = exact_weight(i);
}

#endif

struct Header {
    i64 minimum;
    int size, expanded, slots, best, status, empty;
};

struct alignas(16) State {
    u64 hash;
    int from;  // slot of the state it came from; ~slot: stored itself
    int move;
};

/// The memory of a class. All in one piece, as a class uses little of it. (_room in estimator.py)
struct Room {
    u64 visited[VISITED];  // the states: see as_visited
    i64 cost[STATES];
    i64 open[STATES];      // the cost until the state is expanded, then INFINITE
    State state[STATES];
    Header header;
    u32 use;               // of `visited`
    int seeds;             // the first slots: words of the store
    int word[SEEDS];       // their numbers
    int length[SLOTS];     // of the expanded states and those found by a descent
    COLUMN stored[SLOTS][ROOM_CAP];
};

__device__ __forceinline__ State load(const State& x) {
    const uint4 v = *reinterpret_cast<const uint4*>(&x);
    return {(u64)v.y << 32 | v.x, (int)v.z, (int)v.w};
}

__device__ __forceinline__ void store(State& x, u64 hash, int from, int move) {
    *reinterpret_cast<uint4*>(&x) = make_uint4((u32)hash, (u32)(hash >> 32), (u32)from, (u32)move);
}

struct Valleys {
    Problem problem;
    const COLUMN* support;  // [WORDS][CAP] store of words
    const int* length;
    struct Room* rooms;  // of each class
    const int* num_seeds;
    const int* seed_word;  // [SEEDS]
    const i64* seed_cost;
    const u64* seed_hash;
    // of each block
    const int* task; const u8* reset;
    // results of each class
    Header* out; double* out_sum; int* out_length; COLUMN* out_support;
    i64 expand_window, collect_window;
    int max_expansions, max_states, num_words;
};

#ifndef LONG
#define PLACES (CAP + MW)
#define AT_ONCE 4  // entries that a thread loads together
#define FOUND 512  // (also in estimator.py) most new states of a step that expands several

/// A state that is expanded.
struct Opened {
    i64 cost;
    u64 hash;
    int state, origin, move, slot;  // slot: of its columns
    int word;                       // the same if it is a seed, else -1
    int base, length;               // its columns are s.current[base .. base + length)
    int changed[MW];                // by the move
    int entries, found;             // the first of its entries, of its new states
};

struct Search {
    u32 bits[AHEAD][WN];
    COLUMN current[PLACES];   // the columns of the states, one after the other, each with room for MW more
    int begin[PLACES];        // the entries of each column
    int first[PLACES + 1];    // those of the columns before it
    u64 list[PMAX];
    u32 marked[TRIES / 32];  // new states, a bit per entry
    u32 rank[TRIES / 32];    // those before each word
    u64 found[FOUND];        // their hashes
    u32 earliest[2 * FOUND];  // the first of them with some bits of the hash
    u32 fresh[FOUND / 32];    // those that no state before finds
    Opened opened[AHEAD + 1];
    u64 next[AHEAD];
    i64 low[AHEAD];  // the lowest cost found from each state
    int place[AHEAD][MW];
    int limit[AHEAD];  // the largest change of the cost
    int cheap[PLACES + 1];  // entries of `cheap` for the columns before a place
    int hits;
    u64 best, sum;
    u32 sums[NT / 32];
    int best_move, count, overflow, descended, cut;
    i64 cost;
};

/// s.begin, s.first and s.cheap of the places from .. to, by the block; has_column(i): whether there is a column.
template <typename F>
__device__ int find_entries(const Problem& p, Search& s, int from, int to, F has_column) {
    const int thread = threadIdx.x, lane = thread & 31;
    for (int i = from + thread; i < to; i += NT) {
        const int column = has_column(i) ? s.current[i] : -1, begin = column >= 0 ? p.near_start[column] : 0;
        s.begin[i] = begin;
        s.first[i + 1] = column >= 0 ? p.near_start[column + 1] - begin : 0;
        s.cheap[i + 1] = column >= 0 ? p.cheap_start[column + 1] - p.cheap_start[column] : 0;
    }
    __syncthreads();
    if (thread < 32) {
        if (lane == 0) s.first[from] = s.cheap[from] = 0;
        int before = 0, cheap_before = 0;
        for (int start = from; start < to; start += 32) {
            const int i = start + lane;
            int sum = i < to ? s.first[i + 1] : 0, cheap = i < to ? s.cheap[i + 1] : 0;
            for (int o = 1; o < 32; o <<= 1) {
                const int other = __shfl_up_sync(FULL, sum, o), others = __shfl_up_sync(FULL, cheap, o);
                if (lane >= o) sum += other, cheap += others;
            }
            if (i < to) s.first[i + 1] = before + sum, s.cheap[i + 1] = cheap_before + cheap;
            before += __shfl_sync(FULL, sum, 31), cheap_before += __shfl_sync(FULL, cheap, 31);
        }
    }
    __syncthreads();
    return s.first[to];
}

/// The place from .. to - 1 of entry i: the last one with first <= i.
__device__ __forceinline__ int place_of(const int* first, int from, int to, int i) {
    int low = from, high = to;
    while (high - low > 1) {
        const int middle = (low + high) / 2;
        if (first[middle] <= i) low = middle;
        else high = middle;
    }
    return low;
}

/// Local entropy of one class by one block: best-first search by moves from its seeds.
///
/// A step expands up to AHEAD states, the cheapest open ones, at once. Those after the first are only a guess:
/// they count up to the first one that is not the cheapest any more after the states before it. What a
/// state finds that one before it has found is not new. So the result is that of one state after the other.
extern "C" __global__ void __launch_bounds__(NT) explore(const Valleys a) {
    __shared__ Search s;
    static_assert(sizeof(Search) <= 49152, "more shared memory than a block can have");
    const int thread = threadIdx.x, warp = thread >> 5, lane = thread & 31;
    const Problem& p = a.problem;
    const size_t c = a.task[blockIdx.x];
    Room& room = a.rooms[c];
    u64* visited = room.visited;
    i64 *cost = room.cost, *open = room.open;
    u32 use = room.use;
    Header h;
    h.status = kReady;
    if (a.reset[blockIdx.x]) {
        if (use >= 255)
            for (int i = thread; i < VISITED; i += NT) visited[i] = 0;
        use = use >= 255 ? 1 : use + 1;
        const int seeds = a.num_seeds[c];
        __syncthreads();
        if (thread == 0) room.seeds = seeds, room.use = use;
        for (int i = thread; i < seeds; i += NT) {
            const int word = room.word[i] = a.seed_word[c * SEEDS + i];
            const u64 hash = a.seed_hash[c * SEEDS + i];
            room.length[i] = a.length[word];
            visit(visited, as_visited(hash, use));
            cost[i] = open[i] = a.seed_cost[c * SEEDS + i];
            store(room.state[i], hash, ~i, -1);
        }
        __syncthreads();
        h.minimum = a.seed_cost[c * SEEDS];
        h.size = h.slots = seeds;
        h.expanded = h.best = 0;
    } else {
        h = room.header;
    }
    h.empty = 0;
    for (int k = 0; k < AHEAD; ++k)
        for (int w = thread; w < WN; w += NT) s.bits[k][w] = 0;
    __syncthreads();

    while (h.expanded < a.max_expansions && h.size < a.max_states && h.status == kReady) {
        // the cheapest open states, the first one on ties; a thread knows two of its own
        u64 mine = NONE, second = NONE;
        bool more = false;
        for (int i = thread; i < h.size; i += NT) {
            const i64 value = open[i];
            if (value == INFINITE) continue;
            const u64 key = (u64)value << STATE_BITS | i;
            more |= second != NONE;
            if (key < mine) second = mine, mine = key;
            else if (key < second) second = key;
        }
        if (thread < AHEAD) {
            s.next[thread] = NONE;
            s.low[thread] = INFINITE;
        }
        if (thread == 0) s.best = NONE, s.overflow = 0, s.cut = 0;
        __syncthreads();
        int states = 0;
        const int most = min(AHEAD, a.max_expansions - h.expanded);
        while (states < most) {
            u64 next = mine;
            for (int o = 16; o; o >>= 1) next = min(next, (u64)__shfl_xor_sync(FULL, next, o));
            if (lane == 0 && next != NONE) atomicMin(&s.next[states], next);
            __syncthreads();
            next = s.next[states];
            const bool cut = s.cut;
            if (cut || next == NONE || (i64)(next >> STATE_BITS) > h.minimum + a.expand_window) break;
            __syncthreads();
            ++states;
            if (next == mine) {
                mine = second, second = NONE;
                if (mine == NONE && more) s.cut = 1;  // it does not know its next one
            }
        }
        if (states == 0) {
            h.empty = 1;
            break;
        }
        __syncthreads();

        // their columns: those of the state it came from without the ones that the move removed, in the same
        // order, then the ones that the move added
        if (thread < states) {
            Opened& o = s.opened[thread];
            const int state = (int)(s.next[thread] & ((1u << STATE_BITS) - 1));
            o.state = state;
            o.cost = (i64)(s.next[thread] >> STATE_BITS);
            const State x = load(room.state[state]);
            const int origin = x.from;
            o.hash = x.hash;
            o.move = x.move;
            o.origin = origin;
            o.slot = origin < 0 ? ~origin : origin;
            o.word = o.slot < room.seeds ? room.word[o.slot] : -1;
            o.length = room.length[o.slot];
            int changed[MW];
            if (origin >= 0) load(p.move_columns, o.move, changed);
            for (int q = 0; q < MW; ++q) {
                o.changed[q] = origin >= 0 ? changed[q] : -1;
                s.place[thread][q] = PLACES;
            }
        }
        __syncthreads();
        int source[AHEAD], length[AHEAD], base[AHEAD + 1];  // slot, columns, place of the first one
        const COLUMN* rows[AHEAD];
        base[0] = 0;
        for (int k = 0, slots = h.slots; k < states; ++k) {
            const Opened& o = s.opened[k];
            rows[k] = o.word >= 0 ? a.support + (size_t)o.word * CAP : room.stored[o.slot];
            source[k] = o.slot, length[k] = o.length;
            base[k + 1] = base[k] + length[k] + MW;
            slots += o.origin >= 0;
            if (k > 0 && (base[k + 1] > PLACES || slots > SLOTS)) states = k;  // no room for this one
        }
        const auto state_of_place = [&](int i) {
            int k = 0;
            for (int q = 1; q < states; ++q) k += i >= base[q];
            return k;
        };
        COLUMN column[(PLACES + NT - 1) / NT];
        for (int i = thread, n = 0; i < base[states]; i += NT, ++n) {
            const int k = state_of_place(i);
            if (i - base[k] < length[k]) column[n] = rows[k][i - base[k]];
        }
        for (int i = thread, n = 0; i < base[states]; i += NT, ++n) {
            const int k = state_of_place(i);
            if (i - base[k] >= length[k]) continue;
            for (int q = 0; q < MW; ++q)
                if (s.opened[k].changed[q] == column[n]) s.place[k][q] = i;
        }
        __syncthreads();
        for (int i = thread, n = 0; i < base[states]; i += NT, ++n) {
            const int k = state_of_place(i);
            if (i - base[k] >= length[k]) continue;
            int before = 0;
            bool stays = true;
            for (int q = 0; q < MW; ++q) {
                const int place = s.place[k][q];
                before += place < i;
                stays &= place != i;
            }
            if (stays) s.current[i - before] = column[n];
        }
        int slots = h.slots;
        for (int k = 0; k < states; ++k) {
            if (s.opened[k].origin < 0) continue;
            for (int q = 0; q < MW; ++q) length[k] -= s.place[k][q] < PLACES;
            for (int q = 0; q < MW; ++q) {
                const int added = s.opened[k].changed[q];
                if (added < 0 || s.place[k][q] < PLACES) continue;
                if (thread == 0) s.current[base[k] + length[k]] = (COLUMN)added;
                ++length[k];
            }
            source[k] = slots++;
        }
        if (length[0] > CAP || source[0] >= SLOTS) {
            h.status = length[0] > CAP ? kLongSupport : kManyStates;
            break;
        }
        for (int k = 1; k < states; ++k)
            if (length[k] > CAP) states = k;
        __syncthreads();
        for (int i = thread; i < base[states]; i += NT) {
            const int k = state_of_place(i), own = s.current[i];
            if (i - base[k] >= length[k]) continue;
            atomicOr(&s.bits[k][own >> 5], 1u << (own & 31));
            // for later, if it counts
            if (s.opened[k].origin >= 0) room.stored[source[k]][i - base[k]] = (COLUMN)own;
        }
        if (thread < states) {
            s.opened[thread].length = length[thread];
            s.opened[thread].base = base[thread];
            room.length[source[thread]] = length[thread];
        }
        const int marked = states;  // whose bits are to be cleared
        int entries = find_entries(p, s, 0, base[states], [&](int i) {
            const int k = state_of_place(i);
            return i - base[k] < length[k];
        });
        while (states > 1 && entries > TRIES) entries = s.first[base[--states]];

        // all neighbours, in the order of (state, column, move), each from the first of its columns in the word:
        // first mark the new ones, which are few, without waiting for each other
        const i64 highest = h.minimum + a.collect_window;
        i64 next_cost;
        u64 next_hash;
        int near, from_state;
        const auto look = [&](int i) {  // whether the move of entry i counts
            const int at = place_of(s.first, 0, base[states], i), own = s.current[at], k = state_of_place(at);
            near = s.begin[at] + i - s.first[at];
            from_state = k;
            int col[MW], w[MW], change = 0, first = -1;
            load(p.near_columns, near, col);
            load(p.near_costs, near, w);
            next_hash = s.opened[k].hash ^ p.near_key[near];
            for (int q = 0; q < MW; ++q) {
                if (col[q] < 0) continue;
                const bool in = has(s.bits[k], col[q]);
                if (in && first < 0) first = col[q];
                change += in ? -w[q] : w[q];
            }
            next_cost = s.opened[k].cost + change;
            return first == own && next_cost <= highest;
        };
        const auto enter = [&](int at) {
            visit(visited, as_visited(next_hash, use));
            cost[at] = open[at] = next_cost;
            store(room.state[at], next_hash, source[from_state], p.near_move[near]);
        };
        int valid = 1;  // states that count
        if (thread < states)
            s.limit[thread] = (int)max(min(highest - s.opened[thread].cost, 0x7fffffffll), -0x7fffffffll);
        for (int start = 0; start < entries; start += TRIES) {
            const int tries = min(entries - start, TRIES), words = (tries + 31) / 32;
            for (int w = thread; w < words; w += NT) s.marked[w] = 0;
            __syncthreads();
            // The moves that count meet the word in two columns at least, or in one and cost little. If there are more
            // pairs of columns than neighbours, all of these are tried.
            int before[AHEAD + 1], cheap = s.cheap[base[states]];
            before[0] = 0;
            for (int k = 0; k < states; ++k) before[k + 1] = before[k] + length[k] * (length[k] - 1) / 2;
            bool by_pairs = before[states] + cheap < entries;
            const auto mark = [&](bool counts, int entry, u64 key) {
                key = as_visited(key, use);
                if (counts && !known(visited, key, visited[home(VISITED, key)]))
                    atomicOr(&s.marked[(entry - start) >> 5], 1u << ((entry - start) & 31));
            };
            if (by_pairs) {
                if (thread == 0) s.hits = 0;
                __syncthreads();
                for (int from_pair = thread; from_pair < before[states]; from_pair += AT_ONCE * NT) {
                    int one[AT_ONCE], two[AT_ONCE];  // places
                    int4 slot[AT_ONCE];
#pragma unroll
                    for (int n = 0; n < AT_ONCE; ++n) {
                        const int pair = from_pair + n * NT;
                        one[n] = -1;
                        if (pair >= before[states]) continue;
                        int k = 0;
                        for (int q = 1; q < states; ++q) k += pair >= before[q];
                        // number i and the one `apart` places further on, in a circle
                        const int rest = pair - before[k], i = rest % length[k], other = i + rest / length[k] + 1;
                        one[n] = base[k] + i, two[n] = base[k] + (other < length[k] ? other : other - length[k]);
                        slot[n] = p.pairs.slots[slot_of_pair(s.current[one[n]], s.current[two[n]])];
                    }
#pragma unroll
                    for (int n = 0; n < AT_ONCE; ++n) {
                        if (one[n] < 0) continue;
                        int begin, count;
                        moves_of_pair(p.pairs, s.current[one[n]], s.current[two[n]], begin, count, slot[n]);
                        if (!count) continue;
                        const int to = atomicAdd(&s.hits, count);
                        for (int i = 0; i < count && to + i < FOUND; ++i)
                            s.found[to + i] = (u64)(u32)(begin + i) << 32 | (u32)one[n] << 16 | (u32)two[n];
                    }
                }
                for (int i = thread; i < cheap; i += NT) {
                    const int at = place_of(s.cheap, 0, base[states], i), own = s.current[at], k = state_of_place(at);
                    const int other = p.cheap[p.cheap_start[own] + i - s.cheap[at]];
                    int col[MW], w[MW], change = 0;
                    load(p.near_columns, other, col);
                    load(p.near_costs, other, w);
                    bool alone = true;
                    for (int q = 0; q < MW; ++q) {
                        if (col[q] < 0) continue;
                        alone &= col[q] == own || !has(s.bits[k], col[q]);
                        change += col[q] == own ? -w[q] : w[q];
                    }
                    const int entry = s.first[at] + other - s.begin[at];
                    mark(alone && change <= s.limit[k] && entry >= start && entry - start < tries, entry,
                         p.near_key[other] ^ s.opened[k].hash);
                }
                __syncthreads();
                const int hits = s.hits;
                __syncthreads();
                by_pairs = hits <= FOUND;
                for (int i = thread; by_pairs && i < hits; i += NT) {
                    const u64 hit = s.found[i];
                    const int move = p.pairs.moves[hit >> 32], one = (int)(hit >> 16 & 0xffff), two = (int)(hit & 0xffff);
                    const int k = state_of_place(one), c = s.current[one], d = s.current[two];
                    int col[MW], w[MW], change = 0, met = 0, first = 0;
                    bool counts = true;
                    load(p.move_columns, move, col);
                    load(p.move_costs, move, w);
                    for (int q = 0; q < MW; ++q) {
                        if (col[q] < 0) continue;
                        const bool in = has(s.bits[k], col[q]);
                        change += in ? -w[q] : w[q];
                        if (!in || ++met > 2) continue;
                        counts &= col[q] == c || col[q] == d;  // these are the first two of its columns in the word
                        if (met == 1) first = q;
                    }
                    if (!counts || change > s.limit[k]) continue;
                    const int at = col[first] == c ? one : two;
                    const int entry = s.first[at] + p.near_of[MW * move + first] - s.begin[at];
                    mark(entry >= start && entry - start < tries, entry, p.move_key[move] ^ s.opened[k].hash);
                }
            }
            if (!by_pairs) {
                // a warp takes rows of 32 entries that follow each other, so that their places do as well
                const int rows = (tries + NT - 1) / NT;
                const int from_entry = 32 * rows * warp + lane;
                int at = start + from_entry < entries ? place_of(s.first, 0, base[states], start + from_entry) : 0;
                int k = state_of_place(at);
                for (int row = 0; row < rows; row += AT_ONCE) {
                    // each loop has one kind of load, so that these do not wait for each other
                    int col[AT_ONCE][MW], w[AT_ONCE][MW], own[AT_ONCE], of[AT_ONCE];
                    u64 key[AT_ONCE], at_home[AT_ONCE];
                    bool open_[AT_ONCE];
#pragma unroll
                    for (int n = 0; n < AT_ONCE; ++n) {
                        const int i = from_entry + 32 * (row + n), entry = start + i;
                        open_[n] = row + n < rows && i < tries;
                        own[n] = of[n] = 0;
                        if (!open_[n]) continue;
                        while (s.first[at + 1] <= entry) ++at;
                        while (k + 1 < states && at >= base[k + 1]) ++k;
                        const int other = s.begin[at] + entry - s.first[at];
                        own[n] = s.current[at], of[n] = k;
                        load(p.near_columns, other, col[n]);
                        load(p.near_costs, other, w[n]);
                        key[n] = p.near_key[other];
                    }
#pragma unroll
                    for (int n = 0; n < AT_ONCE; ++n) {
                        if (!open_[n]) continue;
                        int change = 0, first = -1;
                        const u32* bits = s.bits[of[n]];
#pragma unroll
                        for (int q = MW - 1; q >= 0; --q) {  // no branches; -1 has the cost 0
                            const int c = col[n][q];
                            const bool in = c >= 0 && (bits[max(c, 0) >> 5] >> (c & 31) & 1);
                            first = in ? c : first;
                            change += in ? -w[n][q] : w[n][q];
                        }
                        open_[n] = first == own[n] && change <= s.limit[of[n]];
                        if (!open_[n]) continue;
                        key[n] = as_visited(key[n] ^ s.opened[of[n]].hash, use);
                        at_home[n] = visited[home(VISITED, key[n])];
                    }
#pragma unroll
                    for (int n = 0; n < AT_ONCE; ++n) {
                        if (open_[n] && !known(visited, key[n], at_home[n]))
                            atomicOr(&s.marked[(from_entry >> 5) + row + n], 1u << lane);
                    }
                }
            }
            __syncthreads();
            int total = 0;
            for (int group = 0; group < words; group += NT) {
                const int w = group + thread, own = w < words ? __popc(s.marked[w]) : 0;
                int sum = own;
                for (int o = 1; o < 32; o <<= 1) {
                    const int other = __shfl_up_sync(FULL, sum, o);
                    if (lane >= o) sum += other;
                }
                if (lane == 31) s.sums[warp] = sum;
                __syncthreads();
                int before = total + sum - own;
                for (int q = 0; q < NT / 32; ++q) {
                    if (q < warp) before += s.sums[q];
                    total += s.sums[q];
                }
                if (w < words) s.rank[w] = before;
                __syncthreads();
            }
            const auto entry_of = [&](int r) {  // the marked entry with r before it
                int low = 0, high = words;  // the last word with rank <= r
                while (high - low > 1) {
                    const int middle = (low + high) / 2;
                    if ((int)s.rank[middle] <= r) low = middle;
                    else high = middle;
                }
                u32 v = s.marked[low];
                for (int skip = r - (int)s.rank[low]; skip; --skip) v &= v - 1;
                return start + 32 * low + __ffs(v) - 1;
            };
            if (entries > TRIES || total > FOUND) {
                // too many: only the first state
                if (states > 1) {
                    const int end = s.first[base[1]], w = end >> 5;
                    if (w < words) total = s.rank[w] + __popc(s.marked[w] & ((1u << (end & 31)) - 1));
                    states = 1;
                }
                for (int r = thread; r < total; r += NT) {
                    look(entry_of(r));
                    const int at = h.size + r;
                    if (next_cost < h.minimum) atomicMin(&s.best, (u64)next_cost << STATE_BITS | (u64)(u32)at);
                    if (at < a.max_states) enter(at);
                }
                __syncthreads();
                if (s.best != NONE) {  // rare: the move of the best one
                    const int r = (int)(s.best & ((1u << STATE_BITS) - 1)) - h.size;
                    if (thread == 0 && r >= 0) {  // negative if it was found before
                        look(entry_of(r));
                        s.best_move = p.near_move[near];
                    }
                    __syncthreads();
                }
                h.size += total;  // beyond max_states for the numbers in s.best only
                continue;
            }
            i64 costs[FOUND / NT];
            u64 hashes[FOUND / NT];
            int nears[FOUND / NT], states_of[FOUND / NT];
            for (int i = thread; i < 2 * FOUND; i += NT) s.earliest[i] = ~0u;
            if (thread < FOUND / 32) s.fresh[thread] = 0;
            __syncthreads();
            for (int r = thread, n = 0; r < total; r += NT, ++n) {
                look(entry_of(r));
                costs[n] = next_cost, hashes[n] = next_hash, nears[n] = near, states_of[n] = from_state;
                s.found[r] = next_hash;
                atomicMin(&s.earliest[next_hash % (2 * FOUND)], (u32)r);
                atomicMin(&s.low[from_state], next_cost);
            }
            if (thread < states) {
                const int end = s.first[base[thread + 1]], w = end >> 5;  // those of the states up to this one
                s.opened[thread].found =
                    w < words ? s.rank[w] + __popc(s.marked[w] & ((1u << (end & 31)) - 1)) : total;
            }
            __syncthreads();
            for (int r = thread, n = 0; r < total; r += NT, ++n) {
                const int before = states_of[n] ? s.opened[states_of[n] - 1].found : 0;
                const int same = s.earliest[hashes[n] % (2 * FOUND)];
                bool fresh = true;
                if (same < before) {
                    fresh = s.found[same] != hashes[n];
                    if (fresh)  // another one with the same bits: compare all
                        for (int i = same + 1; i < before; ++i) fresh &= s.found[i] != hashes[n];
                }
                if (fresh) atomicOr(&s.fresh[r >> 5], 1u << (r & 31));
            }
            __syncthreads();
            const auto fresh_before = [&](int r) {
                int sum = 0;
                for (int w = 0; w < r >> 5; ++w) sum += __popc(s.fresh[w]);
                return r & 31 ? sum + __popc(s.fresh[r >> 5] & ((1u << (r & 31)) - 1)) : sum;
            };
            i64 low = s.low[0];
            int grown = fresh_before(s.opened[0].found);
            for (; valid < states; ++valid) {
                if (low < s.opened[valid].cost || h.size + grown >= a.max_states) break;
                low = min(low, s.low[valid]);
                grown = fresh_before(s.opened[valid].found);
            }
            for (int r = thread, n = 0; r < total; r += NT, ++n) {
                if (states_of[n] >= valid || !(s.fresh[r >> 5] >> (r & 31) & 1)) continue;
                const int at = h.size + fresh_before(r);
                next_cost = costs[n], next_hash = hashes[n], near = nears[n], from_state = states_of[n];
                if (next_cost < h.minimum) atomicMin(&s.best, (u64)next_cost << STATE_BITS | (u64)(u32)at);
                if (at < a.max_states) enter(at);
            }
            __syncthreads();
            if (s.best != NONE)
                for (int r = thread, n = 0; r < total; r += NT, ++n)
                    if (states_of[n] < valid && (s.fresh[r >> 5] >> (r & 31) & 1) &&
                        h.size + fresh_before(r) == (int)(s.best & ((1u << STATE_BITS) - 1)))
                        s.best_move = p.near_move[nears[n]];
            __syncthreads();
            h.size += grown;
        }
        h.size = min(h.size, a.max_states);
        h.expanded += valid;
        for (int k = 0; k < valid; ++k) {
            const bool stores = s.opened[k].origin >= 0;
            h.slots += stores;
            if (thread == k) {
                open[s.opened[k].state] = INFINITE;
                if (stores) room.state[s.opened[k].state].from = ~source[k];
            }
        }

        const int last = valid - 1;
        states = marked;
        for (int i = thread; i < base[marked]; i += NT) {
            const int k = state_of_place(i);
            if (i - base[k] < length[k] && (k != last || s.best == NONE)) s.bits[k][s.current[i] >> 5] = 0;
        }
        if (s.best != NONE) {
            // below the minimum: lower the cheapest neighbour, of the last state that counts
            __syncthreads();
            u32* bits = s.bits[last];
            const u64 state_hash = s.opened[last].hash;
            const int down = s.best_move, start = base[last], end = start + length[last] + MW;
            for (int k = 0; k < MW; ++k) {
                const int col = p.move_columns[MW * down + k];
                if (thread == k && col >= 0) atomicXor(&bits[col >> 5], 1u << (col & 31));
                if (thread == k) s.current[start + length[last] + k] = (COLUMN)max(col, 0);
            }
            if (thread == 0) s.count = 0;
            __syncthreads();
            const int others = find_entries(p, s, start, end, [](int) { return true; });
            for (int i = thread; i < others; i += NT) {
                const int at = place_of(s.first, start, end, i), other = s.begin[at] + i - s.first[at];
                if (!has(bits, s.current[at])) continue;
                int col[MW], w[MW], gain = 0;
                load(p.near_columns, other, col);
                load(p.near_costs, other, w);
                for (int k = 0; k < MW; ++k)
                    if (col[k] >= 0) gain += has(bits, col[k]) ? w[k] : -w[k];
                if (gain <= 0) continue;
                const int place = atomicAdd(&s.count, 1);
                if (place < PMAX) s.list[place] = (u64)gain << 32 | ~(u32)p.near_move[other];
            }
            __syncthreads();
            const int number = (int)(s.best & ((1u << STATE_BITS) - 1));
            if (s.count > PMAX || h.slots >= SLOTS || h.size >= STATES) {
                h.status = s.count > PMAX ? kManyMoves : kManyStates;
                break;
            }
            if (warp == 0) {
                i64 low = (i64)(s.best >> STATE_BITS);
                u64 low_hash = state_hash ^ p.move_key[down];
                const u64 start_hash = low_hash;
                bool good = lower(lane, p, bits, s.list, s.count, low, low_hash);
                const bool is_new = low_hash != start_hash || number >= a.max_states;
                int size = 0;
                if (good && is_new) size = write_support(lane, bits, room.stored[h.slots]);
                if (lane == 0) {
                    s.overflow = good ? 0 : kManyMoves;
                    if (size > CAP) s.overflow = kLongSupport;
                    s.cost = low;
                    s.descended = is_new;
                    if (good && is_new && size <= CAP) {
                        visit(visited, as_visited(low_hash, use));
                        cost[h.size] = open[h.size] = low;
                        store(room.state[h.size], low_hash, ~h.slots, -1);
                        room.length[h.slots] = size;
                    }
                }
            }
            __syncthreads();
            h.status = s.overflow;
            h.minimum = s.cost;
            h.best = s.descended ? h.size : number;
            if (s.descended) {
                ++h.size;
                ++h.slots;
            }
            __syncthreads();
            for (int w = thread; w < WN; w += NT) bits[w] = 0;
        }
        __syncthreads();
    }

    // the truncated partition function, in units of 2**-40 so that the order of the terms does not matter
    if (thread == 0) s.sum = 0;
    __syncthreads();
    u64 sum = 0;
    for (int i = thread; i < h.size; i += NT) {
        const i64 above = cost[i] - h.minimum;  // negative only if the exploration failed: such a state has no weight
        if (above >= 0 && above <= a.collect_window) sum += weight_of(p, above);
    }
    atomicAdd(&s.sum, sum);
    __syncthreads();
    if (thread == 0) {
        room.header = h;
        a.out[c] = h;
        __threadfence_system();  // for a host that polls the sum
        a.out_sum[c] = (double)s.sum / 1099511627776.0;
    }
    if (h.status != kReady) return;
    // the best state: columns in both halves of a pair cancel, which the host resolves
    const State best = load(room.state[h.best]);
    const int origin = best.from, slot = origin < 0 ? ~origin : origin, length = room.length[slot];
    const COLUMN* columns = slot < room.seeds ? a.support + (size_t)room.word[slot] * CAP : room.stored[slot];
    for (int i = thread; i < length; i += NT) a.out_support[c * (CAP + MW) + i] = columns[i];
    int size = length;
    for (int k = 0; k < MW; ++k) {
        const int col = origin < 0 ? -1 : p.move_columns[MW * best.move + k];
        if (col < 0) continue;
        if (thread == 0) a.out_support[c * (CAP + MW) + size] = (COLUMN)col;
        ++size;
    }
    if (thread == 0) a.out_length[c] = size;
}


#else
// ---- local entropy, many classes one after the other --------------------------------------------

#define CHANGE_BITS 28  // of a change of the cost
#define PLACE_SHIFT 56

__device__ __forceinline__ void load(const Entry& from, Entry& to) {
#pragma unroll
    for (int k = 0; k < sizeof(Entry) / 16; ++k) reinterpret_cast<uint4*>(&to)[k] = reinterpret_cast<const uint4*>(&from)[k];
}

/// What a warp needs for a state.
struct Lone {
    u32 bits[WN];
    COLUMN current[LONG + MW];
    u32 set[ROW];         // the bits bit_of of its columns
    u8 first[32 * ROW];   // the last column with a bit, by place
    u8 other[LONG + MW];  // the one before it with the same bit; 255: none
};

/// Entries that it collects, to load many together.
struct Batch {
    int entry[96];
    u16 of[96];  // the places of the columns c << 8 | d, d = 255: none
    u16 before[64];  // of 64 pairs: the other moves of those before
};

/// A state that a warp of a block expands.
struct Expansion {
    u64 key;    // in the queue; NONE: none
    i64 low;    // the lowest cost found
    int found;  // new states; -1: no room for all
    int fresh;  // those that no state before finds
    int stores;  // whether it needs a slot
};

/// What a block needs for a class.
struct Crew {
    Lone own[TEAM];
    u64 queue[QUEUE];  // open states that may still be expanded, cost << STATE_BITS | state, and holes: NONE
    // new states: place of the first column of the move in the word << PLACE_SHIFT | move << CHANGE_BITS
    // | change of the cost + 2^(CHANGE_BITS - 1); NONE: not new
    u64 found[TEAM][KEPT];
    u64 hash[TEAM][KEPT];
    union {
        Batch batch[TEAM];
        u32 earliest[EARLIEST];  // the first of the new states with some bits of the hash
    };
    Expansion expansion[TEAM];
    // no state above `bar` can be expanded any more: as many below it are open as there are expansions left
    u64 bar, best, sum;
    i64 low;
    int queued, best_move, best_at, status;
    u32 what;  // struct Task
    int room;
};

template <typename T>
__device__ __forceinline__ T least(T x) {
    for (int o = 16; o; o >>= 1) x = min(x, (T)__shfl_xor_sync(FULL, x, o));
    return x;
}

__device__ __forceinline__ int before_me(u32 all, int lane) { return __popc(all & ((1u << lane) - 1)); }

/// Leaves the `most` smallest numbers of a queue, or all that are not above `highest`. Returns their number.
__device__ int shorten(int lane, u64* queue, int size, int most, u64 highest) {
    const auto up_to = [&](u64 x) {
        int count = 0;
        for (int i = lane; i < size; i += 32) count += queue[i] <= x;
        for (int o = 16; o; o >>= 1) count += __shfl_xor_sync(FULL, count, o);
        return count;
    };
    if (up_to(highest) > most) {
        u64 low = 0;  // the largest number with at most so many up to it
        for (u64 high = highest; low < high;) {
            const u64 middle = low + (high - low + 1) / 2;
            if (up_to(middle) <= most) low = middle;
            else high = middle - 1;
        }
        highest = low;
    }
    int kept = 0;
    for (int start = 0; start < size; start += 32) {
        const int i = start + lane;
        const u64 x = i < size ? queue[i] : NONE;
        const u32 stay = __ballot_sync(FULL, i < size && x <= highest);
        if (stay >> lane & 1) queue[kept + before_me(stay, lane)] = x;
        __syncwarp();
        kept += __popc(stay);
    }
    return kept;
}

/// The seeds of a class.
struct Seeds {
    int number;
    const int* word;
    const i64* cost;
    const u64* hash;
};

/// The word of a state in s.current and s.bits: the columns of the state it came from without the ones that the move
/// removed, in the same order, then the ones that the move added. Returns their number; -1: more than LONG.
__device__ int open_word(int lane, const Valleys& a, Lone& s, const Room& room, int seeds, const State& x) {
    const int origin = x.from, slot = origin < 0 ? ~origin : origin;
    const COLUMN* const row = slot < seeds ? a.support + (size_t)room.word[slot] * CAP : room.stored[slot];
    int length = room.length[slot];
    const int ahead = row[lane];  // loaded together with the length
    int changed[MW];
    if (origin >= 0) load(a.problem.move_columns, x.move, changed);
    if (length > LONG) return -1;
    if (origin < 0) {
        for (int i = lane; i < length; i += 32) s.current[i] = i < 32 ? (COLUMN)ahead : row[i];
    } else {
        u32 removed = 0;  // of the columns of the move
        int kept = 0;
        for (int start = 0; start < length; start += 32) {
            const int i = start + lane, column = i >= length ? -1 : start ? (int)row[i] : ahead;
            bool stays = column >= 0;
#pragma unroll
            for (int q = 0; q < MW; ++q)
                if (changed[q] == column && column >= 0) stays = false, removed |= 1u << q;
            const u32 all = __ballot_sync(FULL, stays);
            if (stays) s.current[kept + before_me(all, lane)] = (COLUMN)column;
            kept += __popc(all);
        }
        for (int o = 16; o; o >>= 1) removed |= __shfl_xor_sync(FULL, removed, o);
        for (int q = 0; q < MW; ++q) {
            if (changed[q] < 0 || removed >> q & 1) continue;
            if (lane == 0 && kept < LONG + MW) s.current[kept] = (COLUMN)changed[q];
            ++kept;
        }
        length = kept;
        if (length > LONG) return -1;
    }
    __syncwarp();
    for (int i = lane; i < length; i += 32) atomicOr(&s.bits[s.current[i] >> 5], 1u << (s.current[i] & 31));
    __syncwarp();
    return length;
}

__device__ __forceinline__ u32 pick(const u32* x, int w) {  // x[w], w < 8, of an array in registers
    const u32 a0 = w & 1 ? x[1] : x[0], a1 = w & 1 ? x[3] : x[2];
    const u32 a2 = w & 1 ? x[5] : x[4], a3 = w & 1 ? x[7] : x[6];
    return w & 4 ? (w & 2 ? a3 : a2) : (w & 2 ? a1 : a0);
}

/// What the functions of a step need to know of the state that is expanded.
struct Expanded {
    const u64* visited;
    u64 hash;
    u64* list;
    u64* hashes;
    u32 use;
    int limit, most;  // of the change of the cost, of the new states
};

/// The neighbours of a word that are not visited and change the cost by at most `limit`, in no order. Returns their
/// number; -1: more than `most`. Their moves meet the word in two columns at least, or in one and cost little.
///
/// Entries are collected until there are 64 to load together. The moves that cost little are staged in the list after the
/// new states, and when there are 64, those whose states are visited are dropped.
__device__ int neighbours(int lane, const Valleys& a, Lone& s, Batch& t, const Expanded& x, int length) {
    const Problem& p = a.problem;
    const u64* const visited = x.visited;
    u64 *const list = x.list, *const hashes = x.hashes;
    const u32 use = x.use;
    const int limit = x.limit, most = x.most;
    for (int w = lane; w < ROW; w += 32) s.set[w] = 0;
    __syncwarp();
    for (int start = 0; start < length; start += 32) {  // columns with the same bit: 32 at a time, lowest lane first
        const int i = start + lane;
        const u32 bit = i < length ? bit_of(s.current[i]) : ~0u;
        u32 left = __ballot_sync(FULL, i < length);
        if (i < length) {
            const u32 same = __match_any_sync(left, bit);
            const u32 below = same & ((1u << lane) - 1);
            const bool taken = s.set[bit >> 5] >> (bit & 31) & 1;
            s.other[i] = below ? (u8)(start + 31 - __clz(below)) : taken ? s.first[bit] : 255;
        }
        __syncwarp();
        if (i < length) {
            atomicOr(&s.set[bit >> 5], 1u << (bit & 31));
        }
        __syncwarp();
        if (i < length && !(__match_any_sync(left, bit) >> lane >> 1)) s.first[bit] = (u8)i;  // the last one with the bit
        __syncwarp();
    }
    const int level = (int)min(max((i64)limit, 0ll) * 4 / (a.collect_window + 1), 3ll);
    enum { kChunk, kAlone, kGroup, kHits, kDone } mode = kChunk;
    int found = 0, staged = 0, pending = 0;
    // of the columns start .. start + 31 of the word
    int start = -32, c = -1, group = 0, number = 0, after = 0;  // entries before this group of 8 words of the row, and after it
    int base = 0, total = 0, sum = 0, shift = 0;  // of the moves that need one column only
    u32 filter[8], row[8], open = 0, own = 0, left = 0;
    u64 before = 0;  // the bits before each word of the group, a byte each
    int two = 255, at = 0, w = 0;
    for (;;) {
        while (pending < 64 && mode != kDone) {
            bool is = false;
            int entry = 0, places = 0;
            if (mode == kChunk) {
                start += 32, group = -8, after = 0, base = 0;
                if (start >= length) {
                    mode = kDone;
                    break;
                }
                c = start + lane < length ? s.current[start + lane] : -1;
                int4 about = {0, 0, 0, 0};
                if (c >= 0) {
                    const uint4* const filters = reinterpret_cast<const uint4*>(p.filters + (size_t)c * 8);
                    const uint4 x = filters[0], y = filters[1];
                    filter[0] = x.x, filter[1] = x.y, filter[2] = x.z, filter[3] = x.w;
                    filter[4] = y.x, filter[5] = y.y, filter[6] = y.z, filter[7] = y.w;
                    about = p.about[c];
                }
                after = about.x;
                const int cheap = (int)((u32)(level < 2 ? about.z : about.w) >> (16 * (level & 1)) & 0xffff);
                sum = cheap;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int other = __shfl_up_sync(FULL, sum, o);
                    if (lane >= o) sum += other;
                }
                total = __shfl_sync(FULL, sum, 31), shift = about.y - (sum - cheap);
                mode = kAlone;
            }
            if (mode == kAlone) {
                if (base < total) {
                    int owner = 0;  // the first lane with sum > base + lane
#pragma unroll
                    for (int o = 16; o; o >>= 1)
                        if (__shfl_sync(FULL, sum, owner + o - 1) <= base + lane) owner += o;
                    entry = base + lane + __shfl_sync(FULL, shift, owner), places = (start + owner) << 8 | 255;
                    is = base + lane < total;
                    base += 32;
                } else {
                    mode = kGroup;
                }
            }
            if (mode == kGroup) {
                group += 8, number = after;
                if (group >= ROW) {
                    mode = kChunk;
                    continue;
                }
                open = 0, left = 0, two = 255, before = 0;
                if (c >= 0) {
                    const uint4* const from = reinterpret_cast<const uint4*>(p.rows + (size_t)c * ROW + group);
                    const uint4 x = from[0], y = from[1];
                    row[0] = x.x, row[1] = x.y, row[2] = x.z, row[3] = x.w, row[4] = y.x, row[5] = y.y, row[6] = y.z, row[7] = y.w;
                    int bits = 0;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        open |= (u32)((row[k] & s.set[group + k]) != 0) << k;
                        before |= (u64)bits << (8 * k);
                        bits += __popc(row[k]);
                    }
                    after += bits;
                }
                mode = kHits;
            }
            if (mode == kHits) {
                if (!__any_sync(FULL, open || left || two != 255)) {
                    mode = kGroup;
                    continue;
                }
                if (two == 255) {
                    if (!left && open) {
                        w = __ffs(open) - 1;
                        open &= open - 1;
                        own = pick(row, w);
                        left = own & s.set[group + w];
                    }
                    if (left) {
                        const int b = __ffs(left) - 1;
                        left &= left - 1;
                        two = s.first[32 * (group + w) + b];
                        at = number + (int)(before >> (8 * w) & 255) + __popc(own & ((1u << b) - 1));
                    }
                }
                if (two != 255) {
                    const int d = s.current[two];
                    const u32 bit = filter_of(d);
                    is = d > c && pick(filter, bit >> 5) >> (bit & 31) & 1;
                    entry = at, places = (start + lane) << 8 | two;
                    two = s.other[two];
                }
            }
            const u32 all = __ballot_sync(FULL, is);
            if (is) {
                const int to = pending + before_me(all, lane);
                t.entry[to] = entry, t.of[to] = (u16)places;
            }
            __syncwarp();
            pending += __popc(all);
        }

        // the entries from .. from + number, then the other moves of their pairs
        const int number = min(pending, 64), from = pending - number;
        pending = from;
        int more[2] = {0, 0}, rest[2] = {0, 0}, others = 0;
        for (int first = -64; first < others; first += 64) {
            Entry e[2];
            int places[2];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int i = 32 * n + lane;
                places[n] = -1;
                int k = i, at = 0;
                if (first >= 0) {
                    at = first + i, k = 0;  // the last one with before <= at
                    if (at >= others) continue;
#pragma unroll
                    for (int step = 32; step; step >>= 1)
                        if (k + step < number && t.before[k + step] <= at) k += step;
                    at -= t.before[k];
                } else if (i >= number) {
                    continue;
                }
                places[n] = t.of[from + k];
                load(p.entries[t.entry[from + k] + at], e[n]);
            }
#pragma unroll 1
            for (int n = 0; n < 2; ++n) {
                Entry one = n ? e[1] : e[0];
                const int both = n ? places[1] : places[0], place = both >> 8;
                bool is = both >= 0;
                int change = 0;
                if (is) {
                    const int c = s.current[place], d = (both & 0xff) == 0xff ? -1 : (int)s.current[both & 0xff];
                    if (first < 0 && d >= 0) {
                        while (one.other[0] != d && one.next) load(p.entries[one.next], one);
                        is = one.other[0] == d;
                        if (is && n == 0) more[0] = one.more, rest[0] = one.first;
                        if (is && n == 1) more[1] = one.more, rest[1] = one.first;
                    }
                    change = one.change;
#pragma unroll
                    for (int k = 0; k < MW - 1; ++k) {
                        const int other = one.other[k];
                        if (other == c || other == d || !has(s.bits, other)) continue;
                        if (other < d || d < 0) is = false;  // not the first two of its columns in the word: found with those
                        else change -= 2 * p.cost[other];
                    }
                    is = is && change <= limit;
                }
                const u32 all = __ballot_sync(FULL, is);
                const int at = found + staged + before_me(all, lane);
                if (found + staged + __popc(all) > most) return -1;
                if (is)
                    hashes[at] = one.key ^ x.hash,
                    list[at] = (u64)place << PLACE_SHIFT | (u64)(u32)one.move << CHANGE_BITS | (u32)(change + (1 << (CHANGE_BITS - 1)));
                __syncwarp();
                staged += __popc(all);
            }
            if (first < 0 && __any_sync(FULL, more[0] | more[1])) {
#pragma unroll 1
                for (int n = 0; n < 2; ++n) {
                    const int mine = n ? more[1] : more[0];
                    int sum = mine;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int other = __shfl_up_sync(FULL, sum, o);
                        if (lane >= o) sum += other;
                    }
                    if (32 * n + lane < number) t.entry[from + 32 * n + lane] = n ? rest[1] : rest[0];
                    t.before[32 * n + lane] = (u16)(others + sum - mine);
                    others += __shfl_sync(FULL, sum, 31);
                }
                __syncwarp();
                if (others > 0xffff) return -1;
            }
            const bool last = mode == kDone && !pending && first + 64 >= others;
            if (staged < 64 && !last && found + staged + 64 <= most) continue;
            const int end = found + staged;
#pragma unroll 1
            for (int start = found; start < end; start += 64) {
                u64 key[2], move[2], at_home[2];
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int i = start + 32 * n + lane;
                    if (i >= end) continue;
                    key[n] = hashes[i], move[n] = list[i];
                    at_home[n] = visited[home(VISITED, as_visited(key[n], use))];
                }
                __syncwarp();
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const bool is_new = start + 32 * n + lane < end && !known(visited, as_visited(key[n], use), at_home[n]);
                    const u32 all = __ballot_sync(FULL, is_new);
                    const int at = found + before_me(all, lane);
                    if (is_new) hashes[at] = key[n], list[at] = move[n];
                    __syncwarp();
                    found += __popc(all);
                }
            }
            staged = 0;
            if (last) return found;
        }
    }
}

/// The moves that lower the word s.bits, whose columns are among the first `length` of s.current, for lower(). Returns
/// their number, repeats included; -1: more than `most`.
__device__ int gains(int lane, const Problem& p, const Lone& s, int length, u64* list, int most) {
    int size = 0;
    bool fits = true;
    for (int start = 0; fits && start < length; start += 32) {
        const int own = start + lane < length ? s.current[start + lane] : -1;
        const bool is = own >= 0 && has(s.bits, own);
        const int begin = is ? p.near_start[own] : 0, count = is ? p.near_start[own + 1] - begin : 0;
        fits = each_of_ranges(lane, begin, count, [&](int i, int, int) {
            u64 entry = 0;
            if (i >= 0) {
                int col[MW], w[MW], gain = 0;
                load(p.near_columns, i, col);
                load(p.near_costs, i, w);
                for (int k = 0; k < MW; ++k)
                    if (col[k] >= 0) gain += has(s.bits, col[k]) ? w[k] : -w[k];
                if (gain > 0) entry = (u64)gain << 32 | ~(u32)p.near_move[i];
            }
            const u32 add = __ballot_sync(FULL, entry != 0);
            const int at = size + before_me(add, lane);
            if (entry && at < most) list[at] = entry;
            __syncwarp();
            size += __popc(add);
            return size <= most;
        });
    }
    return fits ? size : -1;
}

/// The search of explore by a block of TEAM warps. Returns the partition function.
/// h: that of the last call, if not reset. kAgain: this class is left to explore.
///
/// Each warp expands one of the cheapest open states. Those after the first are only a guess: they count up to the
/// first one that is not the cheapest any more after the states before it. What a state finds that one before it has
/// found is not new. So the result is that of one state after the other.
__device__ u64 search(int warp, int lane, const Valleys& a, Crew& s, Room& room, const Seeds& seed, bool reset,
                      int max_expansions, int max_states, Header& h) {
    const Problem& p = a.problem;
    const int thread = 32 * warp + lane, threads = 32 * TEAM;
    Lone& own = s.own[warp];
    u64* const visited = room.visited;
    int seeds;
    u32 use = room.use;
    if (reset) {
        __syncthreads();
        if (use >= 255)
            for (int i = thread; i < VISITED; i += threads) visited[i] = 0;
        __syncthreads();
        use = use >= 255 ? 1 : use + 1;
        seeds = seed.number;
        for (int k = thread; k < seeds; k += threads) {
            const int word = room.word[k] = seed.word[k];
            const u64 hash = seed.hash[k];
            room.length[k] = a.length[word];
            visit(visited, as_visited(hash, use));
            room.cost[k] = room.open[k] = seed.cost[k];
            store(room.state[k], hash, ~k, -1);
        }
        if (thread == 0) room.seeds = seeds, room.use = use;
        h.minimum = seed.cost[0];
        h.size = h.slots = seeds;
        h.expanded = h.best = 0;
    } else {
        seeds = room.seeds;
    }
    h.status = kReady;
    h.empty = 0;
    for (int w = lane; w < WN; w += 32) own.bits[w] = 0;
    if (thread == 0) s.queued = 0, s.bar = NONE;
    __syncthreads();
    // by one warp: at most `left` states stay in the queue
    const auto purge = [&](int left) {
        const i64 last = min(h.minimum + a.expand_window, (1ll << 35) - 1);  // a key has no room for higher costs
        const int size = shorten(lane, s.queue, s.queued, left, (u64)(last + 1) << STATE_BITS);
        __syncwarp();
        if (size == left) {
            u64 top = 0;
            for (int i = lane; i < size; i += 32) top = max(top, s.queue[i]);
            top = ~least(~top);
            if (lane == 0) s.bar = top;
        }
        if (lane == 0) s.queued = size;
        __syncwarp();
    };
    const auto enqueue = [&](bool is, i64 value, int state) {
        const u64 key = (u64)value << STATE_BITS | (u32)state;
        const u32 all = __ballot_sync(FULL, is && key <= s.bar && value <= h.minimum + a.expand_window);
        if (!all) return;
        int at = 0;
        if (lane == 0) at = atomicAdd(&s.queued, __popc(all));
        at = __shfl_sync(FULL, at, 0);
        if (at + __popc(all) > QUEUE) s.status = kAgain;
        else if (all >> lane & 1) s.queue[at + before_me(all, lane)] = key;
        __syncwarp();
    };
    if (thread == 0) s.status = kReady;
    if (warp == 0 && h.expanded < max_expansions && h.size < max_states)
        for (int start = 0; start < h.size; start += 32) {
            const int i = start + lane;
            const i64 value = i < h.size ? room.open[i] : INFINITE;
            __syncwarp();
            if (s.queued + 32 > QUEUE) purge(max_expansions - h.expanded);
            enqueue(value != INFINITE, value, i);
        }
    __syncthreads();

    while (h.expanded < max_expansions && h.size < max_states) {
        const int most = min(TEAM, max_expansions - h.expanded);
        const int queued = s.queued;  // now, as other warps may add to the queue before this one comes to compare it
        u64 key = NONE;
        int where = -1;
        for (int k = 0; k <= warp && warp < most; ++k) {  // the next one, `warp` times
            const u64 before = key;
            key = NONE, where = -1;
            for (int i = lane; i < queued; i += 32)
                if (s.queue[i] < key && (k == 0 || s.queue[i] > before)) key = s.queue[i], where = i;
            const u64 mine = key;
            key = least(key);
            if (mine != key) where = -1;
            if (key == NONE) break;
        }
        if (key != NONE && (i64)(key >> STATE_BITS) > h.minimum + a.expand_window) key = NONE;
        const i64 state_cost = (i64)(key >> STATE_BITS);
        const int state = (int)(key & ((1u << STATE_BITS) - 1));
        State x = {0, 0, 0};
        int length = 0, found = 0;
        const int limit = (int)max(min(h.minimum + a.collect_window - state_cost, 0x7fffffffll), -0x7fffffffll);
        if (key != NONE) x = load(room.state[state]), length = open_word(lane, a, own, room, seeds, x);
        int states = 1;
        for (bool again = false;; again = true) {  // the first state once more, with the room of all, if it finds too many
            if (!again || warp == 0) {
                const int to = again ? 0 : warp;
                const Expanded e = {visited, x.hash, s.found[to], s.hash[to], use, limit, again ? TEAM * KEPT : KEPT};
                if (key != NONE) found = length < 0 ? -1 : neighbours(lane, a, own, s.batch[warp], e, length);
                i64 low = 0x7fffffff;
#pragma unroll 1
                for (int i = lane; i < found; i += 32) low = min(low, (i64)(e.list[i] & ((1u << CHANGE_BITS) - 1)));
                low = least(low) - (1 << (CHANGE_BITS - 1)) + state_cost;
                if (lane == 0) s.expansion[warp] = {key, found > 0 ? low : INFINITE, found, found, x.from >= 0};
            }
            __syncthreads();
            if (again || s.expansion[0].key == NONE) break;
            if (s.expansion[0].found < 0) {
                __syncthreads();  // all have read it before the first warp writes it again
                continue;
            }
            while (states < most && s.expansion[states].key != NONE && s.expansion[states].found >= 0) ++states;
            break;
        }
        if (s.expansion[0].key == NONE) {
            h.empty = 1;
            break;
        }
        if (s.expansion[0].found < 0) {
            h.status = kAgain;
            break;
        }
        if (states > 1) {
            for (int i = thread; i < EARLIEST; i += threads) s.earliest[i] = FULL;
            __syncthreads();
            if (warp < states)
                for (int i = lane; i < found; i += 32)
                    atomicMin(&s.earliest[s.hash[warp][i] % EARLIEST], (u32)(warp * KEPT + i));
            __syncthreads();
            if (warp > 0 && warp < states) {
                int gone = 0;
                for (int i = lane; i < found; i += 32) {
                    const u64 mine = s.hash[warp][i];
                    const u32 first = s.earliest[mine % EARLIEST];
                    if (first >= (u32)(warp * KEPT)) continue;
                    bool same = s.hash[first / KEPT][first % KEPT] == mine;
                    if (!same)  // another one with the same bits: compare all
                        for (int k = first / KEPT; k < warp && !same; ++k)
                            for (int n = 0; n < s.expansion[k].found && !same; ++n) same = s.hash[k][n] == mine;
                    if (same) s.found[warp][i] = NONE, ++gone;
                }
                for (int o = 16; o; o >>= 1) gone += __shfl_xor_sync(FULL, gone, o);
                if (lane == 0) s.expansion[warp].fresh = found - gone;
            }
            __syncthreads();
        }
        // the states that count; the places of what this one finds, and its slot
        int valid = 1, grown = s.expansion[0].fresh, stores = s.expansion[0].stores;
        int first = h.size + (warp > 0 ? grown : 0), source = h.slots + (warp > 0 ? stores : 0);
        i64 low = s.expansion[0].low;
        for (; valid < states; ++valid) {
            const Expansion& e = s.expansion[valid];
            if (low < (i64)(e.key >> STATE_BITS) || h.size + grown >= max_states || h.slots + stores + e.stores > SLOTS) break;
            low = min(low, e.low), grown += e.fresh, stores += e.stores;
            if (valid < warp) first += e.fresh, source += e.stores;
        }
        if (h.slots + stores > SLOTS) {
            h.status = kAgain;
            break;
        }
        if (warp < valid && where >= 0) s.queue[where] = NONE;
        if (queued + grown >= QUEUE) {
            __syncthreads();
            if (warp == 0) purge(max_expansions - h.expanded - valid);
            __syncthreads();
        }
        if (warp < valid) {
            if (x.from >= 0) {
                for (int i = lane; i < length; i += 32) room.stored[source][i] = own.current[i];
                if (lane == 0) room.length[source] = length, room.state[state].from = ~source;
            } else {
                source = ~x.from;
            }
            if (lane == 0) room.open[state] = INFINITE;
            u64 best = NONE;
            int best_move = -1;
            for (int start = 0; start < found; start += 32) {
                const u64 mine = start + lane < found ? s.found[warp][start + lane] : NONE;
                int at = first;
                i64 value = 0;
                if (mine != NONE) {
                    for (int i = 0; i < found; ++i) at += s.found[warp][i] < mine;  // in the order of (column, move)
                    value = state_cost + (int)(mine & ((1u << CHANGE_BITS) - 1)) - (1 << (CHANGE_BITS - 1));
                    const int move = (int)(mine >> CHANGE_BITS & ((1u << (PLACE_SHIFT - CHANGE_BITS)) - 1));
                    if (value < h.minimum && ((u64)value << STATE_BITS | (u32)at) < best)
                        best = (u64)value << STATE_BITS | (u32)at, best_move = move;
                    if (at < max_states) {
                        const u64 hash = s.hash[warp][start + lane];
                        visit(visited, as_visited(hash, use));
                        room.cost[at] = room.open[at] = value;
                        store(room.state[at], hash, source, move);
                    }
                }
                enqueue(mine != NONE && at < max_states, value, at);
            }
            if (warp == valid - 1) {
                const u64 lowest = least(best);
                if (lowest != NONE)
                    best_move = __shfl_sync(FULL, best_move, __ffs(__ballot_sync(FULL, best == lowest)) - 1);
                if (lane == 0) s.best = lowest, s.best_move = best_move;
            }
        }
        h.expanded += valid;
        h.slots += stores;
        h.size = min(h.size + grown, max_states);
        __syncthreads();
        const bool lowers = s.best != NONE;
        h.status = s.status;
        if (key != NONE && length > 0 && !(lowers && warp == valid - 1))
            for (int i = lane; i < length; i += 32) own.bits[own.current[i] >> 5] = 0;
        __syncthreads();  // all have read the status before a warp writes it again
        if (h.status != kReady) break;
        if (!lowers) continue;

        // below the minimum: lower the cheapest neighbour, of the last state that counts
        if (warp == valid - 1) {
            const int number = (int)(s.best & ((1u << STATE_BITS) - 1));
            u64* const list = s.found[0];
            int down[MW];
            load(p.move_columns, s.best_move, down);
            for (int q = 0; q < MW; ++q) {
                if (lane == q && down[q] >= 0) atomicXor(&own.bits[down[q] >> 5], 1u << (down[q] & 31));
                if (lane == q) own.current[length + q] = (COLUMN)max(down[q], 0);
            }
            __syncwarp();
            const int size = gains(lane, p, own, length + MW, list, TEAM * KEPT);
            __syncwarp();
            i64 low = (i64)(s.best >> STATE_BITS);
            const u64 start_hash = x.hash ^ p.move_key[s.best_move];
            u64 low_hash = start_hash;
            int status = kReady, best_at = number;
            if (size < 0 || h.slots >= SLOTS || h.size >= STATES ||
                !lower(lane, p, own.bits, list, size, low, low_hash, TEAM * KEPT))
                status = kAgain;
            else if (low_hash != start_hash || number >= max_states) {
                const int columns = write_support(lane, own.bits, room.stored[h.slots], ROOM_CAP);
                best_at = h.size;
                if (columns > ROOM_CAP) status = kAgain;
                else if (lane == 0) {
                    visit(visited, as_visited(low_hash, use));
                    room.cost[h.size] = room.open[h.size] = low;
                    store(room.state[h.size], low_hash, ~h.slots, -1);
                    room.length[h.slots] = columns;
                }
                if (status == kReady) enqueue(lane == 0, low, h.size);
            }
            for (int w = lane; w < WN; w += 32) own.bits[w] = 0;
            __syncwarp();
            if (lane == 0) {
                s.low = low, s.best_at = best_at;
                if (status != kReady) s.status = status;
            }
        }
        __syncthreads();
        if (s.status != kReady) {
            h.status = s.status;
            break;
        }
        h.minimum = s.low;
        h.best = s.best_at;
        if (h.best == h.size) ++h.size, ++h.slots;
        __syncthreads();
    }

    __syncthreads();
    if (thread == 0) s.sum = 0;
    __syncthreads();
    u64 sum = 0;
    for (int i = thread; i < h.size; i += threads) {
        const i64 above = room.cost[i] - h.minimum;  // as in explore
        if (above >= 0 && above <= a.collect_window) sum += weight_of(p, above);
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(FULL, sum, o);
    if (lane == 0) atomicAdd(&s.sum, sum);
    __syncthreads();
    return s.sum;
}

/// The classes of many shots: the phases of GpuEstimator._compare, without the host in between.
struct Contest {
    Valleys v;  // seed_word, seed_cost, seed_hash: one class after the other
    int shots, classes, rooms, phases, first_expansions, budget, states;
    double gap;
    const int* first;       // [shots + 1] classes
    const int* shot;        // [classes]
    const int* slot;
    const int* first_seed;  // [classes + 1]
    const int* order;       // [classes] as they are started, those of a shot together
    Header* header;         // [classes]
    double* sum;
    double* score;
    int* room;
    int* pending;           // [shots] classes of the phase that are not done
    int* initial;           // the best class of the first phase
    u32* ready;             // [2 classes] of a later phase: class | phase << 30 | start again << 29; FULL: not yet written
    u32* counters;          // enum Counter
    u32* empty_rooms;       // [rooms], a ring
    u32* ring;              // numbers taken from it, put into it, and in it
    int* winner;            // [shots] the best class, or -1: left to explore
};
enum Counter { kNextClass, kReadyTaken, kReadyPut, kReady_, kDone, kCounters };

/// Takes one of `there` things, if there is one.
__device__ __forceinline__ bool take_one(u32* there) {
    if ((int)fresh(*there) <= 0) return false;
    if ((int)atomicAdd(there, ~0u) > 0) return true;
    atomicAdd(there, 1u);
    return false;
}

__device__ __forceinline__ u32 wait_for(u32& x) {  // until it is written
    u32 value;
    while ((value = fresh(x)) == FULL) {}
    return value;
}

struct Task { u32 what; int room; };  // what: an entry of `ready`, or a new class

/// By one thread: a class of a later phase, else a new one if there is a room for it. what: FULL if there is none.
__device__ Task take(const Contest& a) {
    if (take_one(&a.counters[kReady_])) return {wait_for(a.ready[atomicAdd(&a.counters[kReadyTaken], 1u)]), -1};
    if (fresh(a.counters[kNextClass]) < (u32)a.classes && take_one(&a.ring[2])) {
        // the room first: so the classes that wait for others of their shot never have all rooms
        u32& at = a.empty_rooms[atomicAdd(&a.ring[0], 1u) % a.rooms];
        const int room = (int)wait_for(at);
        at = FULL;
        __threadfence();
        const u32 c = atomicAdd(&a.counters[kNextClass], 1u);
        if (c < (u32)a.classes) return {(u32)a.order[c], room};
        u32& back = a.empty_rooms[atomicAdd(&a.ring[1], 1u) % a.rooms];
        while (fresh(back) != FULL) {}
        back = room;
        __threadfence();
        atomicAdd(&a.ring[2], 1u);
    }
    return {FULL, -1};
}

/// By a warp, when all classes of a phase of a shot are done: starts the next phase or ends the shot.
__device__ void decide(int lane, const Contest& a, int shot, int phase) {
    const int first = a.first[shot], last = a.first[shot + 1];
    // the best class but `other`: by score, slot, order
    const auto best_of = [&](int other) {
        int best = -1, slot = 0;
        double score = 0;
        const auto consider = [&](int c, double its, int at) {
            if (c < 0 || (best >= 0 && (its < score || (its == score && (at > slot || (at == slot && c > best)))))) return;
            best = c, score = its, slot = at;
        };
        for (int c = first + lane; c < last; c += 32)
            if (c != other) consider(c, a.score[c], a.slot[c]);
        for (int o = 16; o; o >>= 1) {
            const int c = __shfl_xor_sync(FULL, best, o), at = __shfl_xor_sync(FULL, slot, o);
            consider(c, __shfl_xor_sync(FULL, score, o), at);
        }
        return best;
    };
    bool bad = false;
    for (int c = first + lane; c < last; c += 32) bad |= a.header[c].status != kReady;
    bad = __any_sync(FULL, bad);
    const int best = bad ? -1 : best_of(-1);
    int next = phase + 1, second = -1;
    if (!bad && phase == 0 && a.phases > 1) {
        if (lane == 0) a.initial[shot] = best;
    } else if (!bad && phase < 2 && a.phases > 1) {
        second = best_of(best);
        if (a.initial[shot] == best && !(a.score[best] - a.score[second] < 1.5)) next = 3;
    } else {
        next = 3;
    }
    if (next == 1) {
        // those near the best one, if they are not done
        const double least = a.score[best] - a.gap;
        const auto goes_on = [&](int c) {
            return a.score[c] >= least && a.header[c].empty == 0 && a.header[c].size < a.states;
        };
        int count = 0;
        for (int c = first + lane; c < last; c += 32) count += goes_on(c);
        for (int o = 16; o; o >>= 1) count += __shfl_xor_sync(FULL, count, o);
        if (count) {
            u32 at = 0;
            if (lane == 0) a.pending[shot] = count, at = atomicAdd(&a.counters[kReadyPut], (u32)count);
            at = __shfl_sync(FULL, at, 0);
            __threadfence();
            for (int start = first; start < last; start += 32) {
                const int c = start + lane;
                const u32 all = __ballot_sync(FULL, c < last && goes_on(c));
                if (all >> lane & 1) a.ready[at + before_me(all, lane)] = (u32)c | 1u << 30;
                at += __popc(all);
            }
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicAdd(&a.counters[kReady_], (u32)count);
            return;
        }
        // nothing to do: the next phase at once, with the same scores
        second = best_of(best);
        next = a.score[best] - a.score[second] < 1.5 ? 2 : 3;
    }
    if (next == 2) {
        // a full table of states may have cut an expansion short: start again
        const int c = lane == 0 ? best : second;
        const bool full = lane < 2 && a.header[c].size >= a.states, goes_on = lane < 2 && (full || a.header[c].empty == 0);
        const u32 all = __ballot_sync(FULL, goes_on);
        const int count = __popc(all);
        if (count) {
            u32 at = 0;
            if (lane == 0) a.pending[shot] = count, at = atomicAdd(&a.counters[kReadyPut], (u32)count);
            at = __shfl_sync(FULL, at, 0);
            __threadfence();
            if (goes_on) a.ready[at + before_me(all, lane)] = (u32)c | 2u << 30 | (u32)full << 29;
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicAdd(&a.counters[kReady_], (u32)count);
            return;
        }
    }
    if (lane == 0) a.winner[shot] = best;
    // give back the rooms
    u32 at = 0;
    if (lane == 0) at = atomicAdd(&a.ring[1], (u32)(last - first));
    at = __shfl_sync(FULL, at, 0);
    for (int c = first + lane; c < last; c += 32) {
        u32& back = a.empty_rooms[(at + (c - first)) % a.rooms];
        while (fresh(back) != FULL) {}
        back = a.room[c];
    }
    __threadfence();
    __syncwarp();
    if (lane == 0) {
        atomicAdd(&a.ring[2], (u32)(last - first));
        atomicAdd(&a.counters[kDone], 1u);
    }
}

/// Each block takes the next class until the best one of every shot is known.
extern "C" __global__ void __launch_bounds__(32 * TEAM, SEATS) compare_classes(const Contest a) {
    __shared__ Crew s;
    static_assert(sizeof(Crew) <= 49152, "more shared memory than a block can have");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (;;) {
        __syncthreads();
        if (threadIdx.x == 0) {
            const Task task = take(a);
            __threadfence();  // what other blocks have left of the class and in the room
            s.what = task.what, s.room = task.room;
            if (task.what == FULL) {
                s.status = fresh(a.counters[kDone]) >= (u32)a.shots;
                if (!s.status)
                    for (const i64 start = clock64(); clock64() - start < 1000;) {}
            }
        }
        __syncthreads();
        const u32 what = s.what;
        if (what == FULL) {
            if (s.status) return;
            continue;
        }
        const int phase = what >> 30, c = what & ((1u << 29) - 1), shot = a.shot[c];
        const bool reset = phase == 0 || (what >> 29 & 1);
        const int number = phase == 0 ? s.room : a.room[c], from = a.first_seed[c];
        if (phase == 0 && threadIdx.x == 0) a.room[c] = number;
        Header h = {};
        if (!reset) h = a.header[c];
        const Seeds seeds = {a.first_seed[c + 1] - from, a.v.seed_word + from, a.v.seed_cost + from, a.v.seed_hash + from};
        const u64 sum = search(
            warp, lane, a.v, s, a.v.rooms[number], seeds, reset,
            phase == 2 ? 2 * a.budget : phase == 1 || a.phases == 1 ? a.budget : a.first_expansions,
            phase == 2 ? 2 * a.states : a.states, h);
        if (warp > 0) continue;
        u32 left = 0;
        if (lane == 0) {
            a.header[c] = h;
            a.sum[c] = (double)sum / 1099511627776.0;
            a.score[c] = log(a.sum[c]) - (double)h.minimum / 1048576.0;
            __threadfence();
            left = atomicAdd((u32*)&a.pending[shot], ~0u);
        }
        left = __shfl_sync(FULL, left, 0);
        __threadfence();
        if (left == 1) decide(lane, a, shot, phase);
    }
}
#endif
