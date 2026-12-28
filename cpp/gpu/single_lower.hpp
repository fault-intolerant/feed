#pragma once
// The greedy descent of one word on the host, as in kernels/osd.cu: the move of largest gain, lowest index on ties,
// until none has a positive gain. A word of BP has few columns, so their moves are in the caches of a CPU, while a
// kernel would wait for one load after the other.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

struct Moves {  // the tables of arrays.py. The layout is repeated in single_ensemble.py
    int64_t columns, moves;
    const int32_t *move_start, *move_column, *column_start, *column_move;
    const int64_t* cost;
    const uint64_t *label, *key;
};

class Lowering {
public:
    explicit Lowering(const Moves& moves) : t(moves), alone_start(moves.columns + 1), in((moves.columns + 63) / 64) {
        const auto each = [&](auto what) {  // column that alone in a word makes a move worth it, and the move
            for (int64_t move = 0; move < t.moves; ++move) {
                int64_t sum = 0;
                for (int32_t k = t.move_start[move]; k < t.move_start[move + 1]; ++k) sum += t.cost[t.move_column[k]];
                for (int32_t k = t.move_start[move]; k < t.move_start[move + 1]; ++k)
                    if (2 * t.cost[t.move_column[k]] > sum) what(t.move_column[k], (int32_t)move);
            }
        };
        each([&](int32_t column, int32_t) { ++alone_start[column + 1]; });
        for (int64_t c = 0; c < t.columns; ++c) alone_start[c + 1] += alone_start[c];
        alone.resize(alone_start.back());
        std::vector<int32_t> at(alone_start);
        each([&](int32_t column, int32_t move) { alone[at[column]++] = move; });
        while (bits < kBits && ((int64_t)1 << bits) < t.moves) ++bits;
        met.resize((((size_t)1 << bits) + 63) / 64);
    }

    /// word: a bit for each column. Afterwards `support` has the columns of the lowered word in order.
    void lower(const uint32_t* word) {
        std::fill(met.begin(), met.end(), 0);
        candidates.clear(), support.clear();
        std::copy_n(reinterpret_cast<const uint8_t*>(word), (t.columns + 31) / 32 * 4,
                    reinterpret_cast<uint8_t*>(in.data()));
        list_support();
        for (const int32_t column : support) entered(column);
        size_t loaded = 0;  // of the candidates
        while (true) {
            int64_t gain = 0;
            int32_t best = -1;
            size_t kept = 0;
            for (; loaded < candidates.size(); ++loaded)
                __builtin_prefetch(t.move_column + t.move_start[candidates[loaded]]);
            for (const int32_t move : candidates) {
                int64_t x = 0;
                for (int32_t k = t.move_start[move]; k < t.move_start[move + 1]; ++k) {
                    const int32_t c = t.move_column[k];
                    x += in[c >> 6] >> (c & 63) & 1 ? t.cost[c] : -t.cost[c];
                }
                if (x <= 0) continue;  // until a column enters the word that is in it, which makes it a candidate again
                candidates[kept++] = move;
                if (x > gain || (x == gain && move < best)) gain = x, best = move;
            }
            if (best < 0) break;
            candidates.resize(kept), loaded = kept;
            for (int32_t k = t.move_start[best]; k < t.move_start[best + 1]; ++k) {
                const int32_t c = t.move_column[k];
                const uint64_t bit = 1ull << (c & 63);
                in[c >> 6] ^= bit;
                if (in[c >> 6] & bit) entered(c);
            }
        }
        support.clear(), cost = 0, label = hash = 0;
        list_support();
        for (const int32_t c : support) cost += t.cost[c], label ^= t.label[c], hash ^= t.key[c];
    }

    std::vector<int32_t> support;
    int64_t cost = 0;
    uint64_t label = 0, hash = 0;

private:
    void list_support() {
        for (size_t w = 0; w < in.size(); ++w)
            for (uint64_t rest = in[w]; rest; rest &= rest - 1)
                support.push_back((int32_t)(64 * w + __builtin_ctzll(rest)));
    }

    /// A move of two columns or more can only have a gain if two of them are in the word, or one that costs more than
    /// the others together. So these are the candidates, and some more whose bit was set by another move or by a column
    /// that has left. There can be millions of moves, of which a word meets thousands: to add up a number for each of
    /// them, somewhere in the memory, took much longer.
    void entered(int32_t column) {
        for (int32_t k = t.column_start[column]; k < t.column_start[column + 1]; ++k) {
            const int32_t move = t.column_move[k];
            const uint32_t at = bits < kBits ? (uint32_t)move : (uint32_t)move * 0x9E3779B1u >> (32 - kBits);
            uint64_t& w = met[at >> 6];
            const uint64_t bit = 1ull << (at & 63);
            if (w & bit) candidates.push_back(move), __builtin_prefetch(t.move_start + move);
            w |= bit;
        }
        const auto first = alone.begin();
        candidates.insert(candidates.end(), first + alone_start[column], first + alone_start[column + 1]);
    }

    static constexpr int kBits = 20;
    const Moves t;
    std::vector<int32_t> alone_start, alone;  // of each column, the moves that it makes worth it alone
    std::vector<uint64_t> in, met;            // bits of the columns in the word; of the moves with a column in it
    int bits = 6;                             // 1 << bits of these
    std::vector<int32_t> candidates;
};

}  // namespace
