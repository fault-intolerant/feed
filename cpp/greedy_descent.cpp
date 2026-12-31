#include "greedy_descent.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace feed {

namespace {

bool lower(Cost gain_a, int move_a, Cost gain_b, int move_b) {
    return gain_a < gain_b || (gain_a == gain_b && move_a > move_b);
}

struct HeapLower {
    template <typename Entry>
    bool operator()(const Entry& a, const Entry& b) const {
        return lower(a.gain, a.move, b.gain, b.move);
    }
};
constexpr HeapLower heap_lower;

// Slots of remembered supports. The lowered word does not depend on what is remembered; the number
// was set by measurement.
constexpr int kRememberedBits = 8;

/// A hash that tells most supports apart; the sum can be taken in any order.
uint64_t hash_of(std::span<const int> support) {
    uint64_t sum = 0;
    for (int column : support) {
        const uint64_t mixed = (static_cast<uint64_t>(column) + 1) * UINT64_C(0x9E3779B97F4A7C15);
        sum += mixed ^ (mixed >> 32);
    }
    return sum * UINT64_C(0xBF58476D1CE4E5B9);
}

}  // namespace

MoveTables::MoveTables(SparseLines lines, int num_columns)
    : moves(std::move(lines)), moves_of_column(moves.transposed(num_columns)) {
    std::vector<int> pair_offsets{0}, pair_moves;
    std::vector<int> count(num_columns, 0), found;
    // calls act(d, move) for every other column d of every move of column c
    const auto each_pair = [&](int c, const auto& act) {
        for (int move : moves_of_column[c])
            for (int d : moves[move])
                if (d != c) act(d, move);
    };
    for (int c = 0; c < num_columns; ++c) {
        partner_offsets.push_back(static_cast<int>(partners.size()));
        found.clear();
        each_pair(c, [&](int d, int) {
            if (count[d]++ == 0) found.push_back(d);
        });
        std::sort(found.begin(), found.end());
        size_t begin = partners.size();  // of the bitmap being made
        const auto add = [&](int d, int pair) {
            const auto place = static_cast<uint32_t>(d / 64);
            if (partners.size() == begin || partners.back().place != place)
                partners.push_back({0, place, pair});
            partners.back().columns |= uint64_t{1} << (d % 64);
        };
        const auto later = std::upper_bound(found.begin(), found.end(), c);
        for (auto it = found.begin(); it != later; ++it) add(*it, -1);
        later_offsets.push_back(static_cast<int>(partners.size()));
        begin = partners.size();
        for (auto it = later; it != found.end(); ++it) {
            const int d = *it, first_move = pair_offsets.back();
            add(d, static_cast<int>(pair_offsets.size()) - 1);
            pair_offsets.push_back(first_move + count[d]);
            count[d] = first_move;  // the place of the next move of this pair
        }
        pair_moves.resize(pair_offsets.back());
        each_pair(c, [&](int d, int move) {
            if (d > c) pair_moves[count[d]++] = move;
        });
        for (int d : found) count[d] = 0;
    }
    partner_offsets.push_back(static_cast<int>(partners.size()));
    moves_of_pair = SparseLines(std::move(pair_offsets), std::move(pair_moves));
}

std::span<const int> MoveTables::moves_with(int c, int d) const {
    const Partners* block = partners.data() + later_offsets[c];
    while (block->place != static_cast<uint32_t>(d / 64)) ++block;
    const uint64_t before = (uint64_t{1} << (d % 64)) - 1;
    return moves_of_pair[block->first_pair + std::popcount(block->columns & before)];
}

GreedyDescent::GreedyDescent(const MoveTables& tables, const std::vector<Cost>& weights)
    : tables_(&tables),
      weights_(&weights),
      lone_moves_(tables.moves_of_column.offset(tables.moves_of_column.size())),
      num_lone_(weights.size()),
      word_((weights.size() + 63) / 64, 0) {
    weights_changed();
}

void GreedyDescent::weights_changed() {
    const std::vector<Cost>& weights = *weights_;
    // with a negative weight the lowered word would depend on the words lowered before
    if (std::any_of(weights.begin(), weights.end(), [](Cost weight) { return weight < 0; }))
        throw std::invalid_argument("weights must not be negative");
    // what is known about the last words holds for the old weights
    for (int column : word_support_) word_[column >> 6] = 0;
    word_support_.clear();
    for (Remembered& slot : remembered_) slot.given.clear();
    std::fill(num_lone_.begin(), num_lone_.end(), kUnknown);
}

std::span<const int> GreedyDescent::lone_moves(int column) {
    int* const lone = lone_moves_.data() + tables_->moves_of_column.offset(column);
    int& count = num_lone_[column];
    if (count == kUnknown) {
        count = 0;
        for (int move : tables_->moves_of_column[column]) {
            Cost total = 2 * (*weights_)[column];
            for (int other : tables_->moves[move]) total -= (*weights_)[other];
            if (total > 0) lone[count++] = move;
        }
    }
    return {lone, static_cast<size_t>(count)};
}

Cost GreedyDescent::gain(int move) const {
    Cost total = 0;
    for (int column : tables_->moves[move])
        total += in_word(column) ? (*weights_)[column] : -(*weights_)[column];
    return total;
}

void GreedyDescent::push_positive(int move) {
    const Cost now = gain(move);
    if (now <= 0) return;
    heap_.push_back({now, move});
    std::push_heap(heap_.begin(), heap_.end(), heap_lower);
}

// A move that meets several of the columns is pushed several times, which is harmless as the
// entries are equal.
void GreedyDescent::push_raised(std::span<const int> changed) {
    for (int column : changed) {
        if (!in_word(column)) continue;
        for (int move : lone_moves(column)) push_positive(move);
        tables_->for_each_partner(column, word_.data(), [&](int, std::span<const int> moves) {
            for (int move : moves) push_positive(move);
        });
    }
}

void GreedyDescent::apply(int move) {
    applied_.push_back(move);
    for (int column : tables_->moves[move]) flip(column);
    push_raised(tables_->moves[move]);
}

void GreedyDescent::collect_support(std::span<const uint8_t> word) {
    support_.clear();
    for (size_t column = 0; column < word.size(); ++column)
        if (word[column]) support_.push_back(static_cast<int>(column));
}

void GreedyDescent::change_word(std::span<const int> support) {
    list_.clear();
    for (int column : support)
        if (!in_word(column)) list_.push_back(column);
    for (int column : word_support_) word_[column >> 6] = 0;
    for (int column : support) word_[column >> 6] |= uint64_t{1} << (column & 63);
    push_raised(list_);
}

void GreedyDescent::descend() {
    while (!heap_.empty()) {
        const Entry top = heap_.front();
        std::pop_heap(heap_.begin(), heap_.end(), heap_lower);
        heap_.pop_back();
        // the word may have changed since; a gain that grew has an entry of its own
        if (gain(top.move) == top.gain)
            apply(top.move);
        else
            push_positive(top.move);
    }
}

void GreedyDescent::update_support(std::vector<int>& support) {
    list_.clear();
    for (int move : applied_)
        list_.insert(list_.end(), tables_->moves[move].begin(), tables_->moves[move].end());
    std::sort(list_.begin(), list_.end());
    // the columns outside the applied moves stayed; the others are in the word or not
    merged_.clear();
    const size_t size = support.size(), touched = list_.size();
    for (size_t i = 0, j = 0; i < size || j < touched;) {
        if (j == touched || (i < size && support[i] < list_[j])) {
            merged_.push_back(support[i++]);
            continue;
        }
        const int column = list_[j];
        while (j < touched && list_[j] == column) ++j;
        i += i < size && support[i] == column;
        if (in_word(column)) merged_.push_back(column);
    }
    support.swap(merged_);
}

bool GreedyDescent::lower(std::vector<int>& support) {
    change_word(support);
    applied_.clear();
    descend();
    const bool changed = !applied_.empty();
    if (changed) update_support(support);
    word_support_.assign(support.begin(), support.end());
    return changed;
}

void GreedyDescent::greedy_descent(std::span<uint8_t> word) {
    if (empty()) return;
    collect_support(word);
    if (!lower(support_)) return;
    // every changed column is in an applied move
    for (int move : applied_)
        for (int column : tables_->moves[move]) word[column] = in_word(column);
}

Cost GreedyDescent::descend_support(std::vector<int>& supp) {
    if (!empty() && !supp.empty()) {
        if (remembered_.empty()) remembered_.resize(size_t{1} << kRememberedBits);
        const uint64_t hash = hash_of(supp);
        Remembered& slot = remembered_[hash >> (64 - kRememberedBits)];
        if (slot.hash == hash && slot.given == supp) {
            supp = slot.lowered;
        } else {
            // no support matches an empty one, so an exception in lower() leaves no slot that
            // matches with a stale word
            slot.given.clear();
            slot.lowered = supp;
            lower(supp);
            slot.given.swap(slot.lowered);
            slot.lowered = supp;
            slot.hash = hash;
        }
    }
    Cost cost = 0;
    for (int column : supp) cost += (*weights_)[column];
    return cost;
}

}  // namespace feed
