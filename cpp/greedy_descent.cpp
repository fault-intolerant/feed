#include "greedy_descent.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

namespace feed {

namespace {

bool lower(Cost gain_a, int move_a, Cost gain_b, int move_b) {
    return gain_a < gain_b || (gain_a == gain_b && move_a > move_b);
}

/// log1p(exp(-total)): the degeneracy score of an absent flip of a move of this total weight.
double flip_floor_of(Cost total) { return std::log1p(std::exp(-from_cost(total))); }

}  // namespace

GreedyDescent::GreedyDescent(SparseLines moves, std::vector<Cost> column_weights, bool two_step)
    : owned_(std::make_unique<Owned>()), two_step_(two_step) {
    owned_->moves_of_column = moves.transposed(static_cast<int>(column_weights.size()));
    owned_->moves = std::move(moves);
    owned_->weights = std::move(column_weights);
    moves_ = &owned_->moves;
    moves_of_column_ = &owned_->moves_of_column;
    weights_ = &owned_->weights;
    init_tables(static_cast<int>(weights_->size()));
}

GreedyDescent::GreedyDescent(const SparseLines& moves, const SparseLines& moves_of_col,
                             const std::vector<Cost>& weights, int ncol, bool two_step)
    : moves_(&moves), moves_of_column_(&moves_of_col), weights_(&weights), two_step_(two_step) {
    init_tables(ncol);
}

void GreedyDescent::init_tables(int num_columns) {
    const int num_moves = moves_->size();
    // flip_floor_ (degeneracy score) is made at its first use: the estimator only descends
    total_.assign(num_moves, 0);
    for (int move = 0; move < num_moves; ++move)
        for (int column : (*moves_)[move]) total_[move] += (*weights_)[column];
    tallies_.assign(num_moves, Tally{0, 0, 0});
    marks_.assign((num_moves + 63) / 64, 0);
    active_.assign(num_columns, 0);
}

uint32_t GreedyDescent::next_epoch() {
    if (++epoch_ == 0) {
        for (Tally& tally : tallies_) tally.epoch = 0;
        epoch_ = 1;
    }
    return epoch_;
}

void GreedyDescent::ensure_flip_floor() {
    if (!flip_floor_.empty() || total_.empty()) return;
    flip_floor_.resize(total_.size());
    for (size_t move = 0; move < total_.size(); ++move)
        flip_floor_[move] = flip_floor_of(total_[move]);
}

Cost GreedyDescent::gain(const uint8_t* word, int move) const {
    Cost total = 0;
    for (int column : (*moves_)[move])
        total += word[column] ? (*weights_)[column] : -(*weights_)[column];
    return total;
}

void GreedyDescent::apply(uint8_t* word, int move) const {
    for (int column : (*moves_)[move]) word[column] ^= 1;
}

void GreedyDescent::collect_support(std::span<const uint8_t> word) {
    support_.clear();
    for (size_t column = 0; column < word.size(); ++column)
        if (word[column]) support_.push_back(static_cast<int>(column));
}

void GreedyDescent::collect_touching(std::span<const int> support) {
    touching_.clear();
    for (int column : support)
        for (int move : (*moves_of_column_)[column])
            marks_[move >> 6] |= uint64_t{1} << (move & 63);
    for (size_t t = 0; t < marks_.size(); ++t) {
        for (uint64_t rest = marks_[t]; rest != 0; rest &= rest - 1)
            touching_.push_back(static_cast<int>(64 * t) + std::countr_zero(rest));
        marks_[t] = 0;
    }
}

void GreedyDescent::descend(uint8_t* word, std::span<const int> support) {
    const SparseLines& moves = *moves_;
    const SparseLines& moves_of_column = *moves_of_column_;
    const std::vector<Cost>& weights = *weights_;
    const auto heap_lower = [](const Entry& a, const Entry& b) {
        return lower(a.gain, a.move, b.gain, b.move);
    };
    const auto push = [&](int move, const Tally& tally) {
        const Cost g = 2 * tally.active - total_[move];
        if (tally.hits == 0 || g <= 0) return;
        heap_.push_back({g, move});
        std::push_heap(heap_.begin(), heap_.end(), heap_lower);
    };

    // tallies of the moves meeting the word; the others have no column in it
    const uint32_t epoch = next_epoch();
    touching_.clear();
    for (int column : support) {
        for (int move : moves_of_column[column]) {
            Tally& tally = tallies_[move];
            if (tally.epoch != epoch) {
                tally = {epoch, 0, 0};
                touching_.push_back(move);
            }
            ++tally.hits;
            tally.active += weights[column];
        }
    }
    heap_.clear();
    for (int move : touching_) push(move, tallies_[move]);

    while (!heap_.empty()) {
        const Entry top = heap_.front();
        std::pop_heap(heap_.begin(), heap_.end(), heap_lower);
        heap_.pop_back();
        const Tally& current = tallies_[top.move];
        if (current.hits == 0 || 2 * current.active - total_[top.move] != top.gain)
            continue;  // outdated gain
        applied_.push_back(top.move);
        for (int column : moves[top.move]) {
            word[column] ^= 1;
            const int hit = word[column] ? 1 : -1;
            const Cost weight = word[column] ? weights[column] : -weights[column];
            for (int move : moves_of_column[column]) {
                Tally& tally = tallies_[move];
                if (tally.epoch != epoch) tally = {epoch, 0, 0};
                tally.hits += hit;
                tally.active += weight;
            }
        }
        // only moves meeting a flipped column change their gain; a move met twice is pushed twice,
        // which is harmless as both entries are equal
        for (int column : moves[top.move])
            for (int move : moves_of_column[column]) push(move, tallies_[move]);
    }
}

bool GreedyDescent::apply_best_pair(uint8_t* word) {
    Cost best_gain = 0;
    int best_first = -1, best_second = -1;
    for (int first : touching_) {
        const Cost first_gain = gain(word, first);
        apply(word, first);
        for (int column : (*moves_)[first]) {
            for (int second : (*moves_of_column_)[column]) {
                if (second == first) continue;
                const Cost total = first_gain + gain(word, second);
                if (total > best_gain) {
                    best_gain = total;
                    best_first = first;
                    best_second = second;
                }
            }
        }
        apply(word, first);
    }
    if (best_first < 0) return false;
    apply(word, best_first);
    apply(word, best_second);
    applied_.push_back(best_first);
    applied_.push_back(best_second);
    return true;
}

void GreedyDescent::greedy_descent(std::span<uint8_t> word) {
    if (empty()) return;
    applied_.clear();
    for (;;) {
        collect_support(word);
        descend(word.data(), support_);
        if (!two_step_) return;
        collect_support(word);
        collect_touching(support_);
        if (!apply_best_pair(word.data())) return;
    }
}

void GreedyDescent::update_support(std::vector<int>& supp) {
    if (applied_.empty()) return;
    merged_.clear();
    const auto keep = [&](int column) {
        if (active_[column] != 1) return;
        active_[column] = 2;  // listed
        merged_.push_back(column);
    };
    for (int column : supp) keep(column);
    for (int move : applied_)
        for (int column : (*moves_)[move]) keep(column);
    for (int column : merged_) active_[column] = 1;
    std::sort(merged_.begin(), merged_.end());
    supp.swap(merged_);
    applied_.clear();
}

Cost GreedyDescent::descend_support(std::vector<int>& supp) {
    if (!empty() && !supp.empty()) {
        for (int column : supp) active_[column] = 1;
        applied_.clear();
        for (;;) {
            descend(active_.data(), supp);
            update_support(supp);
            if (!two_step_) break;
            collect_touching(supp);
            if (!apply_best_pair(active_.data())) break;
            update_support(supp);
        }
        for (int column : supp) active_[column] = 0;
    }
    Cost cost = 0;
    for (int column : supp) cost += (*weights_)[column];
    return cost;
}

double GreedyDescent::degeneracy_bonus(std::span<const uint8_t> word) {
    if (empty()) return 0.0;
    ensure_flip_floor();
    collect_support(word);
    collect_touching(support_);
    double bonus = 0.0;
    for (int move : touching_)
        bonus += std::log1p(std::exp(from_cost(gain(word.data(), move)))) - flip_floor_[move];
    return bonus;
}

double GreedyDescent::sparse_degeneracy_bonus(std::span<const int> supp) {
    if (empty() || supp.empty()) return 0.0;
    ensure_flip_floor();
    const uint32_t epoch = next_epoch();
    touching_.clear();
    for (int column : supp) {
        for (int move : (*moves_of_column_)[column]) {
            Tally& tally = tallies_[move];
            if (tally.epoch != epoch) {
                tally = {epoch, 0, 0};
                touching_.push_back(move);
            }
            tally.active += (*weights_)[column];
        }
    }
    double bonus = 0.0;
    for (int move : touching_) {
        const Cost g = 2 * tallies_[move].active - total_[move];
        bonus += std::log1p(std::exp(from_cost(g))) - flip_floor_[move];
    }
    return bonus;
}

}  // namespace feed
