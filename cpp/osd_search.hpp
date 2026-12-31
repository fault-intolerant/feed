#pragma once
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "cancel.hpp"
#include "greedy_descent.hpp"
#include "information_set.hpp"
#include "pivot_cost.hpp"
#include "sparse_lines.hpp"

namespace feed {

/// Logical class of a word: a linear 64-bit fingerprint of the observables it flips, the XOR of
/// observable_label(k) over them. Observable k < 64 contributes bit k, so with at most 64
/// observables a label is the packed observables themselves and labels are equal exactly when the
/// classes are. Each further observable contributes a fixed pseudorandom 64-bit vector, so two
/// different classes get the same label with probability 2^-64 (the estimator already identifies
/// words by 64-bit hashes of their supports). Compute exact observables from the word if needed.
using Label = uint64_t;
/// Observables represented exactly by labels.
inline constexpr int kExactLabelObservables = 64;

/// The contribution of observable k to labels.
inline Label observable_label(int k) {
    if (k < kExactLabelObservables) return Label{1} << k;
    // splitmix64 of k: a fixed pseudorandom vector, the same on every platform
    uint64_t z = static_cast<uint64_t>(k) * UINT64_C(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

/// The decoding problem: D e = s, observables O e, column weights log((1 - p) / p) >= 0, and moves
/// that leave both D e and O e unchanged (DEM stabilizers; possibly none).
struct Problem {
    int num_rows = 0;
    SparseLines columns;          // of D
    SparseLines observable_rows;  // of O, any number of them
    SparseLines moves;
    std::vector<double> priors;

    int num_columns() const { return static_cast<int>(priors.size()); }

    std::vector<Cost> column_weights() const {
        std::vector<Cost> weights;
        weights.reserve(priors.size());
        for (double p : priors) weights.push_back(to_cost(std::log((1 - p) / p)));
        return weights;
    }
    /// The label of every column (observable_label summed over the observables it flips).
    std::vector<Label> column_labels() const {
        std::vector<Label> labels(num_columns(), 0);
        for (int k = 0; k < observable_rows.size(); ++k)
            for (int column : observable_rows[k]) labels[column] ^= observable_label(k);
        return labels;
    }
};

struct SearchSettings {
    int pair_columns = -1;  // order 2 runs over the first so many free columns (-1: all)
    int shortlist = 12;     // candidates kept by cost, then lowered
    /// Diagnostics: also record every shortlisted word before the descent
    /// (DescendedCandidate::raw_support). Changes no result.
    bool keep_raw_supports = false;
    int single_columns = -1;  // order 1 likewise (at least the paired columns; -1: all)
};

/// A shortlisted word after the descent: its sorted support, cost and logical class. With
/// SearchSettings::keep_raw_supports, raw_support is the sorted support of the same word before
/// the descent (otherwise empty).
struct DescendedCandidate {
    std::vector<int> support;
    Cost cost = 0;
    Label label = 0;
    std::vector<int> raw_support;
};

/// Ordered-statistics search around a BP posterior.
///
/// Order 0 is the word without free columns, order 1 flips one of the first single_columns free
/// columns and order 2 two of the first pair_columns (-1: all). The cheapest candidates are
/// lowered by the problem's moves.
class OsdSearch {
  public:
    using Status = InformationSetBuilder::Status;

    OsdSearch(const Problem& problem, const SearchSettings& settings);
    /// The same, descending with `moves`, the tables of problem.moves, which other objects may
    /// share.
    OsdSearch(const Problem& problem, const SearchSettings& settings,
              std::shared_ptr<const MoveTables> moves);
    OsdSearch(const OsdSearch&) = delete;
    OsdSearch& operator=(const OsdSearch&) = delete;

    /// Overwrites `shortlist` with every shortlisted word after the descent, cheapest first before
    /// the descent, repeats included.
    Status search(std::span<const uint8_t> syndrome, std::span<const double> llrs,
                  std::vector<DescendedCandidate>& shortlist, const CancelFlag* cancel = nullptr);

    /// From now on the columns cost so much, instead of the weights of the problem.
    void set_weights(std::span<const float> weights);

    void greedy_descent(std::span<uint8_t> word) { moves_.greedy_descent(word); }
    /// Greedy descent of a sorted support in place; fills cost and label.
    void lower(DescendedCandidate& word);
    double score(std::span<const uint8_t> word) const;
    Label label(std::span<const uint8_t> word) const;
    int rank() const { return builder_.rank(); }
    int num_rows() const { return num_rows_; }
    int num_columns() const { return num_columns_; }

  private:
    struct Pair;

    template <typename PivotCost>
    std::vector<Pair> cheapest_pairs(PivotCost& cost, const CancelFlag* cancel) const;
    /// Write the sorted support of the physical word with the given free columns into support_.
    void expand(const InformationSet& set, std::span<const int> free_indices);
    Cost weight_of_free(const InformationSet& set, int f) const {
        return weights_[set.free_columns[f]];
    }

    int num_rows_, num_columns_;
    SearchSettings settings_;
    std::vector<Cost> weights_;  // of the priors, or the last ones of set_weights
    std::vector<Label> column_labels_;
    bool uniform_weights_;
    InformationSetBuilder builder_;
    std::shared_ptr<const MoveTables> move_tables_;  // referred to by moves_
    GreedyDescent moves_;

    InformationSet current_;
    TabulatedPivotCost tabulated_cost_;
    std::vector<Word> combination_;  // scratch
    std::vector<Word> dependency_;   // scratch
    std::vector<Word> columns_;      // scratch: bitmap of columns, all zero between calls
    std::vector<int> support_;       // scratch: the word of expand()
};

}  // namespace feed
