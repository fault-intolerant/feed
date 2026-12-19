#pragma once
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

    /// The label of every column (observable_label summed over the observables it flips).
    std::vector<Label> column_labels() const {
        std::vector<Label> labels(num_columns(), 0);
        for (int k = 0; k < observable_rows.size(); ++k)
            for (int column : observable_rows[k]) labels[column] ^= observable_label(k);
        return labels;
    }
};

struct SearchSettings {
    int pair_columns = -1;         // order 2 runs over the first so many free columns (-1: all)
    int shortlist = 12;            // candidates kept by cost, then lowered and scored
    bool degeneracy_score = true;  // otherwise candidates are scored by cost alone
    bool two_step_moves = false;
    /// Diagnostics: also record every shortlisted word before the descent
    /// (DescendedCandidate::raw_support). Changes no result.
    bool keep_raw_supports = false;
};

struct Candidate {
    std::vector<uint8_t> word;
    double score = 0.0;  // log-likelihood units; larger is better
    Label label = 0;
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
/// Orders 0 and 1 cover all free columns and order 2 the likeliest ones. The cheapest candidates
/// are lowered by the problem's moves and the one with the best score wins.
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

    /// With `shortlist`, it is overwritten with every shortlisted word after the descent, cheapest
    /// first before the descent, repeats included.
    Status search(std::span<const uint8_t> syndrome, std::span<const double> llrs, Candidate& best,
                  const CancelFlag* cancel = nullptr,
                  std::vector<DescendedCandidate>* shortlist = nullptr);

    /// Keep the information set of the last search for search_triples().
    void save_information_set();
    /// Order-3 search over the first `max_columns` free columns of the saved information set. Only
    /// words of another class than `anchor` are tested, at most `max_tested` of them. Returns the
    /// best-scoring one, or the anchor if none beats it.
    Candidate search_triples(const Candidate& anchor, int max_columns, int max_tested);

    /// Sum the degeneracy score over the moves in the order they are first met from the sorted
    /// support, rather than in ascending order. The terms are the
    /// same, but the sums can differ in the last bits and so break near-ties differently.
    void sum_degeneracy_in_support_order() { support_order_ = true; }

    /// After search(): treat `word` (of the same syndrome) as one more shortlisted word of that
    /// search, after its candidates: lower and score it (it replaces `best` if its score is
    /// higher) and append it to `shortlist` if given. Used for the hard decision of a converged BP
    /// run when searching after convergence.
    void consider(std::span<const uint8_t> word, Candidate& best,
                  std::vector<DescendedCandidate>* shortlist = nullptr) {
        word_.assign(word.begin(), word.end());
        consider_word(best, shortlist);
        best.label = label(best.word);
    }

    void greedy_descent(std::span<uint8_t> word) { moves_.greedy_descent(word); }
    double score(std::span<const uint8_t> word);
    Label label(std::span<const uint8_t> word) const;
    int rank() const { return builder_.rank(); }
    int num_rows() const { return num_rows_; }
    int num_columns() const { return num_columns_; }

  private:
    struct Pair;
    struct Triple;

    template <typename PivotCost>
    std::vector<Pair> cheapest_pairs(const PivotCost& cost, const CancelFlag* cancel) const;
    template <typename PivotCost>
    std::vector<Triple> cheapest_triples(const PivotCost& cost, const InformationSet& set,
                                         std::span<const Label> classes, Label anchor_class,
                                         int max_columns, int max_tested) const;
    /// Write the physical word with the given pivots and free columns into word_.
    void expand(const InformationSet& set, std::span<const int> free_indices);
    /// Lower and score word_; replace `best` if better. Append the lowered word to `shortlist`
    /// if given.
    void consider_word(Candidate& best, std::vector<DescendedCandidate>* shortlist = nullptr);
    /// Logical classes of the first `count` free columns (count <= set.num_stored()).
    std::vector<Label> free_classes(const InformationSet& set, int count) const;
    Cost weight_of_free(const InformationSet& set, int f) const {
        return weights_[set.free_columns[f]];
    }

    int num_rows_, num_columns_;
    SearchSettings settings_;
    std::vector<Cost> weights_;  // of the priors
    std::vector<Label> column_labels_;
    bool uniform_weights_;
    bool support_order_ = false;
    InformationSetBuilder builder_;
    std::shared_ptr<const MoveTables> move_tables_;  // referred to by moves_
    GreedyDescent moves_;

    InformationSet current_, saved_;
    TabulatedPivotCost tabulated_cost_;
    std::vector<uint8_t> word_;  // scratch
    // lowered words scored in the current search: a repeated word has the same score
    std::vector<std::vector<uint8_t>> scored_;
    std::vector<Word> combination_;  // scratch
    std::vector<Word> dependency_;   // scratch
    std::vector<int> support_;       // scratch
};

}  // namespace feed
