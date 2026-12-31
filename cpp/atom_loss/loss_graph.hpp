#pragma once
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace feed::atom_loss {

/// The compiled circuit: both detector graphs, the first sector in front, and the loss sites of
/// every atom. The arrays are borrowed from a LossGraphArrays.
///
/// An epoch is an atom from its reset to the readout that says whether it is lost. Its number is
/// that of the loss flag. A time block holds the loss sites of an epoch in their order, then
/// survival. A mask is a column that the loss of an atom can make random.
struct LossGraph {
    int n_primary, n_cols, n_checks, n_epochs, n_pairs, n_primary_checks;
    const int *row_offsets, *row_cols;
    const int *col_offsets, *col_rows;
    const int *time_offsets, *partners;  // for each site the other atom of the gate and its site,
                                         // or -1
    const double *time_prior, *ratios;   // time_prior: the probabilities of all sites together with
                                         // a flag that is not raised, then with a raised one
    const int *mask_offsets, *mask_cols, *active_offsets, *active_slots;
    const int* guard_sources;    // for each mask the atom that its random bit comes from and its
                                 // first site, or -1
    const double* private_bias;  // of the faults that flip this column alone, as E[(-1)^bit]
    const int* pair_cols;        // a column of each sector that one fault flips
    const double* pair_bias;
};

/// Owns the arrays of a LossGraph.
struct LossGraphArrays {
    int n_primary = 0, n_primary_checks = 0;
    std::vector<int> row_offsets, row_cols, col_offsets, col_rows, time_offsets, partners;
    std::vector<double> time_prior, ratios;
    std::vector<int> mask_offsets, mask_cols, active_offsets, active_slots, guard_sources;
    std::vector<double> private_bias;
    std::vector<int> pair_cols;
    std::vector<double> pair_bias;

    /// Throws std::invalid_argument if the lengths do not fit together.
    LossGraph view() const {
        const size_t cols = private_bias.size(), pairs = pair_bias.size();
        const size_t sites = time_prior.size() / 2, masks = mask_cols.size();
        const auto ends_at = [](const std::vector<int>& offsets, size_t end) {
            return !offsets.empty() && offsets.back() == static_cast<int>(end);
        };
        if (!ends_at(row_offsets, row_cols.size()) || !ends_at(col_offsets, col_rows.size()) ||
            col_offsets.size() != cols + 1 || !ends_at(time_offsets, sites) ||
            time_prior.size() != 2 * sites || partners.size() != 2 * sites ||
            ratios.size() != 3 * sites || !ends_at(mask_offsets, masks) ||
            mask_offsets.size() != time_offsets.size() || active_offsets.size() != masks + 1 ||
            !ends_at(active_offsets, active_slots.size()) || guard_sources.size() != 2 * masks ||
            pair_cols.size() != 2 * pairs)
            throw std::invalid_argument("the arrays of the loss graph do not fit together");
        return {n_primary,
                static_cast<int>(cols),
                static_cast<int>(row_offsets.size()) - 1,
                static_cast<int>(time_offsets.size()) - 1,
                static_cast<int>(pairs),
                n_primary_checks,
                row_offsets.data(),
                row_cols.data(),
                col_offsets.data(),
                col_rows.data(),
                time_offsets.data(),
                partners.data(),
                time_prior.data(),
                ratios.data(),
                mask_offsets.data(),
                mask_cols.data(),
                active_offsets.data(),
                active_slots.data(),
                guard_sources.data(),
                private_bias.data(),
                pair_cols.data(),
                pair_bias.data()};
    }
};

}  // namespace feed::atom_loss
