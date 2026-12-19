#include "information_set.hpp"

#include <algorithm>
#include <bit>
#include <numeric>

namespace feed {

InformationSetBuilder::InformationSetBuilder(const SparseLines& columns, int num_rows)
    : columns_(columns),
      num_rows_(num_rows),
      num_words_(words_for(num_rows)),
      has_leading_(num_rows),
      basis_vectors_(static_cast<size_t>(num_rows) * num_words_),
      basis_combinations_(static_cast<size_t>(num_rows) * num_words_),
      mask_words_(words_for(num_words_)),
      nonzero_words_(static_cast<size_t>(num_rows) * mask_words_),
      holders_(static_cast<size_t>(num_rows) * num_words_),
      holders_stamp_(num_rows, 0),
      order_(columns.size()),
      vector_(num_words_),
      touched_(mask_words_) {
    InformationSet any;
    build(std::vector<uint8_t>(num_rows, 0), std::vector<double>(columns.size(), 0.0), nullptr, any,
          0);
    rank_ = static_cast<int>(any.pivots.size());
}

bool InformationSetBuilder::reduces_to_zero(Word* vector, Word* combination) const {
    for (int lane = num_words_ - 1; lane >= 0; --lane) {
        while (vector[lane] != 0) {
            const int leading = kWordBits * lane + kWordBits - 1 - std::countl_zero(vector[lane]);
            if (!has_leading_[leading]) return false;
            const size_t offset = static_cast<size_t>(leading) * num_words_;
            xor_into(vector, &basis_vectors_[offset], lane + 1);  // no bits above the leading one
            xor_into(combination, &basis_combinations_[offset], num_words_);
        }
    }
    return true;
}

Word* InformationSetBuilder::holders_of(int row) {
    Word* holders = &holders_[static_cast<size_t>(row) * num_words_];
    if (holders_stamp_[row] != stamp_) {
        holders_stamp_[row] = stamp_;
        std::fill_n(holders, num_words_, 0);
    }
    return holders;
}

bool InformationSetBuilder::inserts_as_pivot(int column, int new_pivot) {
    const int M = mask_words_;
    for_each_bit(touched_.data(), M, [&](int w) { vector_[w] = 0; });
    std::fill(touched_.begin(), touched_.end(), 0);
    used_.clear();
    for (int row : columns_[column]) {
        flip_bit(vector_.data(), row);
        touched_[row / kWordBits / kWordBits] |= Word{1} << (row / kWordBits % kWordBits);
        if (has_leading_[row]) used_.push_back(row);
    }
    // The basis is fully reduced: basis vector r is zero on every other leading row. So the
    // leading rows to clear are those the column meets, and what remains is zero on all of them.
    for (int row : used_) {
        const Word* basis = &basis_vectors_[static_cast<size_t>(row) * num_words_];
        const Word* nonzero = &nonzero_words_[static_cast<size_t>(row) * M];
        for_each_bit(nonzero, M, [&](int w) { vector_[w] ^= basis[w]; });
        for (int i = 0; i < M; ++i) touched_[i] |= nonzero[i];
    }
    int lane = -1;  // the last nonzero word
    for (int i = M - 1; i >= 0 && lane < 0; --i) {
        for (Word x = touched_[i]; x != 0 && lane < 0;) {
            const int top = kWordBits - 1 - std::countl_zero(x);
            if (vector_[kWordBits * i + top] != 0) lane = kWordBits * i + top;
            x ^= Word{1} << top;
        }
    }
    if (lane < 0) return false;

    const int leading = kWordBits * lane + kWordBits - 1 - std::countl_zero(vector_[lane]);
    const size_t offset = static_cast<size_t>(leading) * num_words_;
    // the expressions in pivots have no bits past the new pivot
    const int combination_words = words_for(new_pivot + 1);
    Word* combination = &basis_combinations_[offset];
    std::fill_n(combination, num_words_, 0);
    for (int row : used_)
        xor_into(combination, &basis_combinations_[static_cast<size_t>(row) * num_words_],
                 combination_words);
    flip_bit(combination, new_pivot);
    Word* vector = &basis_vectors_[offset];
    std::copy(vector_.begin(), vector_.end(), vector);
    Word* nonzero = &nonzero_words_[static_cast<size_t>(leading) * M];
    std::fill_n(nonzero, M, 0);
    vector_words_.clear();
    for_each_bit(touched_.data(), M, [&](int w) {
        if (vector[w] == 0) return;
        flip_bit(nonzero, w);
        vector_words_.push_back(w);
    });
    // Keep the basis fully reduced: clear the new leading row from the basis vectors that have
    // it, its holders, by adding the new vector to them. Only basis vectors with a higher leading
    // row can have it, so the holders start at word `lane`.
    const Word* cleared = holders_of(leading);
    for (int block = lane; block < num_words_; ++block) {
        for (Word x = cleared[block]; x != 0; x &= x - 1) {
            const int other = kWordBits * block + std::countr_zero(x);
            Word* other_vector = &basis_vectors_[static_cast<size_t>(other) * num_words_];
            Word* other_nonzero = &nonzero_words_[static_cast<size_t>(other) * M];
            for (int w : vector_words_) {
                other_vector[w] ^= vector[w];
                const bool marked = (other_nonzero[w / kWordBits] >> (w % kWordBits)) & 1;
                if (marked != (other_vector[w] != 0)) flip_bit(other_nonzero, w);
            }
            xor_into(&basis_combinations_[static_cast<size_t>(other) * num_words_], combination,
                     combination_words);
        }
    }
    // so the cleared vectors flip every other row of the new vector, which the new vector holds
    for (int w : vector_words_) {
        for (Word x = vector[w]; x != 0; x &= x - 1) {
            const int row = kWordBits * w + std::countr_zero(x);
            if (row == leading) continue;
            Word* holders = holders_of(row);
            xor_into(holders + lane, cleared + lane, num_words_ - lane);
            flip_bit(holders, leading);
        }
    }
    // no basis vector gets this leading row again, so its holders are no longer kept
    has_leading_[leading] = 1;
    return true;
}

void InformationSetBuilder::sort_by_llr(std::span<const double> llrs) {
    // Stable LSD radix sort on an order-preserving integer image of the LLRs: the same order as
    // std::stable_sort with <, as -0.0 is mapped to +0.0 (they compare equal).
    const size_t n = order_.size();
    keys_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const double value = llrs[i] == 0.0 ? 0.0 : llrs[i];
        const uint64_t bits = std::bit_cast<uint64_t>(value);
        keys_[i] = (bits >> 63) ? ~bits : bits | (uint64_t{1} << 63);
    }
    std::iota(order_.begin(), order_.end(), 0);
    spare_order_.resize(n);
    for (int shift = 0; shift < 64; shift += 8) {
        size_t counts[257] = {};
        for (int column : order_) ++counts[((keys_[column] >> shift) & 0xff) + 1];
        if (std::any_of(counts + 1, counts + 257, [&](size_t c) { return c == n; })) continue;
        for (int b = 0; b < 256; ++b) counts[b + 1] += counts[b];
        for (int column : order_) spare_order_[counts[(keys_[column] >> shift) & 0xff]++] = column;
        order_.swap(spare_order_);
    }
}

InformationSetBuilder::Status InformationSetBuilder::build(std::span<const uint8_t> syndrome,
                                                           std::span<const double> llrs,
                                                           const CancelFlag* cancel,
                                                           InformationSet& result,
                                                           int stored_dependencies) {
    // after a build the buffer of the combinations is the one the previous result had
    basis_combinations_.resize(static_cast<size_t>(num_rows_) * num_words_);
    std::fill(has_leading_.begin(), has_leading_.end(), 0);
    ++stamp_;
    std::fill(vector_.begin(), vector_.end(), 0);
    std::fill(touched_.begin(), touched_.end(), 0);
    result.num_words = num_words_;
    result.pivots.clear();
    result.free_columns.clear();

    sort_by_llr(llrs);
    for (int column : order_) {
        if (static_cast<int>(result.pivots.size()) == rank_) {  // all later columns are free
            result.free_columns.push_back(column);
            continue;
        }
        if (cancelled(cancel)) return Status::kCancelled;
        if (inserts_as_pivot(column, static_cast<int>(result.pivots.size())))
            result.pivots.push_back(column);
        else
            result.free_columns.push_back(column);
    }

    if (cancelled(cancel)) return Status::kCancelled;
    std::fill(vector_.begin(), vector_.end(), 0);
    for (int row = 0; row < num_rows_; ++row)
        if (syndrome[row]) flip_bit(vector_.data(), row);
    result.center.assign(num_words_, 0);
    const bool solved = reduces_to_zero(vector_.data(), result.center.data());

    // In a fully reduced basis, the combination of leading row r is the solution for the unit
    // vector of r. The set takes the combinations; the next build reuses the set's old buffer.
    result.columns_ = &columns_;
    result.has_leading_ = has_leading_;
    std::swap(result.row_combinations_, basis_combinations_);
    result.combination_offsets_.assign(num_rows_ + 1, 0);
    result.combination_words_.clear();
    for (int row = 0; row < num_rows_; ++row) {
        if (has_leading_[row]) {
            const Word* combination =
                &result.row_combinations_[static_cast<size_t>(row) * num_words_];
            for (int w = 0; w < num_words_; ++w)
                if (combination[w] != 0) result.combination_words_.push_back(w);
        }
        result.combination_offsets_[row + 1] = static_cast<int>(result.combination_words_.size());
    }
    result.sparse_ = 8 * result.combination_words_.size() <=
                     result.pivots.size() * static_cast<size_t>(num_words_);
    result.dependencies_.clear();
    result.num_stored_ = 0;
    result.store_dependencies(stored_dependencies < 0 ? result.num_free() : stored_dependencies);
    return solved ? Status::kReady : Status::kInconsistentSyndrome;
}

void InformationSet::compute_dependency(int f, Word* out) const {
    std::fill_n(out, num_words, 0);
    for (int row : (*columns_)[free_columns[f]]) {
        if (!has_leading_[row]) continue;
        const Word* combination = &row_combinations_[static_cast<size_t>(row) * num_words];
        if (!sparse_) {
            xor_into(out, combination, num_words);
            continue;
        }
        for (int k = combination_offsets_[row]; k < combination_offsets_[row + 1]; ++k)
            out[combination_words_[k]] ^= combination[combination_words_[k]];
    }
}

void InformationSet::add_dependency(int f, Word* out, Word* touched) const {
    for (int row : (*columns_)[free_columns[f]]) {
        if (!has_leading_[row]) continue;
        const Word* combination = &row_combinations_[static_cast<size_t>(row) * num_words];
        for (int k = combination_offsets_[row]; k < combination_offsets_[row + 1]; ++k) {
            const int w = combination_words_[k];
            out[w] ^= combination[w];
            touched[w / kWordBits] |= Word{1} << (w % kWordBits);
        }
    }
}

void InformationSet::store_dependencies(int count) {
    count = std::min(count, num_free());
    if (count <= num_stored_) return;
    dependencies_.resize(static_cast<size_t>(count) * num_words);
    for (int f = num_stored_; f < count; ++f)
        compute_dependency(f, &dependencies_[static_cast<size_t>(f) * num_words]);
    num_stored_ = count;
}

}  // namespace feed
