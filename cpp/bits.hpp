#pragma once
#include <bit>
#include <cstdint>
#include <span>
#include <vector>

namespace feed {

/// Bit vectors are little-endian sequences of 64-bit words: bit i lives in word i / 64.
using Word = uint64_t;
inline constexpr int kWordBits = 64;

/// The words of a cache line, aligned to it.
inline constexpr int kBlockWords = 8;
struct alignas(kBlockWords * sizeof(Word)) WordBlock {
    Word words[kBlockWords];
};
/// The words of consecutive blocks; null if there are none.
inline Word* words_of(std::vector<WordBlock>& blocks) {
    return blocks.empty() ? nullptr : blocks.data()->words;
}
inline const Word* words_of(const std::vector<WordBlock>& blocks) {
    return blocks.empty() ? nullptr : blocks.data()->words;
}

inline int words_for(int num_bits) { return (num_bits + kWordBits - 1) / kWordBits; }
inline void flip_bit(Word* v, int i) { v[i / kWordBits] ^= Word{1} << (i % kWordBits); }

inline void xor_into(Word* target, const Word* source, int num_words) {
    for (int t = 0; t < num_words; ++t) target[t] ^= source[t];
}

/// Call visit(i) for every set bit i, in increasing order.
template <typename Visitor>
inline void for_each_bit(const Word* v, int num_words, Visitor visit) {
    for (int t = 0; t < num_words; ++t)
        for (Word rest = v[t]; rest != 0; rest &= rest - 1)
            visit(kWordBits * t + std::countr_zero(rest));
}

}  // namespace feed
