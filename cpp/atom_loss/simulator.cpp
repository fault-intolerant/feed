#include "simulator.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "../flat_hash.hpp"
#include "team.hpp"

namespace feed::atom_loss {
namespace {

constexpr int kShots = 256;  // of one chunk

// One bit for each shot of a chunk
struct alignas(32) Bits {
    uint64_t w[4];
};
Bits operator^(const Bits& a, const Bits& b) {
    return {a.w[0] ^ b.w[0], a.w[1] ^ b.w[1], a.w[2] ^ b.w[2], a.w[3] ^ b.w[3]};
}
Bits operator&(const Bits& a, const Bits& b) {
    return {a.w[0] & b.w[0], a.w[1] & b.w[1], a.w[2] & b.w[2], a.w[3] & b.w[3]};
}
Bits operator|(const Bits& a, const Bits& b) {
    return {a.w[0] | b.w[0], a.w[1] | b.w[1], a.w[2] | b.w[2], a.w[3] | b.w[3]};
}
Bits operator~(const Bits& a) { return {~a.w[0], ~a.w[1], ~a.w[2], ~a.w[3]}; }

// xoshiro256** [Blackman and Vigna], started with splitmix64
class Random {
  public:
    explicit Random(uint64_t seed) {
        for (uint64_t& s : s_) {
            s = splitmix64(seed);
            seed += kSplitmixStep;
        }
    }
    uint64_t word() {
        const uint64_t result = std::rotl(s_[1] * 5, 7) * 9, t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = std::rotl(s_[3], 45);
        return result;
    }
    double unit() { return (double(word() >> 11) + 0.5) * 0x1.0p-53; }  // without 0 and 1
    Bits bits() { return {{word(), word(), word(), word()}}; }
    unsigned pauli1() {
        return small(one_, 2, [](unsigned v) { return v < 3; });
    }  // 0 = X, 1 = Y, 2 = Z
    unsigned pauli2() {
        return small(two_, 4, [](unsigned v) { return v != 0; });
    }  // bits: X, Z of atom 1, X, Z of atom 2

  private:
    struct Store {
        uint64_t bits = 0;
        int left = 0;
    };
    template <class Test>
    unsigned small(Store& store, int size, const Test& allowed) {
        for (;;) {
            if (!store.left) store = {word(), 64 / size};
            const unsigned v = store.bits & ((1u << size) - 1);
            store.bits >>= size;
            --store.left;
            if (allowed(v)) return v;
        }
    }
    uint64_t s_[4];
    Store one_, two_;
};

// Calls hit(item, word, bit) for every shot of every item with probability p. Draws the distances
// between the hits.
template <class Hit>
void draw(Random& random, double p, int items, const Hit& hit) {
    if (p <= 0) return;
    const double scale = p < 1 ? 1.0 / std::log1p(-p) : 0.0;
    const size_t end = size_t(items) * kShots;
    for (size_t i = 0; i < end; ++i) {
        if (p < 1) {
            const double skip = std::log(random.unit()) * scale;
            if (skip >= double(end) - double(i)) return;
            i += size_t(skip);
            if (i >= end) return;
        }
        hit(i / kShots, i / 64 % 4, uint64_t(1) << (i % 64));
    }
}

// 256 shots or fewer at the same time
class Chunk {
  public:
    Chunk(const SimCircuit& circuit, const SimResults& out)
        : c_(circuit),
          out_(out),
          z_(c_.num_qubits),
          x_(c_.num_qubits),
          lost_(c_.num_qubits),
          results_(c_.num_measurements),
          flags_(c_.num_flags),
          onsets_(out.onsets ? size_t(c_.num_qubits) * kShots : 0) {}

    void run(uint64_t seed, size_t first, int shots) {
        random_ = Random(seed);
        for (auto* all : {&z_, &x_, &lost_}) std::ranges::fill(*all, Bits{});
        std::ranges::fill(onsets_, -1);
        measured_ = flagged_ = 0;
        for (const SimInstruction& s : c_.instructions) step(s, first, shots);
        int row = 0;
        for (size_t k = 0; k < c_.num_parities.size(); ++k) {
            some_.assign(c_.num_parities[k], Bits{});
            for (Bits& sum : some_)
                for (int m : c_.parities[row++]) sum = sum ^ results_[m];
            unpack(some_, first, shots, out_.parities[k]);
        }
        unpack(flags_, first, shots, out_.flags);
    }

  private:
    void step(const SimInstruction& s, size_t first, int shots) {
        const int* const t = c_.targets.data() + s.first;
        switch (s.op) {
            case SimOp::R:
            case SimOp::RX:
                for (int i = 0; i < s.count; ++i) {
                    const int q = t[i];
                    lost_[q] = {};
                    (s.op == SimOp::R ? z_ : x_)[q] = {};
                    (s.op == SimOp::R ? x_ : z_)[q] = random_.bits();
                    if (out_.onsets) std::fill_n(&onsets_[size_t(q) * kShots], kShots, -1);
                }
                break;
            case SimOp::CX:
                for (int i = 0; i < s.count; i += 2) {
                    const int a = t[i], b = t[i + 1];
                    const Bits here = ~(lost_[a] | lost_[b]);
                    z_[b] = z_[b] ^ (z_[a] & here);
                    x_[a] = x_[a] ^ (x_[b] & here);
                }
                break;
            case SimOp::X_ERROR:
            case SimOp::Z_ERROR: {
                auto& flipped = s.op == SimOp::X_ERROR ? z_ : x_;
                draw_some(s);
                for (int i = 0; i < s.count; ++i)
                    flipped[t[i]] = flipped[t[i]] ^ (some_[i] & ~lost_[t[i]]);
                break;
            }
            case SimOp::DEPOLARIZE1:
                draw(random_, s.arg, s.count, [&](size_t i, int w, uint64_t bit) {
                    const int q = t[i];
                    if (lost_[q].w[w] & bit) return;
                    const unsigned pauli = random_.pauli1();
                    if (pauli != 2) z_[q].w[w] ^= bit;
                    if (pauli != 0) x_[q].w[w] ^= bit;
                });
                break;
            case SimOp::DEPOLARIZE2:
                draw(random_, s.arg, s.count / 2, [&](size_t i, int w, uint64_t bit) {
                    const int a = t[2 * i], b = t[2 * i + 1];
                    const bool has_a = !(lost_[a].w[w] & bit), has_b = !(lost_[b].w[w] & bit);
                    // arg2 = 1 keeps the channel on the survivor of a skipped gate.
                    if (!(has_a && has_b) && !(s.arg2 > 0 && (has_a || has_b))) return;
                    const unsigned pauli = random_.pauli2();
                    if (has_a && pauli & 1) z_[a].w[w] ^= bit;
                    if (has_a && pauli & 2) x_[a].w[w] ^= bit;
                    if (has_b && pauli & 4) z_[b].w[w] ^= bit;
                    if (has_b && pauli & 8) x_[b].w[w] ^= bit;
                });
                break;
            case SimOp::LOSS2:
                if (s.arg2 > 0) {
                    const double p = s.arg, alpha = s.arg2;
                    const double both = alpha * p + (1.0 - alpha) * (p * p),
                                 any = std::min(1.0, 2.0 * p - both);
                    draw(random_, any, s.count / 2, [&](size_t i, int w, uint64_t bit) {
                        const int a = t[2 * i], b = t[2 * i + 1];
                        const bool has_a = !(lost_[a].w[w] & bit), has_b = !(lost_[b].w[w] & bit);
                        if (!has_a && !has_b) return;
                        const double u = random_.unit() * any;
                        if (has_a && u < p) lose(a, w, bit, s.number);
                        if (has_b && (has_a ? u < both || u >= p : u < p))
                            lose(b, w, bit, s.number);
                    });
                    break;
                }
                [[fallthrough]];
            case SimOp::LOSS1:
                draw_some(s);
                for (int i = 0; i < s.count; ++i)
                    for (int w = 0; w < 4; ++w)
                        lose(t[i], w, some_[i].w[w] & ~lost_[t[i]].w[w], s.number);
                break;
            case SimOp::M:
            case SimOp::MX: {
                auto& read = s.op == SimOp::M ? z_ : x_;
                auto& other = s.op == SimOp::M ? x_ : z_;
                draw_some(s);
                for (int i = 0; i < s.count; ++i) {
                    const Bits lost = lost_[t[i]], coin = random_.bits();
                    results_[measured_++] = ((read[t[i]] ^ some_[i]) & ~lost) |
                                            (c_.random_if_lost ? coin & lost : Bits{});
                    other[t[i]] = (other[t[i]] & lost) | (random_.bits() & ~lost);
                }
                for (int i = 0; s.flags_loss && i < s.count; ++i, ++flagged_) {
                    flags_[flagged_] = lost_[t[i]];
                    for (int k = 0; out_.onsets && k < shots; ++k)
                        out_.onsets[(first + k) * c_.num_flags + flagged_] =
                            onsets_[size_t(t[i]) * kShots + k];
                }
                break;
            }
        }
    }

    // some_[i]: the shots in which target i has the error
    void draw_some(const SimInstruction& s) {
        some_.assign(s.count, Bits{});
        if (s.arg == 0.5) {
            for (Bits& b : some_) b = random_.bits();
        } else {
            draw(random_, s.arg, s.count,
                 [&](size_t i, int w, uint64_t bit) { some_[i].w[w] |= bit; });
        }
    }

    void lose(int q, int w, uint64_t bits, int number) {
        lost_[q].w[w] |= bits;
        if (out_.onsets)
            for (; bits; bits &= bits - 1)
                onsets_[size_t(q) * kShots + 64 * w + std::countr_zero(bits)] = number;
    }

    static void unpack(const std::vector<Bits>& columns, size_t first, int shots, uint8_t* out) {
        const size_t n = columns.size();
        std::vector<uint8_t> byte(n);  // for 8 shots, which makes the second loop fast
        out += first * n;
        for (int s = 0; s < shots; ++s, out += n) {
            if (s % 8 == 0)
                for (size_t i = 0; i < n; ++i)
                    byte[i] = static_cast<uint8_t>(columns[i].w[s / 64] >> (s % 64));
            for (size_t i = 0; i < n; ++i) out[i] = byte[i] >> (s % 8) & 1;
        }
    }

    const SimCircuit& c_;
    const SimResults& out_;
    Random random_{0};
    std::vector<Bits> z_, x_,
        lost_;  // by qubit: what a readout in Z and in X would give, and whether the atom is lost
    std::vector<Bits> results_, flags_, some_;
    std::vector<int32_t> onsets_;  // by qubit and shot
    int measured_ = 0, flagged_ = 0;
};

}  // namespace

void SimCircuit::check() const {
    const auto need = [](bool good) {
        if (!good) throw std::invalid_argument("the circuit has numbers out of range");
    };
    int measured = 0, flagged = 0;
    for (const SimInstruction& s : instructions) {
        need(s.op >= SimOp::R && s.op <= SimOp::MX && s.first >= 0 && s.count >= 0 &&
             s.first + s.count <= static_cast<int>(targets.size()));
        const bool pairs = s.op == SimOp::CX || s.op == SimOp::DEPOLARIZE2 || s.op == SimOp::LOSS2;
        need(!pairs || s.count % 2 == 0);
        if (s.op == SimOp::M || s.op == SimOp::MX) {
            measured += s.count;
            flagged += s.flags_loss ? s.count : 0;
        }
    }
    need(measured == num_measurements && flagged == num_flags);
    for (int q : targets) need(0 <= q && q < num_qubits);
    need(num_parities[0] + num_parities[1] + num_parities[2] == parities.size());
    for (int row = 0; row < parities.size(); ++row)
        for (int m : parities[row]) need(0 <= m && m < num_measurements);
}

void simulate(const SimCircuit& circuit, int shots, uint64_t seed, int threads,
              const SimResults& out, const std::function<bool()>& keep_going) {
    const int chunks = shots / kShots + (shots % kShots != 0);
    Team team(std::min(threads, chunks));
    std::vector<Chunk> members(team.size(), Chunk(circuit, out));
    std::atomic<bool> stop = false;
    team.run(chunks, [&](int m, int i) {
        if (m == 0 && !stop && !keep_going()) stop = true;
        if (stop) return;
        members[m].run(seed ^ (uint64_t(i) * 0xD1B54A32D192ED03ULL), size_t(i) * kShots,
                       std::min(kShots, shots - i * kShots));
    });
}

}  // namespace feed::atom_loss
