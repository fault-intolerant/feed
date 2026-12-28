#include "lane_bp.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#ifdef __ARM_FEATURE_SHA3
#include <arm_neon.h>
#endif

#include "clones.hpp"

// The results are the same for every instruction set and any number of lanes.
#define FEED_INLINE inline __attribute__((always_inline))
#if !defined(__x86_64__) && defined(__has_builtin)
#if __has_builtin(__builtin_reduce_add)
#define FEED_REDUCE 1  // the sign bits of the lanes in a few instructions
#endif
#endif

namespace feed {
namespace {
template <int W>
using Floats = typename LaneBP<W>::Floats;
template <int W>
using Ints = typename LaneBP<W>::Ints;
constexpr int32_t kSign = std::numeric_limits<int32_t>::min();

// How a row finds its two smallest magnitudes.
//
// Without the macros below, the magnitudes are compared as integers: a float that is not negative
// has the order of its bits, and the bits of what is not a number lie above those of all numbers,
// so the minima ignore such a magnitude. The order of the edges then does not matter, and the
// edges at odd places get minima of their own: two chains of half the length, which the processor
// follows side by side.
//
// With FEED_ELEMENTWISE the minima are instructions for floats that take a magnitude that is not a
// number for the smallest one before it, so the edges keep their order. With FEED_STRICT there are
// two chains all the same: their minima hand such a magnitude on, and the rare row that has one
// is then done again in the order of the edges.
#if defined(__aarch64__) && defined(__has_builtin)
#if __has_builtin(__builtin_elementwise_min)
#define FEED_ELEMENTWISE 1
#if __has_builtin(__builtin_elementwise_minimum) && __has_builtin(__builtin_reduce_or)
#define FEED_STRICT 1
#endif
#endif
#endif
#ifdef FEED_ELEMENTWISE
template <int W>
using Sizes = Floats<W>;
#else
template <int W>
using Sizes = Ints<W>;
#endif
template <int W>
FEED_INLINE Sizes<W> size_of(const Floats<W>& x) {
    return (Sizes<W>)((Ints<W>)x & ~(Ints<W>{} + kSign));
}
template <int W>
FEED_INLINE void take_smaller(Sizes<W>& a, const Sizes<W>& b) {
#if defined(FEED_STRICT)
    a = __builtin_elementwise_minimum(a, b);
#elif defined(FEED_ELEMENTWISE)
    a = __builtin_elementwise_min(a, b);
#else
    a = b < a ? b : a;
#endif
}
template <int W>
FEED_INLINE void take_larger(Sizes<W>& a, const Sizes<W>& b) {
#if defined(FEED_STRICT)
    a = __builtin_elementwise_maximum(a, b);
#elif defined(FEED_ELEMENTWISE)
    a = __builtin_elementwise_max(a, b);
#else
    a = a < b ? b : a;
#endif
}
#if defined(FEED_ELEMENTWISE) && !defined(FEED_STRICT)
#define FEED_ONE_CHAIN 1
#endif

/// Makes the compiler use x as it was computed: an empty piece of assembly that may change it.
/// Without it, a choice between x and another product with the same factor becomes a choice
/// between the other factors and one product, which is then inside the loop that chooses.
template <int W>
FEED_INLINE void as_computed(Floats<W>& x) {
#if defined(__x86_64__)
    if constexpr (W == 4) {
        __asm__("" : "+x"(x));
        return;
    }
#elif defined(__aarch64__)
    if constexpr (W == 4) {
        __asm__("" : "+w"(x));
        return;
    }
#endif
    __asm__("" : "+m"(x));  // in memory: not every instruction set has a register this wide
}

/// The message to an edge: `at_smallest` if the magnitude of its input is the smallest one of the
/// row, `first`, otherwise `elsewhere`; in both cases with the sign of the input as a factor.
template <int W>
FEED_INLINE Floats<W> message_to(const Floats<W>& input, const Sizes<W>& first,
                                 const Floats<W>& at_smallest, const Floats<W>& elsewhere) {
#ifdef __ARM_FEATURE_SHA3
    // Three instructions, where the compiler finds five: a comparison of magnitudes (none is below
    // the smallest one, so <= means equal), the choice, and x ^ (y & ~z) for the sign.
    Floats<W> message;
    for (size_t begin = 0; begin < sizeof(message); begin += sizeof(float32x4_t)) {
        const auto four = [begin](const auto& lanes) {
            float32x4_t x;
            std::memcpy(&x, reinterpret_cast<const char*>(&lanes) + begin, sizeof(x));
            return x;
        };
        const float32x4_t in = four(input);
        const float32x4_t others =
            vbslq_f32(vcaleq_f32(in, four(first)), four(at_smallest), four(elsewhere));
        const uint32x4_t out = vbcaxq_u32(vreinterpretq_u32_f32(others), vreinterpretq_u32_f32(in),
                                          vdupq_n_u32(~static_cast<uint32_t>(kSign)));
        std::memcpy(reinterpret_cast<char*>(&message) + begin, &out, sizeof(out));
    }
    return message;
#else
    const Floats<W> others = size_of<W>(input) == first ? at_smallest : elsewhere;
    return (Floats<W>)((Ints<W>)others ^ ((Ints<W>)input & (Ints<W>{} + kSign)));
#endif
}

/// The vector of a column, which begins `place` bytes into `columns`.
template <int W>
FEED_INLINE Floats<W>& at(Floats<W>* columns, uint32_t place) {
    return *reinterpret_cast<Floats<W>*>(reinterpret_cast<char*>(columns) + place);
}
template <int W>
FEED_INLINE const Floats<W>& at(const Floats<W>* columns, uint32_t place) {
    return *reinterpret_cast<const Floats<W>*>(reinterpret_cast<const char*>(columns) + place);
}

#ifdef FEED_STRICT
/// The two smallest magnitudes of the inputs of a row, taken in the order of its edges.
template <int W>
FEED_INLINE void smallest_in_order(const Floats<W>* inputs, int degree, Floats<W>& first,
                                   Floats<W>& second) {
    first = second = Floats<W>{} + std::numeric_limits<float>::max();
    for (int e = 0; e < degree; ++e) {
        const Floats<W> size = size_of<W>(inputs[e]);
        const Floats<W> larger = __builtin_elementwise_max(size, first);
        first = __builtin_elementwise_min(first, size);
        second = __builtin_elementwise_min(second, larger);
    }
}
#endif

/// messages: one vector per edge, of the last iteration. With kStarting, the lanes where `keep` is
/// 0 have none yet. places: of the column of every edge.
template <int W, bool kStarting>
FEED_INLINE void sweep(int num_rows, const int* row_begin, const uint32_t* places,
                       Floats<W>* all_messages, Floats<W>* posterior, const Ints<W>* syndrome,
                       const Floats<W>* scaling_of_lanes, const Ints<W>* keep_of_lanes,
                       Ints<W>* violated_of_lanes) {
    const Floats<W> scaling = *scaling_of_lanes;
    const Ints<W> keep = *keep_of_lanes;
    const Ints<W> sign_bit = Ints<W>{} + kSign;
    const Sizes<W> infinity = (Sizes<W>)(Floats<W>{} + std::numeric_limits<float>::max());
    Ints<W> violated = {};
    for (int r = 0; r < num_rows; ++r) {
        const uint32_t* place = places + row_begin[r];
        const int degree = row_begin[r + 1] - row_begin[r];
        Floats<W>* messages = all_messages + row_begin[r];
        Sizes<W> first = infinity, second = infinity;  // the two smallest input magnitudes
#ifdef FEED_ONE_CHAIN
        Sizes<W>& other_first = first;
        Sizes<W>& other_second = second;
#else
        Sizes<W> other_first = infinity, other_second = infinity;
#endif
        Ints<W> parity = syndrome[r], before = syndrome[r];
        const auto take = [&](int e, Sizes<W>& smallest, Sizes<W>& next) {
            const Floats<W> llr = at<W>(posterior, place[e]);
            const Floats<W> input =
                kStarting ? llr - (Floats<W>)((Ints<W>)messages[e] & keep) : llr - messages[e];
            messages[e] = input;  // replaced below
            before ^= (Ints<W>)llr;
            parity ^= (Ints<W>)input;
            const Sizes<W> size = size_of<W>(input);
            Sizes<W> larger = size;
            take_larger<W>(larger, smallest);
            take_smaller<W>(smallest, size);
            take_smaller<W>(next, larger);
        };
        for (int e = 0; e + 1 < degree; e += 2) {
            take(e, first, second);
            take(e + 1, other_first, other_second);
        }
        if (degree % 2) take(degree - 1, first, second);
#ifndef FEED_ONE_CHAIN
        Sizes<W> larger = first;
        take_larger<W>(larger, other_first);
        take_smaller<W>(first, other_first);
        take_smaller<W>(second, other_second);
        take_smaller<W>(second, larger);
#endif
#ifdef FEED_STRICT
        if (__builtin_expect(__builtin_reduce_or((Ints<W>)(first != first)) != 0, 0))
            smallest_in_order<W>(messages, degree, first, second);
#endif
        violated -= (before & sign_bit) != 0;  // a true comparison is -1
        // the two magnitudes that leave the row, with the sign of the product of all inputs
        parity &= sign_bit;
        Floats<W> scaled_first = (Floats<W>)((Ints<W>)((Floats<W>)first * scaling) ^ parity);
        const Floats<W> scaled_second =
            (Floats<W>)((Ints<W>)((Floats<W>)second * scaling) ^ parity);
        as_computed<W>(scaled_first);
        const auto put = [&](int e) {
            const Floats<W> input = messages[e];
            // with a tie for the smallest magnitude, both values are the same
            const Floats<W> message = message_to<W>(input, first, scaled_second, scaled_first);
            messages[e] = message;
            at<W>(posterior, place[e]) = input + message;
        };
        int e = 0;
        for (; e + 3 < degree; e += 4) {
            put(e);
            put(e + 1);
            put(e + 2);
            put(e + 3);
        }
        for (; e < degree; ++e) put(e);
    }
    *violated_of_lanes = violated;
}

template <int W>
FEED_INLINE unsigned sign_mask(const Ints<W>& x) {
    unsigned bits = 0;
#if defined(__x86_64__)
    for (int lane = 0; lane < W; lane += 4) {  // one instruction for four lanes
        Floats<4> four;
        std::memcpy(&four, reinterpret_cast<const char*>(&x) + 4 * lane, sizeof(four));
        bits |= static_cast<unsigned>(__builtin_ia32_movmskps(four)) << lane;
    }
#elif defined(FEED_REDUCE)
    typedef uint32_t Bits __attribute__((vector_size(4 * W)));
    Bits place = {};
    for (int lane = 0; lane < W; ++lane) place[lane] = lane;
    bits = __builtin_reduce_add(((Bits)x >> 31) << place);
#else
    for (int lane = 0; lane < W; ++lane) bits |= (static_cast<uint32_t>(x[lane]) >> 31) << lane;
#endif
    return bits;
}

/// Calls f(column, negative) for every column that is negative in some of `lanes`; both sets of
/// lanes are bits.
template <int W, class F>
FEED_INLINE void each_negative(int num_columns, const Floats<W>* posterior, unsigned lanes,
                               const F& f) {
    // columns whose signs are looked at together; exact with any number, set by measurement
    constexpr int kBlock = 4;
    int j = 0;
    for (; j + kBlock <= num_columns; j += kBlock) {
        Ints<W> any = (Ints<W>)posterior[j];
        for (int k = 1; k < kBlock; ++k) any |= (Ints<W>)posterior[j + k];
        if ((sign_mask<W>(any) & lanes) == 0) continue;  // most: a hard decision has few columns
        for (int k = 0; k < kBlock; ++k)
            if (const unsigned negative = sign_mask<W>((Ints<W>)posterior[j + k]) & lanes)
                f(j + k, negative);
    }
    for (; j < num_columns; ++j)
        if (const unsigned negative = sign_mask<W>((Ints<W>)posterior[j]) & lanes) f(j, negative);
}

/// leftover[r]: those of `lanes`, as bits, whose hard decision violates check r. Returns the lanes
/// that violate some check. The work is in the columns of these hard decisions.
template <int W>
FEED_INLINE unsigned count_leftover(const LaneGraph& g, const Floats<W>* posterior,
                                    const Ints<W>* syndrome, unsigned lanes, uint8_t* leftover) {
    const int num_rows = g.num_rows();
    for (int r = 0; r < num_rows; ++r)
        leftover[r] = static_cast<uint8_t>(sign_mask<W>(syndrome[r]) & lanes);
    each_negative<W>(g.num_columns, posterior, lanes, [&](int column, unsigned negative) {
        for (int row : g.rows_of_column[column]) leftover[row] ^= static_cast<uint8_t>(negative);
    });
    unsigned violated = 0;
    for (int r = 0; r < num_rows; ++r) violated |= leftover[r];
    return violated;
}

/// Lanes in which some check is not satisfied; of the lanes in `active`, these are all.
/// seen: per lane, the check that showed this the last time. These are read first: a run that
/// fails keeps its unsatisfied checks for a while. Then come the checks after them, since the
/// next unsatisfied check of a run is often near the last one, and for the lanes that are still
/// open after about as many edges as half the columns, the columns of the hard decisions.
template <int W>
FEED_INLINE unsigned violated_lanes(const LaneGraph& g, const uint32_t* places,
                                    const Floats<W>* posterior, const Ints<W>* syndrome,
                                    unsigned active, int* seen, uint8_t* leftover) {
    const int num_rows = g.num_rows();
    if (num_rows == 0) return 0;
    const int* row_begin = g.row_begin.data();
    const auto unsatisfied = [&](int r) {
        Ints<W> parity = syndrome[r];
        for (int k = row_begin[r]; k < row_begin[r + 1]; ++k)
            parity ^= (Ints<W>)at<W>(posterior, places[k]);
        return sign_mask<W>(parity);
    };
    unsigned violated = 0;
    for (int lane = 0; lane < W; ++lane)
        if ((active & ~violated) >> lane & 1) violated |= unsatisfied(seen[lane]);
    unsigned open = active & ~violated;  // lanes whose check is satisfied now
    const auto found = [&](unsigned lanes, int r) {
        violated |= lanes;
        for (int lane = 0; lane < W; ++lane)
            if ((lanes & open) >> lane & 1) seen[lane] = r;
        open &= ~lanes;
    };
    int budget = g.num_columns / 2;  // edges; exact with any number, set by measurement
    for (int lane = 0; lane < W; ++lane) {
        if (!(open >> lane & 1)) continue;
        int r = seen[lane], rows = 1;
        for (; rows < num_rows && budget > 0 && (open >> lane & 1); ++rows) {
            r = r + 1 == num_rows ? 0 : r + 1;
            budget -= row_begin[r + 1] - row_begin[r];
            found(unsatisfied(r), r);
        }
        if (rows == num_rows) open = 0;  // all checks have been read, in every lane
    }
    if (open != 0) {
        unsigned rest = count_leftover<W>(g, posterior, syndrome, open, leftover);
        for (int r = 0; rest != 0; ++r) {
            found(leftover[r], r);
            rest &= ~leftover[r];
        }
    }
    return violated;
}

/// Calls f(k) for every float of `size` vectors. Written for single floats, the loops below use
/// the widest registers of the machine, whatever the number of lanes.
template <int W, class F>
FEED_INLINE void each_float(int size, const F& f) {
    const size_t floats = static_cast<size_t>(size) * W;
    for (size_t k = 0; k < floats; ++k) f(k);
}

/// sum += x. With kStarting, the sums of the lanes where `keep` is 0 start from zero.
template <int W, bool kStarting>
FEED_INLINE void add(int size, const Floats<W>* x, Floats<W>* sum, const Ints<W>* keep_of_lanes) {
    if constexpr (kStarting) {
        const Ints<W> keep = *keep_of_lanes;
        for (int j = 0; j < size; ++j) sum[j] = (Floats<W>)((Ints<W>)sum[j] & keep) + x[j];
    } else {
        const float* __restrict from = reinterpret_cast<const float*>(x);
        float* __restrict to = reinterpret_cast<float*>(sum);
        each_float<W>(size, [&](size_t k) { to[k] += from[k]; });
    }
}

template <int W>
FEED_INLINE void remember(int size, const Floats<W>* weights, const Floats<W>* gamma,
                          Floats<W>* field, Floats<W>* posterior) {
    const float* __restrict w = reinterpret_cast<const float*>(weights);
    const float* __restrict g = reinterpret_cast<const float*>(gamma);
    float* __restrict f = reinterpret_cast<float*>(field);
    float* __restrict p = reinterpret_cast<float*>(posterior);
    each_float<W>(size, [&](size_t k) {
        const float next = w[k] + g[k] * (p[k] - w[k]);
        p[k] += next - f[k];
        f[k] = next;
    });
}

// The clones, by the number of lanes.
template <int W>
struct Kernels;
#define FEED_KERNELS(W)                                                                            \
    FEED_CLONES void sweep_##W(const LaneGraph& g, const uint32_t* places, Floats<W>* messages,    \
                               Floats<W>* posterior, const Ints<W>* syndrome,                      \
                               const Floats<W>* scaling, const Ints<W>* keep, Ints<W>* violated) { \
        sweep<W, false>(g.num_rows(), g.row_begin.data(), places, messages, posterior, syndrome,   \
                        scaling, keep, violated);                                                  \
    }                                                                                              \
    FEED_CLONES void sweep_starting_##W(const LaneGraph& g, const uint32_t* places,                \
                                        Floats<W>* messages, Floats<W>* posterior,                 \
                                        const Ints<W>* syndrome, const Floats<W>* scaling,         \
                                        const Ints<W>* keep, Ints<W>* violated) {                  \
        sweep<W, true>(g.num_rows(), g.row_begin.data(), places, messages, posterior, syndrome,    \
                       scaling, keep, violated);                                                   \
    }                                                                                              \
    FEED_CLONES unsigned violated_##W(const LaneGraph& g, const uint32_t* places,                  \
                                      const Floats<W>* posterior, const Ints<W>* syndrome,         \
                                      unsigned active, int* seen, uint8_t* leftover) {             \
        return violated_lanes<W>(g, places, posterior, syndrome, active, seen, leftover);          \
    }                                                                                              \
    FEED_CLONES unsigned count_leftover_##W(const LaneGraph& g, const Floats<W>* posterior,        \
                                            const Ints<W>* syndrome, unsigned lanes,               \
                                            uint8_t* leftover) {                                   \
        return count_leftover<W>(g, posterior, syndrome, lanes, leftover);                         \
    }                                                                                              \
    FEED_CLONES void add_##W(int size, const Floats<W>* x, Floats<W>* sum, const Ints<W>* keep) {  \
        add<W, false>(size, x, sum, keep);                                                         \
    }                                                                                              \
    FEED_CLONES void add_starting_##W(int size, const Floats<W>* x, Floats<W>* sum,                \
                                      const Ints<W>* keep) {                                       \
        add<W, true>(size, x, sum, keep);                                                          \
    }                                                                                              \
    FEED_CLONES void remember_##W(int size, const Floats<W>* weights, const Floats<W>* gamma,      \
                                  Floats<W>* field, Floats<W>* posterior) {                        \
        remember<W>(size, weights, gamma, field, posterior);                                       \
    }                                                                                              \
    template <>                                                                                    \
    struct Kernels<W> {                                                                            \
        static constexpr auto sweep = sweep_##W;                                                   \
        static constexpr auto sweep_starting = sweep_starting_##W;                                 \
        static constexpr auto violated = violated_##W;                                             \
        static constexpr auto count_leftover = count_leftover_##W;                                 \
        static constexpr auto add = add_##W;                                                       \
        static constexpr auto add_starting = add_starting_##W;                                     \
        static constexpr auto remember = remember_##W;                                             \
    };
FEED_KERNELS(4)
FEED_KERNELS(8)
#undef FEED_KERNELS
}  // namespace

LaneGraph::LaneGraph(const SparseLines& rows, int columns_of_matrix)
    : num_columns(columns_of_matrix), rows_of_column(rows.transposed(columns_of_matrix)) {
    // LaneBP keeps the place of a column in bytes, in 32 bits, with up to 8 lanes of 4 bytes
    if (columns_of_matrix > std::numeric_limits<int32_t>::max() / 32)
        throw std::length_error("too many columns");
    for (int r = 0; r < rows.size(); ++r) {
        if (rows.length(r) < 2) throw std::invalid_argument("every row needs two columns");
        row_begin.push_back(static_cast<int>(columns.size()));
        columns.insert(columns.end(), rows[r].begin(), rows[r].end());
    }
    row_begin.push_back(static_cast<int>(columns.size()));
}

template <int kLanes>
LaneBP<kLanes>::LaneBP(std::shared_ptr<const LaneGraph> graph)
    : graph_(std::move(graph)),
      num_columns_(graph_->num_columns),
      messages_(graph_->columns.size()),
      posterior_(num_columns_),
      history_(num_columns_),
      syndrome_(graph_->num_rows()),
      leftover_(graph_->num_rows()) {
    places_.reserve(graph_->columns.size());
    for (int column : graph_->columns)
        places_.push_back(static_cast<uint32_t>(column * sizeof(Floats)));
}

template <int kLanes>
void LaneBP<kLanes>::start(int lane, std::span<const uint8_t> syndrome,
                           std::span<const float> weights, float scaling,
                           std::span<const float> gamma, std::span<const float> posterior) {
    for (size_t r = 0; r < syndrome_.size(); ++r) syndrome_[r][lane] = syndrome[r] ? kSign : 0;
    const bool memory = !gamma.empty();
    if (memory && gamma_.empty()) {
        // The first lane with memory. In the others only the difference of the field and the
        // weight counts, so both stay zero there.
        gamma_.resize(num_columns_);
        weights_.resize(num_columns_);
        field_.resize(num_columns_);
    }
    with_memory_ = memory ? with_memory_ | 1u << lane : with_memory_ & ~(1u << lane);
    keep_messages_[lane] = 0;  // which also starts the sum over the iterations
    starting_ |= 1u << lane;
    scaling_[lane] = scaling;
    float* p = lane_of(posterior_, lane);
    if (gamma_.empty()) {
        for (int j = 0; j < num_columns_; ++j) p[j * kLanes] = weights[j];
        return;
    }
    float* w = lane_of(weights_, lane);
    float *g = lane_of(gamma_, lane), *f = lane_of(field_, lane);
    if (!posterior.empty() && memory) {
        // no messages yet: the first iteration starts from the field alone
        for (int j = 0; j < num_columns_; ++j) {
            w[j * kLanes] = weights[j];
            g[j * kLanes] = gamma[j];
            f[j * kLanes] = p[j * kLanes] = posterior[j];
        }
    } else {
        for (int j = 0; j < num_columns_; ++j) {
            w[j * kLanes] = f[j * kLanes] = p[j * kLanes] = weights[j];
            g[j * kLanes] = memory ? gamma[j] : 0.0f;
        }
    }
}

template <int kLanes>
unsigned LaneBP<kLanes>::iterate(unsigned active) {
    using K = Kernels<kLanes>;
    if (with_memory_ & active)
        K::remember(num_columns_, weights_.data(), gamma_.data(), field_.data(), posterior_.data());
    (starting_ ? K::sweep_starting : K::sweep)(*graph_, places_.data(), messages_.data(),
                                               posterior_.data(), syndrome_.data(), &scaling_,
                                               &keep_messages_, &violated_);
    (starting_ ? K::add_starting : K::add)(num_columns_, posterior_.data(), history_.data(),
                                           &keep_messages_);
    keep_messages_ = ~Ints{};
    starting_ = 0;
    const unsigned violated =
        K::violated(*graph_, places_.data(), posterior_.data(), syndrome_.data(), active,
                    seen_violated_.data(), leftover_.data());
    return ~violated & ((1u << kLanes) - 1);
}

template <int kLanes>
void LaneBP<kLanes>::support(int lane, std::vector<int>& out) const {
    out.clear();
    each_negative<kLanes>(num_columns_, posterior_.data(), 1u << lane,
                          [&](int column, unsigned) { out.push_back(column); });
}

template <int kLanes>
void LaneBP<kLanes>::posterior(int lane, std::span<float> out) const {
    const float* p = lane_of(posterior_, lane);
    for (int j = 0; j < num_columns_; ++j) out[j] = p[j * kLanes];
}

template <int kLanes>
void LaneBP<kLanes>::history(int lane, std::span<float> out) const {
    const float* h = lane_of(history_, lane);
    const bool none = starting_ >> lane & 1;  // no iteration yet
    for (int j = 0; j < num_columns_; ++j) out[j] = none ? 0.0f : h[j * kLanes];
}

template <int kLanes>
int LaneBP<kLanes>::num_violated(int lane) {
    Kernels<kLanes>::count_leftover(*graph_, posterior_.data(), syndrome_.data(), 1u << lane,
                                    leftover_.data());
    int violated = 0;
    for (uint8_t lanes : leftover_) violated += lanes != 0;
    return violated;
}

template class LaneBP<4>;
template class LaneBP<8>;

UnitRows::UnitRows(const SparseLines& columns, int num_rows) : columns_(columns) {
    const SparseLines all_rows = columns.transposed(num_rows);
    std::vector<int> remaining(num_rows);
    std::vector<char> column_fixed(columns.size(), 0), row_done(num_rows, 0);
    std::vector<int> ready;
    for (int r = 0; r < num_rows; ++r) {
        remaining[r] = all_rows.length(r);
        if (remaining[r] == 1) ready.push_back(r);
    }
    for (size_t k = 0; k < ready.size(); ++k) {
        const int r = ready[k];
        if (remaining[r] != 1) continue;  // its last column has been fixed by another row
        row_done[r] = 1;
        for (int column : all_rows[r]) {
            if (column_fixed[column]) continue;
            column_fixed[column] = 1;
            fixed_columns_.push_back(column);
            fixing_rows_.push_back(r);
            for (int row : columns[column])
                if (--remaining[row] == 1) ready.push_back(row);
        }
    }
    std::vector<int> new_index(columns.size(), -1);
    for (int column = 0; column < columns.size(); ++column) {
        if (column_fixed[column]) continue;
        new_index[column] = static_cast<int>(kept_columns_.size());
        kept_columns_.push_back(column);
    }
    std::vector<int> offsets{0}, items;
    for (int r = 0; r < num_rows; ++r) {
        if (remaining[r] == 0) {
            if (!row_done[r]) other_rows_.push_back(r);
            continue;
        }
        kept_rows_.push_back(r);
        for (int column : all_rows[r])
            if (!column_fixed[column]) items.push_back(new_index[column]);
        offsets.push_back(static_cast<int>(items.size()));
    }
    rows_ = SparseLines(std::move(offsets), std::move(items));
}

bool UnitRows::reduce(std::span<const uint8_t> syndrome, std::vector<uint8_t>& reduced,
                      std::vector<int>& fixed) const {
    fixed.clear();
    if (fixed_columns_.empty()) {
        reduced.assign(syndrome.begin(), syndrome.end());
        if (kept_rows_.size() == syndrome.size()) return true;
    }
    std::vector<uint8_t> rest(syndrome.begin(), syndrome.end());
    for (size_t k = 0; k < fixed_columns_.size(); ++k) {
        if (!rest[fixing_rows_[k]]) continue;
        fixed.push_back(fixed_columns_[k]);
        for (int row : columns_[fixed_columns_[k]]) rest[row] ^= 1;
    }
    std::sort(fixed.begin(), fixed.end());
    reduced.resize(kept_rows_.size());
    for (size_t k = 0; k < kept_rows_.size(); ++k) reduced[k] = rest[kept_rows_[k]];
    return std::none_of(other_rows_.begin(), other_rows_.end(), [&](int r) { return rest[r]; });
}

}  // namespace feed
