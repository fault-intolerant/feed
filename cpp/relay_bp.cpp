// Parallel Relay-BP for FEED. Algorithm: arXiv:2506.01779. See docs/relay.md.
#include "relay_bp.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace feed {
namespace {
// Keep the numeric IDs in sync with _ORDERINGS in candidate_generators/relay_bp.py.
enum Ordering { kFinal = 0, kMinimum = 1, kSum = 2, kBestResidual = 3, kBlend = 4 };
}  // namespace

RelayBP::RelayBP(const Problem& p)
    : columns_(p.columns),
      rows_(p.columns.transposed(p.num_rows)),
      labels_(p.column_labels()),
      by_column_(columns_.num_entries()),
      prior_(p.num_columns()),
      posterior_(p.num_columns()),
      gamma_(p.num_columns()),
      messages_(columns_.num_entries()),
      initial_(columns_.num_entries()),
      syndrome_of_word_(p.num_rows) {
    std::vector<int> next(p.num_columns());
    int max_degree = 0;
    for (int j = 0; j < num_columns(); ++j) {
        next[j] = columns_.begin_of(j);
        max_degree = std::max(max_degree, columns_.length(j));
        prior_[j] = std::log((1 - p.priors[j]) / p.priors[j]);
        if (!std::isfinite(prior_[j])) prior_[j] = std::log1p(-p.priors[j]) - std::log(p.priors[j]);
    }
    incoming_.resize(max_degree);
    int edge = 0;
    for (int r = 0; r < num_rows(); ++r) {
        for (int j : rows_[r]) {
            by_column_[next[j]++] = edge;
            initial_[edge++] = prior_[j];
        }
    }
}

// Flooding schedule. A row consumes all variable messages before overwriting
// them with the check messages. Tied minima are valid alternatives for each other.
void RelayBP::update_checks(std::span<const uint8_t> syndrome, double alpha) {
    constexpr double infinity = std::numeric_limits<double>::max();
    for (int r = 0; r < num_rows(); ++r) {
        int begin = rows_.begin_of(r), end = begin + rows_.length(r);
        double first = infinity, second = infinity;
        bool parity = syndrome[r] != 0;
        for (int k = begin; k < end; ++k) {
            double x = messages_[k];
            parity ^= std::signbit(x);
            double mag = std::abs(x);
            second = std::min(second, std::max(first, mag));
            first = std::min(first, mag);
        }
        for (int k = begin; k < end; ++k) {
            double x = messages_[k];
            double v = alpha * (std::abs(x) == first ? second : first);
            messages_[k] = (parity != std::signbit(x)) ? -v : v;
        }
    }
}

// The memory field is (1-gamma)*channel + gamma*previous posterior.
// Exclusive prefix/suffix sums give each outgoing edge its cavity field.
bool RelayBP::update_variables(std::span<const uint8_t> syndrome) {
    support_.clear();
    std::fill(syndrome_of_word_.begin(), syndrome_of_word_.end(), 0);
    for (int j = 0; j < num_columns(); ++j) {
        const int begin = columns_.begin_of(j), degree = columns_.length(j);
        const double g = gamma_[j];
        double field = (1 - g) * prior_[j] + g * posterior_[j];
        for (int t = 0; t < degree; ++t) {
            auto& x = messages_[by_column_[begin + t]];
            incoming_[t] = x;
            x = field;
            field += incoming_[t];
        }
        double suffix = 0;
        for (int t = degree - 1; t >= 0; --t) {
            messages_[by_column_[begin + t]] += suffix;
            suffix += incoming_[t];
        }
        posterior_[j] = field;
        if (field <= 0) {
            support_.push_back(j);
            for (int r : columns_[j]) syndrome_of_word_[r] ^= 1;
        }
    }
    return std::equal(syndrome.begin(), syndrome.end(), syndrome_of_word_.begin());
}

RelayCandidates RelayBP::generate(std::span<const uint8_t> syndrome, uint64_t seed, double gamma0,
                                  double low, double high, double alpha, int pre_iter,
                                  int set_max_iter, int num_sets, int stop_nconv,
                                  std::span<const double> schedule, int competitive_nconv,
                                  int posterior_osd, int ordering, bool carry_posterior) {
    if (posterior_osd < 0 || (competitive_nconv != 0 && competitive_nconv <= stop_nconv))
        throw std::invalid_argument("invalid relay extension or posterior budget");
    if (pre_iter < 1 || set_max_iter < 1 || num_sets < 0 || stop_nconv < 1 ||
        !(alpha > 0 && alpha <= 1) || !std::isfinite(gamma0) || !(low < high) ||
        !std::isfinite(high - low))
        throw std::invalid_argument("invalid Relay-BP parameters");
    if (!schedule.empty() && schedule.size() != static_cast<size_t>(num_sets) * num_columns())
        throw std::invalid_argument("gamma schedule has the wrong size");
    if (ordering < kFinal || ordering > kBlend)
        throw std::invalid_argument("unknown reliability ordering");
    // Summaries are local to one leg. Only the actual posterior is relayed.
    const bool track = posterior_osd && ordering != kFinal;
    std::vector<double> history(track ? num_columns() : 0);
    std::vector<double> average(track && ordering == kBlend ? num_columns() : 0);
    RelayCandidates result;
    std::mt19937_64 rng(seed);
    posterior_ = prior_;
    std::fill(gamma_.begin(), gamma_.end(), gamma0);
    int target = stop_nconv;
    Label first_class = 0;
    bool competing = false;
    for (int leg = 0;; ++leg) {
        if (leg > 0) {
            if (!carry_posterior) posterior_ = prior_;
            if (schedule.empty()) {
                for (auto& g : gamma_)
                    g = low + (high - low) * static_cast<double>(rng() >> 11) * 0x1.0p-53;
            } else {
                size_t offset = static_cast<size_t>(leg - 1) * num_columns();
                std::copy_n(schedule.begin() + offset, num_columns(), gamma_.begin());
            }
        }
        messages_ = initial_;
        ++result.legs;
        const int budget = leg == 0 ? pre_iter : set_max_iter;
        int fewest = std::numeric_limits<int>::max();
        for (int t = 0; t < budget; ++t) {
            ++result.iterations;
            update_checks(syndrome, alpha);
            if (update_variables(syndrome)) {
                if (competitive_nconv && !competing) {
                    Label logical = 0;
                    for (int j : support_) logical ^= labels_[j];
                    if (result.supports.empty())
                        first_class = logical;
                    else
                        competing = logical != first_class;
                }
                result.supports.push_back(support_);
                result.converged_legs.push_back(leg);
                break;
            }
            if (!track) continue;
            if (ordering == kBestResidual) {
                int residual = 0;
                for (int r = 0; r < num_rows(); ++r)
                    residual += syndrome_of_word_[r] != syndrome[r];
                if (residual < fewest) {
                    fewest = residual;
                    history = posterior_;
                }
            } else if (t == 0) {
                history = posterior_;
                if (ordering == kBlend) average = posterior_;
            } else if (ordering == kSum) {
                for (int j = 0; j < num_columns(); ++j) history[j] += posterior_[j];
            } else {
                for (int j = 0; j < num_columns(); ++j)
                    history[j] = std::min(history[j], posterior_[j]);
                if (ordering == kBlend)
                    for (int j = 0; j < num_columns(); ++j) average[j] += posterior_[j];
            }
        }
        if (posterior_osd &&
            (result.converged_legs.empty() || result.converged_legs.back() != leg)) {
            // Retain only the k smallest final syndrome residuals, earliest first on ties.
            int residual = 0;
            for (int r = 0; r < num_rows(); ++r) residual += syndrome_of_word_[r] != syndrome[r];
            auto& ranks = result.residuals;
            auto& saved = result.posteriors;
            auto pos = std::upper_bound(ranks.begin(), ranks.end(), residual);
            const auto index = pos - ranks.begin();
            if (track && ordering == kBlend)
                for (int j = 0; j < num_columns(); ++j)
                    history[j] = 0.5 * (history[j] + average[j] / budget);
            const auto& reliability = track ? history : posterior_;
            if (index < posterior_osd && std::all_of(
                                             reliability.begin(), reliability.end(),
                                             [](double x) { return std::isfinite(x); })) {
                ranks.insert(pos, residual);
                saved.insert(saved.begin() + index, reliability);
                if (static_cast<int>(ranks.size()) > posterior_osd) {
                    saved.pop_back();
                    ranks.pop_back();
                }
            }
        }
        if (leg == num_sets) break;
        if (static_cast<int>(result.supports.size()) >= target) {
            if (!competitive_nconv || !competing || result.extended) break;
            target = competitive_nconv;
            result.extended = true;
        }
    }
    return result;
}
}  // namespace feed
