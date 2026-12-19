#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "osd_search.hpp"

namespace feed {

// A leg is a parallel memory-BP run. Only posterior LLRs cross the boundary.
struct RelayCandidates {
    std::vector<std::vector<int>> supports;
    std::vector<int> converged_legs;  // zero denotes the uniform initial leg
    bool extended = false;
    // Each selected failed leg supplies one ordering vector for OSD.
    std::vector<std::vector<double>> posteriors;
    std::vector<int> residuals;
    int legs = 0;
    int64_t iterations = 0;
};

class RelayBP {
  public:
    explicit RelayBP(const Problem& problem);

    // The optional schedule has one row per disordered leg. Empty selects seeded draws.
    RelayCandidates generate(std::span<const uint8_t> syndrome, uint64_t seed, double gamma0,
                             double low, double high, double alpha, int pre_iter, int set_max_iter,
                             int num_sets, int stop_nconv, std::span<const double> schedule,
                             int competitive_nconv, int posterior_osd, int ordering,
                             bool carry_posterior);
    int num_rows() const { return rows_.size(); }
    int num_columns() const { return columns_.size(); }

  private:
    void update_checks(std::span<const uint8_t> syndrome, double alpha);
    bool update_variables(std::span<const uint8_t> syndrome);
    SparseLines columns_, rows_;
    std::vector<Label> labels_;
    std::vector<int> by_column_;
    std::vector<double> prior_, posterior_, gamma_, messages_, initial_, incoming_;
    std::vector<uint8_t> syndrome_of_word_;
    std::vector<int> support_;
};
}  // namespace feed
