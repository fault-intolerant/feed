#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "free_energy.hpp"
#include "lane_bp.hpp"
#include "osd_search.hpp"

namespace feed {

/// The defaults are those of feed.EnsembleConfig, which always passes every setting.
struct EnsembleSettings {
    /// A run ends when it converges, after max_iterations, or once the number of violated checks
    /// has not fallen for `patience` iterations (0: never for that reason).
    int max_iterations = 100;
    int patience = 8;
    /// Run r continues from the posterior of run r - chains; 0: every run starts from the channel.
    int chains = 0;
    /// Every so many failed runs, search (OSD) the one among them with the fewest violated checks;
    /// 0: only one search, if no run gave a word.
    int search_every = 1;
    /// Searches wait until so many runs have ended without a single success, and then begin with
    /// those runs. If one of these runs converges, the shot has no search.
    int search_after = 0;
    /// The runs stop once the class of the cheapest word has `votes` votes, or `agree_votes` votes
    /// if no other class has any and every known word of another class costs at least `gap` more.
    /// If no word of another class is known, this takes `lone_votes` votes. A search has one vote,
    /// for the class of its cheapest word.
    int votes = 8, agree_votes = 5, lone_votes = 4;
    double gap = 10.0;
    /// V > 1: a converged run has one vote, and a class that one has found needs V votes instead of
    /// lone_votes, and at least V in the other two cases. 0 or 1: a converged run has as many votes
    /// as agree_votes or lone_votes ask for, so that the first one ends the shot unless a word of
    /// another class within `gap` is known.
    int votes_after_convergence = 0;
    /// They also stop once the cheapest word has not changed for max(idle_runs, r) runs, where r is
    /// the number of runs used when it was found; 0: off.
    int idle_runs = 64;
    /// The patience of a run while the votes scatter, that is, while there are some and no class
    /// has more than the share `scatter` of them; 0: always `patience`. Run r looks at the votes of
    /// the first r - 7 runs.
    int long_patience = 16;
    double scatter = 0.15;
};

struct EnsembleResult {
    std::vector<int> support;  // of the correction, sorted
    int runs_used = 0, converged_runs = 0, searches = 0;
    int64_t bp_iterations = 0;  // of the runs used
};

/// A shot whose columns have weights of their own. Its run r is run first_run + r of the table, and
/// it has at most max_runs runs. All of them must be in the table.
struct WeightedShot {
    std::span<const uint8_t> syndrome;
    std::span<const float> weights;  // log((1 - p) / p) >= 0 of every column
    int first_run = 0, max_runs = 1;
};

/// What the runs of a shot found.
struct EnsembleCandidates {
    std::vector<DescendedCandidate> words;           // different ones, in the order of the runs
    std::vector<std::pair<Label, int64_t>> classes;  // of the words, with their votes
    int runs_used = 0, converged_runs = 0, searches = 0;
};

/// Many short BP runs in the lanes of LaneBP, which may come from one shot or from several, votes
/// among the words they find, OSD on a few of the runs that fail, and the free energy estimator.
///
/// The runs of a shot are used in their order, whatever the order in which they end, so a result
/// depends neither on the other shots of a batch nor on the number of threads. Not thread-safe:
/// one thread calls it, and `threads` threads, the caller's included, do the work.
class Ensemble {
  public:
    /// The tables have one row of num_columns entries per run. `gammas` may be empty.
    Ensemble(const Problem& problem, const SearchSettings& search,
             const FreeEnergySettings& estimator, const EnsembleSettings& settings, int max_runs,
             std::span<const float> weights, std::span<const float> gammas,
             std::span<const float> scalings, int threads = 1);
    ~Ensemble();
    Ensemble(const Ensemble&) = delete;
    Ensemble& operator=(const Ensemble&) = delete;

    /// Up to four of the threads work on this shot. Throws std::invalid_argument if no error has
    /// this syndrome.
    EnsembleResult decode(std::span<const uint8_t> syndrome);
    /// Decode num_shots syndromes, stored one after the other, with a shot in each thread. Calls
    /// sink(shot, result) once for each shot, from any of the threads and in any order. The calling
    /// thread asks `keep_going` now and then, and the batch ends early if it returns false. If
    /// shots fail, the exception of the first one is thrown. At most one thread per core is used if
    /// BP in more threads would not fit into the shared cache.
    void decode_batch(std::span<const uint8_t> syndromes, size_t num_shots,
                      const std::function<void(size_t, const EnsembleResult&)>& sink,
                      const std::function<bool()>& keep_going = nullptr);
    /// The words given to the estimator in the last decode().
    const std::vector<DescendedCandidate>& words() const;

    /// The runs of shots with weights of their own, without the estimator. The table `weights` of
    /// the constructor must hold factors here: run r works with the weights of the shot times row
    /// r. The runs stop by the votes as in decode(). Uses the calling thread only. A shot with the
    /// zero syndrome gets runs like any other.
    std::vector<EnsembleCandidates> candidates(std::span<const WeightedShot> shots);
    /// Another ensemble with one thread, which shares the tables. It may be used at the same time.
    std::unique_ptr<Ensemble> sibling() const;

    int num_rows() const;
    int num_columns() const;
    int num_observables() const;
    void observables_of(std::span<const int> support, std::span<uint8_t> flips) const;

  private:
    struct Shared;
    explicit Ensemble(std::shared_ptr<const Shared> shared);
    struct Run;
    struct Progress;
    class Searcher;
    class Helpers;
    class Worker;
    template <int kLanes>
    class LaneWorker;
    std::shared_ptr<const Shared> shared_;
    int threads_;
    std::unique_ptr<Helpers> helpers_;  // of single_
    // One shot at a time runs in 4 lanes, since few shots need more runs than that; batches in 8,
    // or in 4 if BP in all threads together would need more memory than the shared cache has.
    std::unique_ptr<Worker> single_;
    std::vector<std::unique_ptr<Worker>> batch_;  // by thread
    int batch_lanes_ = 0;                         // of batch_
    std::unique_ptr<Worker> weighted_;            // of candidates()
};

}  // namespace feed
