#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <vector>

#include "cancel.hpp"
#include "free_energy.hpp"
#include "osd_search.hpp"
#include "serial_min_sum.hpp"

namespace feed {

/// One BP run: scaling, iteration limit, update order and the (possibly perturbed) priors it sees.
struct BpRun {
    double scaling;
    int max_iterations;
    std::vector<int> schedule;
    std::vector<double> priors;
    double llr_decay = 0;
};

struct DecodeResult {
    std::vector<uint8_t> correction;
    int runs_used = 0;
    int64_t bp_iterations = 0;  // consumed runs only
    /// The correction is the hard decision of a converged BP run that ended the decoding (never
    /// with search_after_convergence or votes_after_convergence).
    bool bp_converged = false;
    double score = 0.0;     // of the correction; only set if bp_converged is false
    bool explored = false;  // the estimator ran recombination and valleys (not settled by its gate)
    bool from_estimator = false;  // the correction is the estimator's decision
    int converged_runs = 0;       // runs used whose BP converged
    /// Only with decode(..., keep_shortlists = true): the lowered shortlists of the runs used
    /// that were searched, in run order, and the run of each word. This is what the estimator was
    /// given when from_estimator is true.
    std::vector<DescendedCandidate> shortlists;
    std::vector<int> shortlist_runs;
};

/// BP-OSD with diverse restarts and a vote-based stopping rule.
///
/// BP runs are tried in order. The first converged one ends the decoding. Otherwise every run
/// contributes its best OSD word; the best-scoring word so far is returned once its logical class
/// has been produced by `votes` runs, or when all runs are used up.
///
/// With `search_after_convergence`, a converged run does not end the decoding: OSD runs on its
/// posterior LLRs as for any other run, and its BP hard decision is added after the shortlisted
/// candidates as one more word (lowered and scored like them; OsdSearch::consider).
///
/// With `votes_after_convergence` = V > 0, converged runs are searched as with
/// `search_after_convergence`; if the first run converges, the runs stop once the class of the
/// best-scoring word has V votes (the first run's included) instead of `votes`. If a later run
/// converges, `votes` still applies.
///
/// With `unanimous_stop` = U > 0, the runs also stop after run U if all U runs were searched and
/// their best words are of one class. If unanimous_require_repeat is enabled, the best score
/// must have occurred at least twice.
///
/// If no rule stops the runs, all are used. With an estimator, the votes only decide when to stop:
/// the estimator then picks the correction among the lowered shortlists of all runs used.
///
/// With several workers the runs are computed ahead of time but consumed in the same order, so the
/// result does not depend on the number of workers. Not safe for concurrent use.
class PerturbedBP {
  public:
    PerturbedBP(const Problem& problem, const SearchSettings& settings, std::vector<BpRun> runs,
                int votes, int num_workers,
                const std::optional<FreeEnergySettings>& estimator = std::nullopt,
                bool degeneracy_in_support_order = false, bool search_after_convergence = false,
                int votes_after_convergence = 0, int unanimous_stop = 0,
                bool unanimous_require_repeat = false);
    ~PerturbedBP();
    PerturbedBP(const PerturbedBP&) = delete;
    PerturbedBP& operator=(const PerturbedBP&) = delete;

    /// Throws std::invalid_argument if no error has this syndrome. With `keep_shortlists`, the
    /// result holds the lowered shortlists of the runs used.
    DecodeResult decode(std::span<const uint8_t> syndrome, bool keep_shortlists = false,
                        bool estimate = true);

    int num_rows() const { return bp_[0]->num_rows(); }
    int num_runs() const { return static_cast<int>(bp_.size()); }

  private:
    struct Outcome {
        OsdSearch::Status status = OsdSearch::Status::kReady;
        bool bp_converged = false;
        int iterations = 0;
        bool searched = false;  // otherwise BP converged and its hard decision ends the decoding
        Candidate candidate;
        std::vector<DescendedCandidate>
            shortlist;  // only kept for the estimator or keep_shortlists
    };
    /// Counts votes and tracks the best word; consumes outcomes in run order.
    class Ballot;

    /// BP followed, if needed, by OSD with the given search engine.
    void execute(int run, OsdSearch& search, const CancelFlag* cancel, Outcome& outcome);
    /// What follows BP, once outcome.bp_converged is set.
    void search_after_bp(int run, OsdSearch& search, const CancelFlag* cancel, Outcome& outcome);
    DecodeResult decode_serial();
    DecodeResult decode_parallel();
    void estimate_free_energy(DecodeResult& result);

    // parallel mode: workers execute runs in order of `next_run_` until `cancel_` is raised
    void worker_loop(int worker);
    void execute_available_runs(OsdSearch& search, bool only_one);
    bool is_ready(int run);

    int votes_;
    /// Also set by votes_after_convergence; the two stopping options are 0 when off.
    bool search_after_convergence_;
    int votes_after_convergence_;
    int unanimous_stop_;
    bool unanimous_require_repeat_;
    bool keep_shortlists_ = false;  // of the current decoding; set before any run starts
    std::vector<std::unique_ptr<SerialMinSum>> bp_;
    std::vector<std::unique_ptr<OsdSearch>> searches_;  // one per worker; [0] is the caller's
    std::vector<uint8_t> syndrome_;
    std::vector<Outcome> outcomes_;
    std::unique_ptr<FreeEnergyEstimator> estimator_;  // none: the best-scoring word wins

    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable work_available_, outcome_ready_, all_idle_;
    std::vector<char> ready_;     // guarded by mutex_
    int next_run_ = 0;            // guarded by mutex_
    int num_busy_ = 0;            // guarded by mutex_
    uint64_t job_ = 0;            // guarded by mutex_
    bool shutting_down_ = false;  // guarded by mutex_
    CancelFlag cancel_{false};
};

}  // namespace feed
