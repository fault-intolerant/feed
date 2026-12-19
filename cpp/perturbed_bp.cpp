#include "perturbed_bp.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace feed {

class PerturbedBP::Ballot {
  public:
    Ballot(int votes, int votes_after_convergence, int unanimous_stop,
           bool unanimous_require_repeat)
        : votes_(votes),
          votes_after_convergence_(votes_after_convergence),
          unanimous_stop_(unanimous_stop),
          unanimous_require_repeat_(unanimous_require_repeat) {
        best_.score = -std::numeric_limits<double>::infinity();
    }

    /// Returns whether the decoding is finished.
    bool consume(const Outcome& outcome) {
        ++result_.runs_used;
        result_.bp_iterations += outcome.iterations;
        if (outcome.bp_converged) ++result_.converged_runs;
        if (!outcome.searched) {
            result_.bp_converged = true;
            result_.correction = outcome.candidate.word;
            return true;
        }
        if (outcome.status == OsdSearch::Status::kInconsistentSyndrome)
            throw std::invalid_argument("no error has this syndrome");
        add_vote(outcome.candidate.label);
        if (outcome.candidate.score > best_.score) {
            best_ = outcome.candidate;
            repeated_ = false;
        } else if (outcome.candidate.score == best_.score) {
            repeated_ = true;
        }
        // votes_after_convergence: the first run converged (and was searched)
        if (result_.runs_used == 1 && outcome.bp_converged && votes_after_convergence_ > 0)
            votes_ = votes_after_convergence_;
        if (votes_for(best_.label) >= votes_) return true;
        // unanimous_stop: the first unanimous_stop_ runs were all searched and agree
        return result_.runs_used == unanimous_stop_ && counts_.size() == 1 &&
               counts_.front().second == unanimous_stop_ &&
               (!unanimous_require_repeat_ || repeated_);
    }

    DecodeResult take_result() {
        if (!result_.bp_converged) {
            result_.correction = std::move(best_.word);
            result_.score = best_.score;
        }
        return std::move(result_);
    }

  private:
    void add_vote(Label label) {
        for (auto& [known, count] : counts_) {
            if (known != label) continue;
            ++count;
            return;
        }
        counts_.emplace_back(label, 1);
    }
    int votes_for(Label label) const {
        for (const auto& [known, count] : counts_)
            if (known == label) return count;
        return 0;
    }

    int votes_;  // needed by the class of the best word to stop
    int votes_after_convergence_, unanimous_stop_;
    bool unanimous_require_repeat_, repeated_ = false;
    Candidate best_;
    std::vector<std::pair<Label, int>> counts_;
    DecodeResult result_;
};

PerturbedBP::PerturbedBP(const Problem& problem, const SearchSettings& settings,
                         std::vector<BpRun> runs, int votes, int num_workers,
                         const std::optional<FreeEnergySettings>& estimator,
                         bool degeneracy_in_support_order, bool search_after_convergence,
                         int votes_after_convergence, int unanimous_stop,
                         bool unanimous_require_repeat)
    : votes_(votes),
      search_after_convergence_(search_after_convergence || votes_after_convergence > 0),
      votes_after_convergence_(votes_after_convergence),
      unanimous_stop_(unanimous_stop),
      unanimous_require_repeat_(unanimous_require_repeat),
      outcomes_(runs.size()),
      ready_(runs.size()) {
    if (runs.empty()) throw std::invalid_argument("at least one BP run is required");
    if (votes < 1) throw std::invalid_argument("votes must be at least 1");
    if (votes_after_convergence < 0)
        throw std::invalid_argument("votes_after_convergence must be non-negative (0: off)");
    if (unanimous_stop < 0)
        throw std::invalid_argument("unanimous_stop must be non-negative (0: off)");
    if (num_workers < 1) throw std::invalid_argument("workers must be at least 1");
    // the BP runs share the graph of D
    const auto graph = SerialMinSum::make_graph(problem.columns.transposed(problem.num_rows),
                                                problem.num_columns());
    for (BpRun& run : runs) {
        bp_.push_back(std::make_unique<SerialMinSum>(graph, run.priors, run.scaling,
                                                     run.max_iterations, std::move(run.schedule)));
        bp_.back()->set_llr_decay(run.llr_decay);
    }
    // the searches and the estimator share the tables of the moves
    const auto moves = std::make_shared<const MoveTables>(problem.moves, problem.num_columns());
    for (int worker = 0; worker < num_workers; ++worker)
        searches_.push_back(std::make_unique<OsdSearch>(problem, settings, moves));
    // The order of the sum decides ties within floating-point error, so keep it fixed.
    if (estimator || degeneracy_in_support_order)
        for (auto& search : searches_) search->sum_degeneracy_in_support_order();
    if (estimator) estimator_ = std::make_unique<FreeEnergyEstimator>(problem, *estimator, moves);
    for (int worker = 1; worker < num_workers; ++worker)
        threads_.emplace_back([this, worker] { worker_loop(worker); });
}

PerturbedBP::~PerturbedBP() {
    {
        const std::lock_guard lock(mutex_);
        shutting_down_ = true;
    }
    work_available_.notify_all();
    for (std::thread& thread : threads_) thread.join();
}

void PerturbedBP::execute(int run, OsdSearch& search, const CancelFlag* cancel, Outcome& outcome) {
    outcome.bp_converged = bp_[run]->decode(syndrome_, cancel);
    search_after_bp(run, search, cancel, outcome);
}

void PerturbedBP::search_after_bp(int run, OsdSearch& search, const CancelFlag* cancel,
                                  Outcome& outcome) {
    SerialMinSum& bp = *bp_[run];
    outcome.iterations = bp.iterations();
    outcome.searched = !outcome.bp_converged || search_after_convergence_;
    if (!outcome.searched) {
        outcome.candidate.word = bp.hard_decision();
        return;
    }
    std::vector<DescendedCandidate>* shortlist =
        estimator_ || keep_shortlists_ ? &outcome.shortlist : nullptr;
    outcome.status =
        search.search(syndrome_, bp.osd_reliability(), outcome.candidate, cancel, shortlist);
    if (outcome.bp_converged && outcome.status == OsdSearch::Status::kReady)
        search.consider(bp.hard_decision(), outcome.candidate, shortlist);
}

DecodeResult PerturbedBP::decode(std::span<const uint8_t> syndrome, bool keep_shortlists,
                                 bool estimate) {
    syndrome_.assign(syndrome.begin(), syndrome.end());
    keep_shortlists_ = keep_shortlists;
    DecodeResult result = threads_.empty() ? decode_serial() : decode_parallel();
    if (keep_shortlists) {
        for (int run = 0; run < result.runs_used; ++run) {
            if (!outcomes_[run].searched) continue;
            for (const DescendedCandidate& word : outcomes_[run].shortlist) {
                result.shortlists.push_back(word);
                result.shortlist_runs.push_back(run);
            }
        }
    }
    if (estimate && estimator_ && !result.bp_converged) estimate_free_energy(result);
    return result;
}

void PerturbedBP::estimate_free_energy(DecodeResult& result) {
    estimator_->clear();
    for (int run = 0; run < result.runs_used; ++run) estimator_->add_run(outcomes_[run].shortlist);
    const FreeEnergyEstimator::Decision decision = estimator_->estimate();
    std::fill(result.correction.begin(), result.correction.end(), 0);
    for (int column : decision.support) result.correction[column] = 1;
    result.score = decision.score;
    result.explored = decision.explored;
    result.from_estimator = true;
}

DecodeResult PerturbedBP::decode_serial() {
    Ballot ballot(votes_, votes_after_convergence_, unanimous_stop_, unanimous_require_repeat_);
    for (int run = 0; run < num_runs(); ++run) {
        execute(run, *searches_[0], nullptr, outcomes_[run]);
        if (ballot.consume(outcomes_[run])) break;
    }
    return ballot.take_result();
}

// ---- parallel mode --------------------------------------------------------------------------

DecodeResult PerturbedBP::decode_parallel() {
    Ballot ballot(votes_, votes_after_convergence_, unanimous_stop_, unanimous_require_repeat_);
    // most syndromes are settled by the first BP run: do not wake anybody up for those
    Outcome& first = outcomes_[0];
    first.bp_converged = bp_[0]->decode(syndrome_);
    if (first.bp_converged && !search_after_convergence_) {
        search_after_bp(0, *searches_[0], nullptr, first);  // takes the hard decision
        ballot.consume(first);
        return ballot.take_result();
    }

    {
        const std::lock_guard lock(mutex_);
        cancel_.store(false);
        std::fill(ready_.begin(), ready_.end(), 0);
        next_run_ = 1;
        ++job_;
    }
    work_available_.notify_all();

    // whatever happens below, do not return while a worker still uses the decoder's state
    struct Finish {
        PerturbedBP& decoder;
        ~Finish() {
            decoder.cancel_.store(true);
            std::unique_lock lock(decoder.mutex_);
            decoder.next_run_ = decoder.num_runs();
            decoder.all_idle_.wait(lock, [&] { return decoder.num_busy_ == 0; });
        }
    } finish{*this};

    search_after_bp(0, *searches_[0], nullptr, first);
    if (ballot.consume(first)) return ballot.take_result();
    for (int run = 1; run < num_runs(); ++run) {
        while (!is_ready(run)) execute_available_runs(*searches_[0], /*only_one=*/true);
        if (ballot.consume(outcomes_[run])) break;
    }
    return ballot.take_result();
}

bool PerturbedBP::is_ready(int run) {
    std::unique_lock lock(mutex_);
    // with no run left to start, the missing outcome is in the hands of a worker
    if (next_run_ >= num_runs()) outcome_ready_.wait(lock, [&] { return ready_[run] != 0; });
    return ready_[run] != 0;
}

void PerturbedBP::execute_available_runs(OsdSearch& search, bool only_one) {
    do {
        int run;
        {
            const std::lock_guard lock(mutex_);
            if (next_run_ >= num_runs()) return;
            run = next_run_++;
        }
        execute(run, search, &cancel_, outcomes_[run]);
        {
            const std::lock_guard lock(mutex_);
            ready_[run] = 1;
        }
        outcome_ready_.notify_all();
    } while (!only_one);
}

void PerturbedBP::worker_loop(int worker) {
    uint64_t last_job = 0;
    for (;;) {
        {
            std::unique_lock lock(mutex_);
            work_available_.wait(lock, [&] { return shutting_down_ || job_ != last_job; });
            if (shutting_down_) return;
            last_job = job_;
            ++num_busy_;
        }
        execute_available_runs(*searches_[worker], /*only_one=*/false);
        {
            const std::lock_guard lock(mutex_);
            --num_busy_;
        }
        all_idle_.notify_all();
    }
}

}  // namespace feed
