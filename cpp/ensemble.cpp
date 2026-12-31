#include "ensemble.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__unix__)
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sched.h>
#endif

#include "batch.hpp"
#include "flat_hash.hpp"

namespace feed {
namespace {
constexpr double kFixed = 1e30;  // reliability of a column whose value is known

/// Bytes of the largest cache that cores share, as the system reports it, or a common size if it
/// reports none. If the machine has several such caches, this is one of them.
size_t shared_cache() {
    static const size_t bytes = [] {
#if defined(__APPLE__)
        // without a third level, the fast cores share the second one
        for (const char* name : {"hw.l3cachesize", "hw.perflevel0.l2cachesize"}) {
            uint64_t size = 0;
            size_t length = sizeof(size);
            if (sysctlbyname(name, &size, &length, nullptr, 0) == 0 && size > 0)
                return static_cast<size_t>(size);
        }
#elif defined(_SC_LEVEL3_CACHE_SIZE)
        if (const long size = sysconf(_SC_LEVEL3_CACHE_SIZE); size > 0)
            return static_cast<size_t>(size);
#endif
        return size_t{32} << 20;
    }();
    return bytes;
}

/// Cores that this process may use, each counted once however many threads it runs at a time, or
/// the largest number if the system does not tell.
int usable_cores() {
    int cores = 0;
#if defined(__APPLE__)
    size_t length = sizeof(cores);
    if (sysctlbyname("hw.physicalcpu", &cores, &length, nullptr, 0) != 0) cores = 0;
#elif defined(__linux__)
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        std::set<std::string> groups;  // the CPUs that share a core have the same list
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &allowed)) continue;
            std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                               "/topology/thread_siblings_list");
            std::string group;
            if (!std::getline(file, group)) return std::numeric_limits<int>::max();
            groups.insert(group);
        }
        cores = static_cast<int>(groups.size());
    }
#endif
    return cores > 0 ? cores : std::numeric_limits<int>::max();
}
}  // namespace

struct Ensemble::Shared {
    Shared(const Problem& p, const SearchSettings& search_settings,
           const FreeEnergySettings& estimator_settings, const EnsembleSettings& ensemble_settings,
           int run_limit)
        : problem{p.num_rows, p.columns, p.observable_rows, SparseLines(), p.priors},
          search(search_settings),
          estimator(estimator_settings),
          settings(ensemble_settings),
          max_runs(run_limit),
          unit_rows(p.columns, p.num_rows),
          graph(std::make_shared<const LaneGraph>(unit_rows.rows(), unit_rows.num_columns())),
          moves(std::make_shared<const MoveTables>(p.moves, p.num_columns())),
          observables_of_column(p.observable_rows.transposed(p.num_columns())) {}

    std::span<const float> row(const std::vector<float>& table, int run) const {
        if (table.empty()) return {};
        const size_t n = unit_rows.num_columns();
        return {table.data() + run * n, n};
    }

    /// Bytes that BP in 8 lanes goes through: for an edge the messages and the place of the column;
    /// for a column the posteriors, their sums and the weights in the table, with memory also the
    /// strengths in the table and what LaneBP keeps of both, and the fields.
    size_t memory_of_bp() const {
        constexpr size_t kVector = sizeof(LaneBP<8>::Floats);
        const size_t edges = graph->columns.size(), columns = graph->num_columns;
        return edges * (kVector + sizeof(uint32_t)) + columns * kVector * (gammas.empty() ? 3 : 7);
    }

    Problem problem;  // without the moves, which are in `moves`
    SearchSettings search;
    FreeEnergySettings estimator;
    EnsembleSettings settings;
    int max_runs;
    UnitRows unit_rows;
    std::shared_ptr<const LaneGraph> graph;
    std::shared_ptr<const MoveTables> moves;
    SparseLines observables_of_column;
    std::vector<float> weights, gammas, scalings;  // of the columns that BP sees
};

/// OSD on the reliabilities of a failed run.
class Ensemble::Searcher {
  public:
    explicit Searcher(const Shared& shared)
        : shared_(shared),
          search_(shared.problem, shared.search, shared.moves),
          reliability_(shared.problem.num_columns()) {}

    /// `fixed`: columns whose value is known to be 1.
    void search(std::span<const uint8_t> syndrome, std::span<const int> fixed,
                std::span<const float> reliability, std::vector<DescendedCandidate>& shortlist,
                const CancelFlag* cancel = nullptr) {
        const std::span<const int> columns = shared_.unit_rows.columns();
        for (int column : shared_.unit_rows.fixed_columns()) reliability_[column] = kFixed;
        for (int column : fixed) reliability_[column] = -kFixed;
        for (size_t j = 0; j < columns.size(); ++j) reliability_[columns[j]] = reliability[j];
        if (search_.search(syndrome, reliability_, shortlist, cancel) ==
            OsdSearch::Status::kInconsistentSyndrome)
            throw std::invalid_argument("no error has this syndrome");
    }
    /// See OsdSearch.
    void set_weights(std::span<const float> weights) { search_.set_weights(weights); }
    void lower(DescendedCandidate& word) { search_.lower(word); }

  private:
    const Shared& shared_;
    OsdSearch search_;
    std::vector<double> reliability_;
};

/// One BP run of a shot.
struct Ensemble::Run {
    // kWaiting: in a group whose BP is not over. kQueued: its search waits. kTaken: a thread
    // searches it.
    enum class Search { kNone, kWaiting, kQueued, kTaken, kDone };

    bool done = false, converged = false, searched = false;
    int patience = 0;  // set before the run starts
    int iterations = 0, residual = 0;
    std::vector<int> support;        // of a converged run, in the columns of BP
    std::vector<float> reliability;  // of a failed one
    std::vector<float> posterior;    // with chains

    // With helpers. A run of theirs is theirs until `search` is kDone.
    Search search = Search::kNone;  // guarded by the mutex of the helpers, as is `failure`
    std::vector<DescendedCandidate> shortlist;
    std::exception_ptr failure;

    /// Give the memory back.
    void release() {
        std::vector<int>().swap(support);
        std::vector<float>().swap(reliability);
        std::vector<float>().swap(posterior);
        std::vector<DescendedCandidate>().swap(shortlist);
    }

    /// Take the result of a run that has just ended in this lane.
    template <int kLanes>
    void take(LaneBP<kLanes>& bp, int lane, int iterations_used, bool success,
              bool keep_posterior) {
        converged = success;
        iterations = iterations_used;
        if (converged) {
            bp.support(lane, support);
        } else {
            residual = bp.num_violated(lane);
            reliability.resize(bp.num_columns());
            bp.history(lane, reliability);
        }
        if (keep_posterior) {
            posterior.resize(bp.num_columns());
            bp.posterior(lane, posterior);
        }
    }
};

/// How long a run goes on.
struct Ensemble::Progress {
    int patience = 0;
    int iteration = 0;
    int fewest = std::numeric_limits<int>::max(), progress = 0;

    /// After an iteration without success that came across so many violated checks.
    bool gives_up(int max_iterations, int violated) {
        if (iteration >= max_iterations) return true;
        if (patience == 0) return false;
        if (violated < fewest) {
            fewest = violated;
            progress = iteration;
        }
        return iteration - progress >= patience;
    }
};

/// A single shot gets at most so many threads. More were no faster on any problem tried, and with
/// 32 the small [[72,12,6]] code took 1.9 times as long, since they begin runs that are not needed.
constexpr int kMostForOneShot = 4;

/// Threads that work on one shot with the caller: they search its failed runs and, once the first
/// runs have not decided the shot, also do later runs. A thread that has done the BP of a group
/// of runs puts the failed ones back as searches, which any thread or the caller may take.
class Ensemble::Helpers {
  public:
    using Search = Run::Search;
    static constexpr int kGroup = 4;  // runs that a thread does side by side

    Helpers(const Shared& shared, int count) : shared_(shared) {
        // made here, so that what they throw reaches the caller
        for (int k = 0; k < count; ++k) tools_.push_back(std::make_unique<Tools>(shared));
        try {
            for (int k = 0; k < count; ++k) threads_.emplace_back([this, k] { work(*tools_[k]); });
        } catch (...) {
            close();
            throw;
        }
    }
    ~Helpers() { close(); }
    int count() const { return static_cast<int>(tools_.size()); }

    /// What is submitted from now on belongs to this shot. Its data must stay until clear().
    void set_shot(std::span<const uint8_t> syndrome, std::span<const uint8_t> reduced,
                  std::span<const int> fixed, std::span<Run> runs) {
        syndrome_ = syndrome;
        reduced_ = reduced;
        fixed_ = fixed;
        runs_ = runs;
    }
    /// Search a failed run of the caller. Searches come before groups, lower runs first.
    void submit_search(int run) {
        {
            const std::lock_guard lock(mutex_);
            runs_[run].failure = nullptr;
            queue_search(run);
        }
        changed_.notify_one();
    }
    /// Do the runs first ... first + count - 1, at most kGroup.
    void submit_runs(int first, int count) {
        {
            const std::lock_guard lock(mutex_);
            for (int run = first; run < first + count; ++run) {
                runs_[run].search = Search::kWaiting;
                runs_[run].failure = nullptr;
            }
            groups_.push_back({first, count});
        }
        changed_.notify_one();
    }
    /// Groups that no thread has begun.
    int waiting_groups() {
        const std::lock_guard lock(mutex_);
        return static_cast<int>(groups_.size());
    }
    /// The state of a run. A search that waits while every thread is busy is taken back, and the
    /// result is kQueued: the caller does it. If a thread is free, it takes the search: kTaken.
    Search claim(int run) {
        const std::lock_guard lock(mutex_);
        Search& state = runs_[run].search;
        if (state != Search::kQueued) return state;
        if (busy_ < count()) return Search::kTaken;
        searches_.erase(std::find(searches_.begin(), searches_.end(), run));
        state = Search::kNone;
        return Search::kQueued;
    }
    /// Wait until claim(run) has something for the caller: the result, or the search itself.
    void wait_for(int run) {
        std::unique_lock lock(mutex_);
        done_.wait(lock, [&] {
            const Search state = runs_[run].search;
            return state == Search::kDone || (state == Search::kQueued && busy_ == count());
        });
    }
    /// Drop what is left of the shot and wait until no thread uses its data.
    void clear() {
        std::unique_lock lock(mutex_);
        searches_.clear();
        groups_.clear();
        cancel_.store(true);
        done_.wait(lock, [&] { return busy_ == 0; });
        cancel_.store(false);
    }

  private:
    struct Group {
        int first, count;
    };
    struct Tools {
        explicit Tools(const Shared& shared) : searcher(shared), bp(shared.graph) {}
        Searcher searcher;
        LaneBP<kGroup> bp;
    };

    void close() {
        {
            const std::lock_guard lock(mutex_);
            closing_ = true;
            cancel_.store(true);
        }
        changed_.notify_all();
        for (std::thread& thread : threads_) thread.join();
        threads_.clear();
    }

    // with the mutex
    void queue_search(int run) {
        runs_[run].search = Search::kQueued;
        searches_.insert(std::upper_bound(searches_.begin(), searches_.end(), run), run);
    }

    void work(Tools& tools) {
        std::unique_lock lock(mutex_);
        for (;;) {
            changed_.wait(lock, [&] { return closing_ || !searches_.empty() || !groups_.empty(); });
            if (closing_) return;
            ++busy_;
            if (!searches_.empty()) {
                const int run = searches_.front();
                searches_.erase(searches_.begin());
                runs_[run].search = Search::kTaken;
                done_.notify_all();  // with every thread busy, the caller may take a search back
                lock.unlock();
                std::exception_ptr failure;
                try {
                    if (!cancel_.load())
                        tools.searcher.search(syndrome_, fixed_, runs_[run].reliability,
                                              runs_[run].shortlist, &cancel_);
                } catch (...) {
                    failure = std::current_exception();
                }
                lock.lock();
                runs_[run].failure = failure;
                runs_[run].search = Search::kDone;
            } else {
                const Group group = groups_.front();
                groups_.pop_front();
                done_.notify_all();
                lock.unlock();
                std::exception_ptr failure;
                try {
                    run_bp(group, tools.bp);
                } catch (...) {
                    failure = std::current_exception();
                }
                lock.lock();
                for (int run = group.first; run < group.first + group.count; ++run) {
                    if (failure || cancel_.load() || runs_[run].converged) {
                        runs_[run].failure = failure;
                        runs_[run].search = Search::kDone;
                    } else {
                        queue_search(run);
                    }
                }
                changed_.notify_all();
            }
            --busy_;
            done_.notify_all();
        }
    }

    void run_bp(const Group& group, LaneBP<kGroup>& bp) {
        std::array<Progress, kGroup> lanes{};
        for (int lane = 0; lane < group.count; ++lane) {
            lanes[lane].patience = runs_[group.first + lane].patience;
            bp.start(lane, reduced_, shared_.row(shared_.weights, group.first + lane),
                     shared_.scalings[group.first + lane],
                     shared_.row(shared_.gammas, group.first + lane));
        }
        unsigned active = (1u << group.count) - 1;
        while (active != 0 && !cancel_.load()) {
            const unsigned converged = bp.iterate(active);
            for (int lane = 0; lane < group.count; ++lane) {
                if (!(active >> lane & 1)) continue;
                Progress& p = lanes[lane];
                ++p.iteration;
                const bool success = converged >> lane & 1;
                if (!success &&
                    !p.gives_up(shared_.settings.max_iterations, bp.violated_on_the_way(lane)))
                    continue;
                runs_[group.first + lane].take(bp, lane, p.iteration, success, false);
                active &= ~(1u << lane);
            }
        }
    }

    const Shared& shared_;
    std::mutex mutex_;
    std::condition_variable changed_, done_;
    std::vector<int> searches_;  // runs, ascending
    std::deque<Group> groups_;
    int busy_ = 0;  // threads at work
    bool closing_ = false;
    CancelFlag cancel_{false};
    std::span<const uint8_t> syndrome_, reduced_;
    std::span<const int> fixed_;
    std::span<Run> runs_;
    std::vector<std::unique_ptr<Tools>> tools_;
    std::vector<std::thread> threads_;
};

/// What one thread needs.
class Ensemble::Worker {
  public:
    using Next = std::function<bool(size_t&, std::span<const uint8_t>&)>;
    using Sink = std::function<void(size_t, const EnsembleResult&)>;
    virtual ~Worker() = default;
    /// Decode the shots that `next` hands out until it returns false. `slots` shots at a time.
    virtual void decode(int slots, const Next& next, const Sink& sink) = 0;
    /// The words of shots with weights of their own, up to `slots` at a time. Without helpers.
    virtual std::vector<EnsembleCandidates> candidates(int slots,
                                                       std::span<const WeightedShot> shots) = 0;
    virtual const std::vector<DescendedCandidate>& words() const = 0;
};

template <int kLanes>
class Ensemble::LaneWorker : public Ensemble::Worker {
  public:
    /// With helpers, for one shot at a time. decode() needs the estimator, candidates() does not.
    explicit LaneWorker(const Shared& shared, Helpers* helpers = nullptr, bool estimates = true)
        : shared_(shared),
          settings_(shared.settings),
          bp_(shared.graph),
          searcher_(shared),
          helpers_(helpers) {
        if (estimates) estimator_.emplace(shared.problem, shared.estimator, shared.moves);
    }

    void decode(int slots, const Next& next, const Sink& sink) override {
        decode(slots, next, [&](const Shot& shot) { sink(shot.id, shot.result); }, {});
    }

    std::vector<EnsembleCandidates> candidates(int slots,
                                               std::span<const WeightedShot> shots) override {
        std::vector<EnsembleCandidates> out(shots.size());
        size_t given = 0;
        decode(
            slots,
            [&](size_t& id, std::span<const uint8_t>& syndrome) {
                if (given == shots.size()) return false;
                id = given++;
                syndrome = shots[id].syndrome;
                return true;
            },
            [&](Shot& shot) {
                EnsembleCandidates& found = out[shot.id];
                found.words = std::move(shot.words);
                for (const Class& c : shot.classes) found.classes.push_back({c.label, c.votes});
                found.runs_used = shot.result.runs_used;
                found.converged_runs = shot.result.converged_runs;
                found.searches = shot.result.searches;
            },
            shots);
        return out;
    }

    const std::vector<DescendedCandidate>& words() const override {
        static const std::vector<DescendedCandidate> none;
        return shots_.empty() ? none : shots_[0].words;
    }

  private:
    struct Shot;

    /// weighted: empty, or the shots by their ids.
    template <typename Done>
    void decode(int slots, const Next& next, const Done& sink,
                std::span<const WeightedShot> weighted) {
        if (static_cast<int>(shots_.size()) < slots) shots_.resize(slots);
        weighed_ = nullptr;
        for (Shot& shot : shots_) shot.busy = false;
        lanes_.fill(Lane{});
        const struct Clear {
            Helpers* helpers;
            ~Clear() {
                if (helpers) helpers->clear();
            }
        } clear{helpers_};
        bool more = true;
        const auto admit = [&](Shot& shot) {
            std::span<const uint8_t> syndrome;
            while (more) {
                if (!next(shot.id, syndrome)) {
                    more = false;
                    return false;
                }
                if (begin(shot, syndrome, weighted.empty() ? nullptr : &weighted[shot.id]))
                    return true;
                sink(shot);  // the zero syndrome
            }
            return false;
        };
        for (;;) {
            unsigned active = 0;
            bool any = false;
            for (int k = 0; k < slots; ++k)
                if (!shots_[k].busy && !admit(shots_[k])) continue;
            for (int k = 0; k < slots; ++k) any |= shots_[k].busy;
            if (!any) return;
            fill_lanes(slots);
            for (int lane = 0; lane < kLanes; ++lane)
                if (lanes_[lane].shot) active |= 1u << lane;
            // only with helpers: every run that may start here has ended, and the next run to use
            // is in their hands
            if (active == 0) helpers_->wait_for(shots_[0].used);
            const unsigned converged = active ? bp_.iterate(active) : 0;
            for (int lane = 0; lane < kLanes; ++lane) {
                Lane& l = lanes_[lane];
                if (!l.shot) continue;
                ++l.iteration;
                const bool success = converged >> lane & 1;
                if (success || l.gives_up(settings_.max_iterations, bp_.violated_on_the_way(lane)))
                    finish_run(lane, success);
            }
            for (int k = 0; k < slots; ++k) {
                Shot& shot = shots_[k];
                if (!shot.busy || !advance(shot)) continue;
                for (Lane& l : lanes_)
                    if (l.shot == &shot) l = Lane{};
                shot.busy = false;
                if (helpers_) helpers_->clear();
                sink(shot);
            }
        }
    }

    static constexpr int kKeptRuns = 16;
    /// Runs that may be started beyond those used if the patience of a run depends on earlier runs:
    /// as many as there are lanes. Fixed, so that the result does not depend on the lanes.
    static constexpr int kLag = 8;
    struct Class {
        Label label;
        int64_t votes;
        Cost lowest;
        bool converged;  // whether a converged run has found it
    };
    struct Shot {
        bool busy = false;
        bool searching = false;  // whether failed runs are searched
        size_t id = 0;
        const WeightedShot* own = nullptr;  // with weights of its own
        int max_runs = 0;
        std::vector<uint8_t> syndrome, reduced;
        std::vector<int> fixed;
        int started = 0, used = 0, failed = 0;  // runs
        Cost cheapest = 0;                      // of the words
        int found = 0;                          // runs used when it was found
        std::vector<Run> runs;
        std::vector<DescendedCandidate> words;
        FlatHashSet seen{1024};
        std::vector<Class> classes;
        std::vector<uint8_t> scattered;  // by the number of runs used
        EnsembleResult result;
    };
    struct Lane : Progress {
        Shot* shot = nullptr;
        int run = 0;
    };

    /// Returns false if the shot is already decoded.
    bool begin(Shot& shot, std::span<const uint8_t> syndrome, const WeightedShot* own) {
        shot.result = {};
        shot.own = own;
        shot.max_runs = own ? own->max_runs : shared_.max_runs;
        shot.syndrome.assign(syndrome.begin(), syndrome.end());
        shot.words.clear();
        if (!own && std::all_of(syndrome.begin(), syndrome.end(), [](uint8_t s) { return s == 0; }))
            return false;
        if (!shared_.unit_rows.reduce(syndrome, shot.reduced, shot.fixed))
            throw std::invalid_argument("no error has this syndrome");
        shot.busy = true;
        shot.searching = settings_.search_every > 0 && settings_.search_after == 0;
        // few shots need many runs: the later ones do not keep their vectors
        for (int run = kKeptRuns; run < shot.started; ++run) shot.runs[run].release();
        shot.started = shot.used = shot.failed = 0;
        shot.runs.resize(shot.max_runs);
        for (Run& run : shot.runs) {
            run.done = run.searched = false;
            run.search = Run::Search::kNone;
        }
        shot.seen.clear();
        shot.classes.clear();
        shot.scattered.assign(1, 0);
        if (helpers_) helpers_->set_shot(shot.syndrome, shot.reduced, shot.fixed, shot.runs);
        return true;
    }

    /// Runs that the shot will certainly use, beyond those already used.
    int needed(const Shot& shot) const {
        const int after = settings_.votes_after_convergence;
        const int least = std::min(settings_.lone_votes, settings_.votes);
        const int fewest = after > 1 ? std::min(least, after) : least;
        int64_t missing = fewest;
        for (const Class& c : shot.classes)
            missing = std::min(missing, (after > 1 && c.converged ? after : fewest) - c.votes);
        return missing <= 0 ? 1 : static_cast<int>((missing - 1) / converged_votes() + 1);
    }

    /// Votes of a converged run.
    int converged_votes() const {
        if (settings_.votes_after_convergence > 1) return 1;
        return std::max(settings_.agree_votes, settings_.lone_votes);
    }

    bool can_start(const Shot& shot) const {
        if (!shot.busy || shot.started == shot.max_runs) return false;
        if (shot.started - shot.used >= most_ahead()) return false;
        const int before = shot.started - settings_.chains;
        return settings_.chains == 0 || before < 0 || shot.runs[before].done;
    }

    /// Runs that may be started beyond those used.
    int most_ahead() const {
        const int most =
            helpers_ ? Helpers::kGroup * (2 * helpers_->count() + 1) : shared_.max_runs;
        return settings_.long_patience > 0 ? std::min(most, kLag) : most;
    }

    /// The patience of a run that starts now. It depends only on the runs before run - kLag + 1.
    int patience(const Shot& shot, int run) const {
        const bool longer =
            settings_.long_patience > 0 && run >= kLag && shot.scattered[run - kLag + 1];
        return longer ? settings_.long_patience : settings_.patience;
    }

    /// Whether there are votes and no class has more than the share `scatter` of them.
    bool is_scattered(const Shot& shot) const {
        int64_t most = 0, all = 0;
        for (const Class& c : shot.classes) {
            most = std::max(most, c.votes);
            all += c.votes;
        }
        return all > 0 && most <= settings_.scatter * static_cast<double>(all);
    }

    /// Give later runs to the helpers if the first ones have not decided the shot.
    void share_runs(Shot& shot) {
        constexpr int kGroup = Helpers::kGroup;
        if (settings_.chains > 0 || settings_.search_every != 1 || !shot.searching ||
            shot.used < kLanes)
            return;
        for (int queued = helpers_->waiting_groups(); queued < helpers_->count(); ++queued) {
            const int count = std::min(kGroup, shared_.max_runs - shot.started);
            if (count == 0 || shot.started + count - shot.used > most_ahead()) return;
            for (int run = shot.started; run < shot.started + count; ++run)
                shot.runs[run].patience = patience(shot, run);
            helpers_->submit_runs(shot.started, count);
            shot.started += count;
        }
    }

    void fill_lanes(int slots) {
        if (helpers_ && shots_[0].busy) share_runs(shots_[0]);
        for (int lane = 0; lane < kLanes; ++lane) {
            if (lanes_[lane].shot) continue;
            Shot* chosen = nullptr;
            // first the runs that are needed, oldest shot first, then runs ahead of time
            for (int k = 0; k < slots && !chosen; ++k)
                if (can_start(shots_[k]) && shots_[k].started - shots_[k].used < needed(shots_[k]))
                    chosen = &shots_[k];
            for (int k = 0; k < slots; ++k)
                if (can_start(shots_[k]) &&
                    (!chosen ||
                     (chosen->started - chosen->used >= needed(*chosen) &&
                      shots_[k].started - shots_[k].used < chosen->started - chosen->used)))
                    chosen = &shots_[k];
            if (!chosen) return;
            start_run(*chosen, lane);
        }
    }

    void start_run(Shot& shot, int lane) {
        const int run = shot.started++;
        const bool first = run < std::max(1, settings_.chains);
        lanes_[lane] = {{patience(shot, run)}, &shot, run};
        const int row = shot.own ? shot.own->first_run + run : run;
        std::span<const float> weights = shared_.row(shared_.weights, row);
        if (shot.own) {
            const std::span<const int> columns = shared_.unit_rows.columns();
            run_weights_.resize(columns.size());
            for (size_t j = 0; j < columns.size(); ++j)
                run_weights_[j] = shot.own->weights[columns[j]] * weights[j];
            weights = run_weights_;
        }
        std::span<const float> posterior;
        if (!first && settings_.chains > 0) {
            posterior = shot.runs[run - settings_.chains].posterior;
        }
        bp_.start(lane, shot.reduced, weights, shared_.scalings[row],
                  shared_.row(shared_.gammas, row), posterior);
    }

    void finish_run(int lane, bool converged) {
        Lane& l = lanes_[lane];
        Run& run = l.shot->runs[l.run];
        if (!converged && run.reliability.empty() && !spare_.empty()) {
            run.reliability = std::move(spare_.back());
            spare_.pop_back();
        }
        run.take(bp_, lane, l.iteration, converged, settings_.chains > 0);
        run.done = true;
        if (!converged && l.shot->searching) offer_search(l.run);
        l = Lane{};
    }

    /// Let a helper search this run if every failed run is searched.
    void offer_search(int run) {
        if (helpers_ && settings_.search_every == 1) helpers_->submit_search(run);
    }

    /// Use the runs that have ended, in order. Returns whether the shot is decoded.
    bool advance(Shot& shot) {
        bool stop = false;
        for (; !stop && shot.used < shot.max_runs && is_ready(shot); note_votes(shot)) {
            if (is_idle(shot)) {
                stop = true;
                break;
            }
            Run& run = shot.runs[shot.used++];
            shot.result.bp_iterations += run.iterations;
            if (run.converged) {
                ++shot.result.converged_runs;
                add_converged(shot, run);
                stop = settled(shot);
            }
            if (settings_.search_every == 0) continue;
            int waiting = run.converged ? 0 : 1;  // failed runs that now count for a search
            if (!shot.searching) {
                if (shot.used < settings_.search_after || shot.result.converged_runs > 0) continue;
                shot.searching = true;
                waiting = shot.used;
                for (int k = 0; k < shot.started; ++k)
                    if (shot.runs[k].done && !shot.runs[k].converged) offer_search(k);
            }
            for (int k = 0; k < waiting && !stop; ++k)
                if (++shot.failed % settings_.search_every == 0)
                    stop = search(shot) && settled(shot);
        }
        if (!stop && shot.used < shot.max_runs) return false;
        if (shot.words.empty()) search(shot);
        shot.result.runs_used = shot.used;
        if (!shot.own) shot.result.support = estimator_->estimate(shot.words).support;
        return true;
    }

    /// The searcher with the weights of this shot.
    Searcher& searcher(const Shot& shot) {
        if (shot.own && shot.own != weighed_) {
            searcher_.set_weights(shot.own->weights);
            weighed_ = shot.own;
        }
        return searcher_;
    }

    /// After each run used: what the patience of later runs depends on.
    void note_votes(Shot& shot) const {
        if (settings_.long_patience > 0) shot.scattered.push_back(is_scattered(shot));
    }

    /// Whether the next run can be used. In the hands of a helper it is not, until its search is
    /// done or handed back.
    bool is_ready(Shot& shot) {
        Run& run = shot.runs[shot.used];
        if (!helpers_ || !shot.searching || (run.done && run.converged)) return run.done;
        if (shot.used == shot.started) return false;
        switch (helpers_->claim(shot.used)) {
            case Run::Search::kDone:
                if (run.failure) std::rethrow_exception(run.failure);
                [[fallthrough]];
            case Run::Search::kQueued:  // taken back: its BP is over, the search is done here
                run.done = true;
                [[fallthrough]];
            case Run::Search::kNone:
                return run.done;
            default:
                return false;
        }
    }

    bool is_idle(const Shot& shot) const {
        return settings_.idle_runs > 0 && !shot.words.empty() &&
               shot.used - shot.found >= std::max(settings_.idle_runs, shot.found);
    }

    void add_converged(Shot& shot, const Run& run) {
        DescendedCandidate word;
        const std::span<const int> columns = shared_.unit_rows.columns();
        word.support.reserve(run.support.size() + shot.fixed.size());
        for (int column : run.support) word.support.push_back(columns[column]);
        if (!shot.fixed.empty()) {
            word.support.insert(word.support.end(), shot.fixed.begin(), shot.fixed.end());
            std::sort(word.support.begin(), word.support.end());
        }
        searcher(shot).lower(word);
        add_word(shot, std::move(word), converged_votes(), true);
    }

    void add_word(Shot& shot, DescendedCandidate&& word, int votes, bool converged = false) {
        const auto known = std::find_if(shot.classes.begin(), shot.classes.end(),
                                        [&](const Class& c) { return c.label == word.label; });
        if (known == shot.classes.end()) {
            shot.classes.push_back({word.label, votes, word.cost, converged});
        } else {
            known->votes += votes;
            known->lowest = std::min(known->lowest, word.cost);
            known->converged |= converged;
        }
        if (shot.words.empty() || word.cost < shot.cheapest) {
            shot.cheapest = word.cost;
            shot.found = shot.used;
        }
        if (shot.seen.insert(support_hash(word.support), 0, nullptr))
            shot.words.push_back(std::move(word));
    }

    bool settled(const Shot& shot) const {
        if (shot.classes.empty()) return false;
        const Class* lead = &shot.classes[0];
        for (const Class& c : shot.classes)
            if (c.lowest < lead->lowest) lead = &c;
        const int after = lead->converged ? settings_.votes_after_convergence : 0;
        if (lead->votes >= std::max(settings_.votes, after)) return true;
        if (shot.classes.size() == 1)
            return lead->votes >= (after > 1 ? after : settings_.lone_votes);
        if (lead->votes < std::max(settings_.agree_votes, after)) return false;
        for (const Class& c : shot.classes)
            if (&c != lead && (c.votes > 0 || from_cost(c.lowest - lead->lowest) < settings_.gap))
                return false;
        return true;
    }

    /// OSD on the used run that failed with the fewest unsatisfied checks and has not been
    /// searched. Returns whether there was one.
    bool search(Shot& shot) {
        Run* best = nullptr;
        for (int k = 0; k < shot.used; ++k) {
            Run& run = shot.runs[k];
            if (!run.converged && !run.searched && (!best || run.residual < best->residual))
                best = &run;
        }
        if (!best) return false;
        best->searched = true;
        std::vector<DescendedCandidate>& shortlist = helpers_ ? best->shortlist : shortlist_;
        const int index = static_cast<int>(best - shot.runs.data());
        for (;;) {
            const Run::Search state = helpers_ ? helpers_->claim(index) : Run::Search::kNone;
            if (state == Run::Search::kDone) {
                if (best->failure) std::rethrow_exception(best->failure);
                break;
            }
            if (state == Run::Search::kNone || state == Run::Search::kQueued) {
                searcher(shot).search(shot.syndrome, shot.fixed, best->reliability, shortlist);
                // No run is searched twice: the next one that fails here writes to the same memory,
                // which is still in the caches. The runs of helpers take memory of their own.
                if (!helpers_) spare_.push_back(std::exchange(best->reliability, {}));
                break;
            }
            helpers_->wait_for(index);
        }
        ++shot.result.searches;
        size_t cheapest = 0;
        for (size_t k = 1; k < shortlist.size(); ++k)
            if (shortlist[k].cost < shortlist[cheapest].cost) cheapest = k;
        for (size_t k = 0; k < shortlist.size(); ++k)
            add_word(shot, std::move(shortlist[k]), k == cheapest ? 1 : 0);
        return true;
    }

    const Shared& shared_;
    const EnsembleSettings& settings_;
    LaneBP<kLanes> bp_;
    Searcher searcher_;
    std::optional<FreeEnergyEstimator> estimator_;
    Helpers* helpers_;
    std::deque<Shot> shots_;
    std::array<Lane, kLanes> lanes_;
    std::vector<DescendedCandidate> shortlist_;
    std::vector<std::vector<float>> spare_;  // reliabilities of runs that have been searched
    const WeightedShot* weighed_ = nullptr;  // the shot whose weights the searcher has
    std::vector<float> run_weights_;         // scratch: of a run of such a shot
};

Ensemble::Ensemble(const Problem& problem, const SearchSettings& search,
                   const FreeEnergySettings& estimator, const EnsembleSettings& settings,
                   int max_runs, std::span<const float> weights, std::span<const float> gammas,
                   std::span<const float> scalings, int threads)
    : threads_(threads) {
    if (threads < 1) throw std::invalid_argument("threads must be at least 1");
    const size_t all = static_cast<size_t>(std::max(max_runs, 0)) * problem.num_columns();
    if (max_runs < 1 || scalings.size() != static_cast<size_t>(max_runs) || weights.size() != all ||
        (!gammas.empty() && gammas.size() != all))
        throw std::invalid_argument("the tables need one row per run");
    if (settings.max_iterations < 1 || settings.patience < 0 || settings.chains < 0 ||
        settings.votes < 1 || settings.agree_votes < 1 || settings.lone_votes < 1 ||
        settings.search_every < 0 || settings.search_after < 0 || settings.idle_runs < 0 ||
        settings.votes_after_convergence < 0 || settings.long_patience < 0 ||
        (settings.long_patience > 0 &&
         (settings.patience == 0 || settings.long_patience < settings.patience)) ||
        !(settings.scatter >= 0 && settings.scatter <= 1))
        throw std::invalid_argument("invalid settings of the runs");
    if (settings.chains > 0 && gammas.empty())
        throw std::invalid_argument("chains need memory strengths");
    // the sign of a NaN depends on the order of the operands, which the compiler is free to choose
    const auto has_nan = [](std::span<const float> table) {
        return std::any_of(table.begin(), table.end(), [](float x) { return std::isnan(x); });
    };
    if (has_nan(weights) || has_nan(gammas) || has_nan(scalings))
        throw std::invalid_argument("the tables must not hold NaN");
    auto shared = std::make_shared<Shared>(problem, search, estimator, settings, max_runs);
    const std::span<const int> columns = shared->unit_rows.columns();
    const auto keep = [&](std::span<const float> table, std::vector<float>& out) {
        for (int run = 0; run < max_runs && !table.empty(); ++run)
            for (int column : columns)
                out.push_back(table[static_cast<size_t>(run) * problem.num_columns() + column]);
    };
    keep(weights, shared->weights);
    keep(gammas, shared->gammas);
    shared->scalings.assign(scalings.begin(), scalings.end());
    shared_ = std::move(shared);
    if (threads > 1)
        helpers_ = std::make_unique<Helpers>(*shared_, std::min(threads, kMostForOneShot) - 1);
    single_ = std::make_unique<LaneWorker<4>>(*shared_, helpers_.get());
}

Ensemble::Ensemble(std::shared_ptr<const Shared> shared)
    : shared_(std::move(shared)), threads_(1) {}

Ensemble::~Ensemble() = default;

std::unique_ptr<Ensemble> Ensemble::sibling() const {
    return std::unique_ptr<Ensemble>(new Ensemble(shared_));
}

int Ensemble::num_rows() const { return shared_->problem.num_rows; }
int Ensemble::num_columns() const { return shared_->problem.num_columns(); }
int Ensemble::num_observables() const { return shared_->problem.observable_rows.size(); }
const std::vector<DescendedCandidate>& Ensemble::words() const {
    static const std::vector<DescendedCandidate> none;
    return single_ ? single_->words() : none;
}

void Ensemble::observables_of(std::span<const int> support, std::span<uint8_t> flips) const {
    std::fill(flips.begin(), flips.end(), 0);
    for (int column : support)
        for (int k : shared_->observables_of_column[column]) flips[k] ^= 1;
}

EnsembleResult Ensemble::decode(std::span<const uint8_t> syndrome) {
    if (!single_) single_ = std::make_unique<LaneWorker<4>>(*shared_);  // of a sibling
    EnsembleResult result;
    bool given = false;
    single_->decode(
        1,
        [&](size_t& id, std::span<const uint8_t>& s) {
            if (given) return false;
            id = 0;
            s = syndrome;
            return given = true;
        },
        [&](size_t, const EnsembleResult& r) { result = r; });
    return result;
}

std::vector<EnsembleCandidates> Ensemble::candidates(std::span<const WeightedShot> shots) {
    for (const WeightedShot& shot : shots) {
        if (shot.syndrome.size() != static_cast<size_t>(num_rows()) ||
            shot.weights.size() != static_cast<size_t>(num_columns()))
            throw std::invalid_argument(
                "a shot needs one entry per check and one weight per column");
        if (shot.first_run < 0 || shot.max_runs < 1 ||
            shot.max_runs > shared_->max_runs - shot.first_run)
            throw std::invalid_argument("the runs of a shot must be in the table");
        for (float weight : shot.weights)
            if (!(weight >= 0 && std::isfinite(weight)))
                throw std::invalid_argument("weights must be finite and not negative");
    }
    if (!weighted_) weighted_ = std::make_unique<LaneWorker<8>>(*shared_, nullptr, false);
    return weighted_->candidates(8, shots);
}

void Ensemble::decode_batch(std::span<const uint8_t> syndromes, size_t num_shots,
                            const std::function<void(size_t, const EnsembleResult&)>& sink,
                            const std::function<bool()>& keep_going) {
    if (syndromes.size() != num_shots * num_rows())
        throw std::invalid_argument("syndromes must have one entry per shot and check");
    if (num_shots == 1) {  // faster in fewer lanes, with all threads
        sink(0, decode(syndromes));
        return;
    }
    int threads = useful_threads(threads_, num_shots);
    // Eight lanes take fewer instructions, four half of the memory. If even four are too much for
    // the cache, two threads on one core slow each other down more than they gain. The results are
    // the same, so the choice may depend on the machine.
    const size_t memory = shared_->memory_of_bp();
    if (threads * memory / 2 > shared_cache()) threads = std::min(threads, usable_cores());
    const int lanes = threads * memory > shared_cache() ? 4 : 8;
    if (lanes != std::exchange(batch_lanes_, lanes)) batch_.clear();
    if (static_cast<int>(batch_.size()) < threads) batch_.resize(threads);
    decode_shots(num_shots, threads, keep_going, [&](int thread, ShotQueue& queue) {
        std::unique_ptr<Worker>& worker = batch_[thread];
        if (!worker && lanes == 4) worker = std::make_unique<LaneWorker<4>>(*shared_);
        if (!worker) worker = std::make_unique<LaneWorker<8>>(*shared_);
        worker->decode(
            lanes,  // a shot for each
            [&](size_t& id, std::span<const uint8_t>& s) {
                const std::optional<size_t> shot = queue.next(thread);
                if (!shot) return false;
                id = *shot;
                s = syndromes.subspan(id * num_rows(), num_rows());
                return true;
            },
            sink);
    });
}

}  // namespace feed
