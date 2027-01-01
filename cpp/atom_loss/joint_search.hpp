#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "../flat_hash.hpp"
#include "joint_valleys.hpp"
#include "proposer.hpp"
#include "team.hpp"

namespace feed::atom_loss {

struct JointSearchSettings {
    JointInference::Settings inference;
    /// In ln P. Words further than the window above the best one are dropped. The search ends if
    /// the best class leads the next one by at least lead * (1 - ln v) / k. v is the part of the
    /// first runs that voted for it, and k the number of searches so far, two for each sweep. A
    /// larger lead, or no other class, counts as `lead`.
    double window, lead;
    /// First searches: up to first_searches times, more iterations of the inference and the runs of
    /// the ensemble for the first sector with the second one unknown. If the search ends here, the
    /// shot is clear.
    int first_searches;
    /// Other shots get up to `sweeps` sweeps over both sectors. Each one holds fixed the `beam`
    /// best new words of the first sector and searches the second one, and then the other way
    /// round. The first sweep holds free_words more words of the second sector, from a search with
    /// nothing known. Then come searches in both sectors near the lowest minima of `beam` classes.
    /// A sweep that lowered the energy is not the last one. Any other one is, if there is no new
    /// word of the first sector to hold.
    int sweeps, beam, free_words;
    /// Every shot that is not clear is searched so many times, each time from the start and with
    /// other runs of the table. A class keeps the largest weight that a search found for it.
    int repeats;
};

/// Search over the words of both sectors. All words are compared by their joint energy. The result
/// does not depend on the number of threads.
class JointSearch {
  public:
    struct ClassScore {
        uint32_t label;  // of the first sector
        double score;    // ln P relative to the best class
    };
    struct Shot {  // borrowed
        const uint8_t *syndrome, *flags;
    };
    struct Result {
        /// Best first. For a shot that is clear after the first searches these are the best two of
        /// them.
        std::vector<ClassScore> classes;
        /// How often the classes were compared by their energies, in all searches together. 0 for a
        /// clear shot.
        int checks = 0;
        /// For how many changes a search made sums, the most of all searches. At most 500, see
        /// scores.
        int sums = 0;
    };
    /// What the runs of the ensemble find for a channel
    struct Answer {
        std::unique_ptr<const Proposer::Weights> weights;
        std::vector<int> flips;
        Proposer::Found found;
    };
    /// Without a second sector there are no sweeps. runs: null if the team makes the runs of the
    /// ensemble.
    JointSearch(Team& team, JointShot& shot, const SectorCode& first, const SectorCode* second,
                const JointSearchSettings& settings, RunSource* runs);
    /// The first search for each shot. The runs of all shots are made together, the results do not
    /// depend on that. repeat: the number of the search of these shots, which decides its runs.
    std::vector<Answer> begin(std::span<const Shot> shots, int repeat = 0);
    /// The rest and the repeats, also by another JointSearch. at_once: begin() was called last for
    /// this shot alone, by this object.
    Result finish(const Shot& shot, Answer first, bool at_once);
    /// The classes of these words of both sectors, without a search. All of them must have the
    /// syndrome of the shot. Every word descends to a minimum, however high it is.
    Result compare(const Shot& shot, const SparseLines& words);

  private:
    using Classes = std::pair<uint32_t, uint32_t>;
    using Valley = JointValleys::Valley;
    using Words = std::vector<std::vector<int>>;
    struct Member {
        explicit Member(const JointShot& shot)
            : valleys(shot), split(shot.links()), sum_of_sets(shot.links()) {}
        JointValleys valleys;
        ConnectedParts split;
        SumOfSets sum_of_sets;
        FlatHashSet compared{256};  // pairs of minima of which `recombine` made nothing better
        std::unique_ptr<Proposer> proposers[2];
    };
    struct Candidate {
        std::vector<int> word;
        double energy;
    };
    Team& team_;
    RunSource* const runs_;
    JointShot& shot_;
    const SectorCode* codes_[2];
    const JointSearchSettings& cfg_;
    std::vector<std::unique_ptr<Member>> members_;

    // The shot, and what the first searches tell
    const uint8_t* syndrome_ = nullptr;
    int searches_ = 0, repeat_ = 0, next_run_ = 0;
    std::map<uint32_t, int64_t> votes_;  // of the runs, for the classes
    int64_t all_votes_ = 0;

    // What the sweeps find
    std::map<Classes, Valley> valleys_;  // the lowest one
    double lowest_ = 0;                  // energy of the lowest word
    struct Minima {
        std::vector<Valley> found;
        // The changes of the lowest minimum, see sum_up: the other minima that they are for, and
        // all their words
        std::vector<Change> changes;
        size_t used = 0;
        FlatHashSet seen{64};
        double score = 0;  // ln of the weight of the words around the minima
        // The open changes that are marked, see Links: their total chance, and the most likely ones
        // with half of it
        std::pair<double, std::vector<int>> open(const Links& links,
                                                 std::span<const char> marked) const;
    };
    std::map<uint32_t, Minima> minima_;  // by class of the first sector
    FlatHashSet offered_{1024}, known_{256}, fixed_[2]{FlatHashSet(64), FlatHashSet(64)};
    FlatHashSet centres_{64};  // the minima that were searched near
    int checks_ = 0, sums_ = 0;

    Classes classes_of(std::span<const int> word) const;
    std::vector<int> part(std::span<const int> word, int sector) const;
    // For the present shot. Or one channel for each of these shots, with its first runs
    std::vector<Answer> ask(int sector, std::vector<Channel> channels,
                            std::span<const Shot> shots = {});
    std::vector<uint8_t> syndrome_after(const uint8_t* syndrome, int sector,
                                        std::span<const int> flips) const;
    // The lightest words from some runs for the same channel, in the joint index
    std::vector<Proposer::Word> words_of(int member, int sector, const Proposer::Weights& weights,
                                         std::span<const int> flips,
                                         std::span<const Proposer::Found> runs, int classes,
                                         int per_class);
    bool ends(int searches, double lead, uint32_t first) const;
    // first, now: what the first search gave. ready: whether shot_ still has the inference before
    // it. Otherwise it is repeated if this search was not enough. The scores are ln of the weights
    // relative to the configuration without faults, or to the best class of a clear shot.
    std::vector<ClassScore> classes(const Shot& shot, Answer first, bool ready);
    std::pair<Words, std::vector<ClassScore>> search_first(const Shot& shot, Answer now,
                                                           bool ready);
    std::vector<std::vector<Candidate>> complete(int sector, const std::vector<Answer>& answers,
                                                 const Words& others);
    void start_minima();
    void offer(const std::vector<std::vector<Candidate>>& lists);
    Words search(const Words& words, int sector);  // changes `sector`, and returns its best words
    void search_near_minima();
    void recombine();
    void pair_up(const Words& own);
    void offer(const std::vector<Candidate>& list, double window);
    void offer(const std::vector<Candidate>& list) { offer(list, cfg_.window); }
    void keep(const Valley& v);
    std::vector<const Valley*> ranked() const;
    std::vector<Valley> lowest_rivals() const;
    Words next_beam(int known);
    void add_free_words(Words& beam);
    void sum_up(int member, Minima& c, std::span<const char> marked);
    JointValleys& valleys(int member) { return members_[member]->valleys; }
    std::vector<ClassScore> scores();  // as classes()
};

}  // namespace feed::atom_loss
