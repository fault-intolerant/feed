#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "loss_graph.hpp"

namespace feed::atom_loss {

/// Sum over the loss times of the atoms of one shot.
///
/// A lost atom covers some columns with fair random bits. Which ones depends on its loss time. A
/// covered column is fair, and any other column is a bit with the bias x_j = E[(-1)^bit]. The sum
/// is
///     Z(x) = sum_t P(t, flags) prod_j (1 + x_j q_j(t)) / (1 + x_j),
/// with q_j(t) = 0 if column j is covered, or 1. For a word, x_j has the opposite sign where the
/// word has a fault.
///
/// If flags can be wrong, "not lost" is one more loss time that covers nothing, and an atom without
/// a flag can be lost too. Atoms with only one possible time are not in the sum: with exact flags,
/// those without a flag.
///
/// Two atoms depend on each other if they met at a gate or can cover the same column. All this
/// between the same atoms is one link, with a small table. Many atoms make a chain instead, because
/// a table grows exponentially with them. The sum is done by belief propagation on the graph of the
/// atoms and the links: ln Z is minus the Bethe free energy. This is exact without loops, and the
/// time is linear in the number of atoms. After some columns got the opposite bias, only the
/// messages near them are computed again.
class LossTimes {
  public:
    explicit LossTimes(const LossGraph& graph);  // must outlive this object
    void start(const uint8_t* flags);

    static constexpr int kFree = -1, kFair = -2;
    /// Place of a column in the lists by atom and link, or kFree if nothing can cover it, or kFair
    /// if it is always covered.
    int place(int column) const { return place_[column]; }
    int places() const { return static_cast<int>(columns_.size()); }
    int column(int place) const { return columns_[place]; }
    /// The columns of an atom alone, and the shared ones of a link. A part is an atom, or atoms() +
    /// a link.
    int atoms() const { return static_cast<int>(atoms_.size()); }
    int parts() const { return atoms() + static_cast<int>(links_.size()); }
    int part_of(int place) const { return part_of_[place]; }
    int first_place(int part) const { return first_place_[part]; }
    int end_place(int part) const { return first_place_[part + 1]; }
    int sites() const { return static_cast<int>(prior_.size()); }
    /// Atoms that are connected by links are one group.
    int groups() const { return groups_; }
    int group_of(int place) const { return group_of_[part_of_[place]]; }
    int group_of_part(int part) const { return group_of_[part]; }

    /// The messages and the sum for one set of biases
    struct State {
        std::vector<double> bias;        // by place
        std::vector<double> site, mass;  // weight of every loss site, and of every state of an atom
        std::vector<double> in, out;  // messages to and from the atoms, by the classes of every end
        std::vector<double> table;    // of the links
        std::vector<double> factor;   // of the sum, by part
        std::vector<int> changed;     // parts, since the last full sum
        std::vector<char> is_changed;
        std::vector<uint64_t> later,
            earlier;                  // atoms with news for the later and for the earlier ones
        std::vector<char> is_unsent;  // atoms that changed after their last `send`
        mutable std::vector<double> scratch, weights, before, after,
            next;  // the last three: of a chain
    };
    /// Everything new, for the biases of all columns of the graph
    void solve(std::span<const double> bias, State& state) const;
    double log_sum(const State& state) const;
    /// Gives some columns of a copy of `base` the opposite bias, and returns the change of ln Z.
    /// Afterwards `changed` has all parts that are different, and `restore` makes the state a copy
    /// again. Before that, columns of other groups can follow.
    double flip(std::span<const int> places, const State& base, State& state) const;
    void restore(const State& base, State& state,
                 size_t first = 0) const;  // only `changed` from `first` on
    /// Puts a part on the list `changed`
    void mark(int part, State& state) const {
        if (!std::exchange(state.is_changed[part], 1)) state.changed.push_back(part);
    }
    /// Leaves only the loss times at which nothing covers this column.
    void exclude(int place, State& state) const;
    /// For every column of a part the probability that nothing covers it, given all other columns,
    /// by place. For an atom also the probability of every loss site.
    void quiet(const State& state, int part, double* quiet, double* sites) const;
    /// The same for all columns of the graph
    void quiet(const State& state, std::vector<double>& out) const;
    /// The probability that an atom covers none of two columns of its own. sites: by `quiet`.
    double none(int place, int other, const double* sites) const;
    /// For every pair of columns with a common source (LossGraph::pair_cols): the probability that
    /// nothing covers the two, over the product for each of them. Only from atoms that are perhaps
    /// not lost, because such an atom covers both or, most often, none. 1 for all others.
    void quiet_together(const State& state, std::vector<double>& out) const;
    /// The factor of the sum if some columns of one atom get the opposite bias. factors: of every
    /// such column, where it is covered. sites: by `quiet`.
    double ratio(std::span<const int> places, std::span<const double> factors, const double* sites,
                 std::vector<double>& scratch) const;

  private:
    struct Atom {
        int epoch, site, end_site;
        bool can_stay;  // the last site is survival
        int state = 0, states = 0;
        int first_end = 0, last_end = 0;  // in ends_at_
    };
    struct Cover {
        int atom, mask;
        int source, from;  // -1, or it acts only if this atom is lost at site `from` or later
        int next;          // of the same column
    };
    struct Gate {
        int a, site_a, b, site_b;
        const double* ratio;
    };
    // The table runs over the classes of the atoms, the first one fastest. For many atoms this is
    // too large. Then the link is a chain: atom by atom, all choices so far that make no difference
    // for the rest are one step, and the table runs over the steps after the last atom.
    struct Link {
        int end, last_end;
        int cell, cells;
        int covered;     // in covered_, the cells of every column
        int message;     // in message_of_
        int layer = -1;  // of a chain, in layers_
    };
    // One atom of a link. States that the link does not tell apart are one class.
    struct End {
        int atom, link, classes, stride;
        int message;  // in `in` and `out`
        int kind;     // in kinds_, the class of every state
    };
    struct Layer {
        int steps, next;  // before this atom. next: in next_, the step after it, by step and class
    };
    const LossGraph& g_;
    // By epoch: the pairs of columns with a common source that the atom can cover both, and their
    // masks
    struct Both {
        int pair;
        std::array<int, 2> masks;
    };
    std::vector<std::vector<Both>> both_;
    std::vector<int> chosen_{
        -1};  // by epoch: the number of sites, or 0. Before the first shot nothing fits
    std::vector<int> index_, place_, head_;  // by epoch, by column
    std::vector<Atom> atoms_;
    std::vector<double> prior_;  // of the sites
    std::vector<int> state_;     // of the sites, counted over all atoms
    std::vector<Cover> covers_;
    std::vector<Gate> gates_;
    std::vector<Link> links_;
    std::vector<End> ends_;
    std::vector<int> ends_at_, kinds_, sample_;  // sample_: a site of every state
    std::vector<double> gates_at_;               // factor of the gates, by cell
    std::vector<int> message_of_;  // by cell and end: the place of the class in `in` and `out`
    std::vector<char> covered_;
    std::vector<Layer> layers_;
    std::vector<int> next_;
    std::vector<int> touched_, columns_, part_of_, first_place_, group_of_, run_start_;
    struct Run {
        int first, end;
    };
    std::vector<Run> runs_;  // of loss sites that cover a column of one atom
    int groups_ = 0, messages_ = 0;

    // The links before they get their tables: the atoms, the gates and the columns
    struct Plan {
        std::vector<int> atoms, gates, columns;
    };
    const double* joint_prior(
        int epoch, const uint8_t* flags) const;  // of the sites and of survival with its flag
    bool choose_atoms(
        const uint8_t* flags);  // says if they are others than before, or have other sites
    void set_priors(const uint8_t* flags);
    void find_covers();
    std::vector<Plan> plan_links() const;
    void sort_atoms(std::vector<Plan>& plans);
    void merge_sites(const std::vector<Plan>& plans);
    void add_link(const Plan& plan);
    void add_chain(Link& link, const Plan& plan, const std::vector<std::vector<int>>& sites);
    void place_columns(const std::vector<Plan>& plans);
    std::span<const int> sites_of(int mask) const {
        return {g_.active_slots + g_.active_offsets[mask],
                g_.active_slots + g_.active_offsets[mask + 1]};
    }
    bool in_mask(const Cover& cover, int site) const;  // sites count from the first one of the atom
    std::span<const int> ends_of(int atom) const {
        return {ends_at_.data() + atoms_[atom].first_end, ends_at_.data() + atoms_[atom].last_end};
    }
    void scale(int place, double factor, double bias,
               State& state) const;  // of the sites, and the new bias
    void settle(State& state,
                size_t first) const;  // after `scale`, for the changed parts from `first` on
    void set_mass(int atom, State& state) const;
    void set_table(int link, State& state) const;
    void send(int atom,
              State& state) const;  // new out-messages and the new factor of an atom, if it changed
    void receive(int end, State& state) const;  // new in-messages from a link
    template <class F>
    void for_each_row(const Link& link, int end, bool all, const State& state, F use) const;
    const std::vector<double>& forward(const Link& link, int atoms,
                                       const State& state) const;  // weight of the steps
    template <class F>
    void for_each_cell(const Link& link, const State& state, F use) const;  // use(cell, weight)
    void propagate(State& state) const;
    void add_up(State& state,
                size_t first) const;  // the factors of the changed parts from `first` on
};

}  // namespace feed::atom_loss
