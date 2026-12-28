#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

#include "ensemble.hpp"
#include "free_energy.hpp"
#include "osd_search.hpp"

namespace py = pybind11;
using namespace pybind11::literals;

namespace feed {
namespace {

constexpr std::chrono::milliseconds kSignalInterval{100};

template <typename T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <typename T>
std::span<const T> view(const Array<T>& array, int expected_size, const char* name) {
    if (array.ndim() != 1 || array.size() != expected_size)
        throw std::invalid_argument(std::string(name) + " must be a vector of length " +
                                    std::to_string(expected_size));
    return {array.data(), static_cast<size_t>(array.size())};
}

template <typename T>
std::vector<T> to_vector(const Array<T>& array) {
    return {array.data(), array.data() + array.size()};
}

template <typename T>
Array<T> to_array(const std::vector<T>& values) {
    return Array<T>(static_cast<py::ssize_t>(values.size()), values.data());
}

SparseLines to_lines(const Array<int>& offsets, const Array<int>& indices) {
    return {to_vector(offsets), to_vector(indices)};
}

/// One row per shot, corrections or observables.
Array<uint8_t> decode_batch(Ensemble& self, const Array<uint8_t>& syndromes, bool observables) {
    if (syndromes.ndim() != 2 || syndromes.shape(1) != self.num_rows())
        throw std::invalid_argument("syndromes must have one column per check");
    const auto shots = static_cast<size_t>(syndromes.shape(0));
    const auto width =
        static_cast<size_t>(observables ? self.num_observables() : self.num_columns());
    Array<uint8_t> out(std::vector<size_t>{shots, width});
    const std::span<const uint8_t> in{syndromes.data(), static_cast<size_t>(syndromes.size())};
    const std::span<uint8_t> rows{out.mutable_data(), shots * width};
    bool interrupted = false;
    {
        const py::gil_scoped_release release;
        // Let Ctrl-C end a long batch, without asking for the GIL at every shot.
        using Clock = std::chrono::steady_clock;
        auto next_check = Clock::now() + kSignalInterval;
        self.decode_batch(
            in, shots,
            [&](size_t shot, const EnsembleResult& result) {
                const std::span<uint8_t> row = rows.subspan(shot * width, width);
                if (observables) {
                    self.observables_of(result.support, row);
                } else {
                    std::fill(row.begin(), row.end(), 0);
                    for (int column : result.support) row[column] = 1;
                }
            },
            [&] {
                if (Clock::now() < next_check) return true;
                next_check = Clock::now() + kSignalInterval;
                const py::gil_scoped_acquire acquire;
                interrupted = PyErr_CheckSignals() != 0;
                return !interrupted;
            });
    }
    if (interrupted) throw py::error_already_set();
    return out;
}

void bind_problem(py::module_& m) {
    py::class_<Problem>(m, "Problem")
        .def(py::init([](int num_rows, const Array<int>& column_offsets,
                         const Array<int>& column_rows, const Array<int>& observable_offsets,
                         const Array<int>& observable_columns, const Array<int>& move_offsets,
                         const Array<int>& move_columns, const Array<double>& priors) {
                 return Problem{num_rows, to_lines(column_offsets, column_rows),
                                to_lines(observable_offsets, observable_columns),
                                to_lines(move_offsets, move_columns), to_vector(priors)};
             }),
             "num_rows"_a, "column_offsets"_a, "column_rows"_a, "observable_offsets"_a,
             "observable_columns"_a, "move_offsets"_a, "move_columns"_a, "priors"_a);

    py::class_<SearchSettings>(m, "SearchSettings")
        .def(py::init([](int pair_columns, int shortlist, bool keep_raw_supports,
                         int single_columns) {
                 return SearchSettings{pair_columns, shortlist, keep_raw_supports, single_columns};
             }),
             "pair_columns"_a, "shortlist"_a, "keep_raw_supports"_a = false,
             "single_columns"_a = -1);
}

void bind_search(py::module_& m) {
    py::class_<DescendedCandidate>(m, "DescendedCandidate")
        .def_property_readonly(
            "support", [](const DescendedCandidate& self) { return to_array(self.support); })
        .def_property_readonly("cost",
                               [](const DescendedCandidate& self) { return from_cost(self.cost); })
        .def_readonly("label", &DescendedCandidate::label)
        .def_property_readonly("raw_support", [](const DescendedCandidate& self) {
            return to_array(self.raw_support);
        });

    py::class_<OsdSearch>(m, "OsdSearch")
        .def(py::init<const Problem&, const SearchSettings&>(), "problem"_a, "settings"_a)
        .def_property_readonly("rank", &OsdSearch::rank)
        .def("search_shortlist",
             [](OsdSearch& self, const Array<uint8_t>& syndrome, const Array<double>& llrs) {
                 const auto s = view(syndrome, self.num_rows(), "syndrome");
                 const auto l = view(llrs, self.num_columns(), "llrs");
                 std::vector<DescendedCandidate> shortlist;
                 OsdSearch::Status status;
                 {
                     const py::gil_scoped_release release;
                     status = self.search(s, l, shortlist);
                 }
                 if (status == OsdSearch::Status::kInconsistentSyndrome)
                     throw std::invalid_argument("no error has this syndrome");
                 return shortlist;
             })
        .def("greedy_descent",
             [](OsdSearch& self, const Array<uint8_t>& word) {
                 view(word, self.num_columns(), "word");
                 std::vector<uint8_t> result = to_vector(word);
                 self.greedy_descent(result);
                 return to_array(result);
             })
        .def("score",
             [](const OsdSearch& self, const Array<uint8_t>& word) {
                 return self.score(view(word, self.num_columns(), "word"));
             })
        .def("label", [](const OsdSearch& self, const Array<uint8_t>& word) {
            return self.label(view(word, self.num_columns(), "word"));
        });
}

void bind_free_energy(py::module_& m) {
    py::class_<FreeEnergySettings>(m, "FreeEnergySettings")
        .def(py::init(
                 [](int recombination_passes, int recombination_parents, double margin_gate,
                    double valley_cutoff, double valley_expand_window, double valley_collect_window,
                    int valley_max_expansions, int valley_max_states, double beta, bool valley_min,
                    double lone_class_energy_limit, int valley_max_seeds, bool adaptive_valleys,
                    double adaptive_gap, std::optional<int> recombination_classes) {
                     return FreeEnergySettings{
                         recombination_passes,
                         recombination_parents,
                         recombination_classes.value_or(std::numeric_limits<int>::max()),
                         margin_gate,
                         valley_cutoff,
                         valley_expand_window,
                         valley_collect_window,
                         valley_max_expansions,
                         valley_max_states,
                         beta,
                         valley_min,
                         lone_class_energy_limit,
                         valley_max_seeds,
                         adaptive_valleys,
                         adaptive_gap};
                 }),
             "recombination_passes"_a, "recombination_parents"_a, "margin_gate"_a,
             "valley_cutoff"_a, "valley_expand_window"_a, "valley_collect_window"_a,
             "valley_max_expansions"_a, "valley_max_states"_a, "beta"_a, "valley_min"_a,
             "lone_class_energy_limit"_a, "valley_max_seeds"_a, "adaptive_valleys"_a,
             "adaptive_gap"_a, "recombination_classes"_a);

    py::class_<FreeEnergyReport::ClassEstimate>(m, "ClassEstimate")
        .def_readonly("label", &FreeEnergyReport::ClassEstimate::label)
        .def_property_readonly(
            "best_support",
            [](const FreeEnergyReport::ClassEstimate& self) { return to_array(self.best_support); })
        .def_readonly("seed_energy", &FreeEnergyReport::ClassEstimate::seed_energy)
        .def_readonly("saddle_energy", &FreeEnergyReport::ClassEstimate::saddle_energy)
        .def_readonly("states", &FreeEnergyReport::ClassEstimate::states)
        .def_readonly("visited", &FreeEnergyReport::ClassEstimate::visited)
        .def_readonly("expansions", &FreeEnergyReport::ClassEstimate::expansions)
        .def_readonly("log_z", &FreeEnergyReport::ClassEstimate::log_z)
        .def_readonly("score", &FreeEnergyReport::ClassEstimate::score);

    py::class_<FreeEnergyReport>(m, "FreeEnergyReport")
        .def_readonly("total_expansions", &FreeEnergyReport::total_expansions)
        .def_readonly("deep_search", &FreeEnergyReport::deep_search)
        .def_readonly("candidates", &FreeEnergyReport::candidates)
        .def_readonly("pool_size", &FreeEnergyReport::pool_size)
        .def_readonly("children", &FreeEnergyReport::children)
        .def_readonly("settled_by_gate", &FreeEnergyReport::settled_by_gate)
        .def_readonly("valleys_ran", &FreeEnergyReport::valleys_ran)
        .def_readonly("classes", &FreeEnergyReport::classes);

    py::class_<FreeEnergyEstimator>(m, "FreeEnergyEstimator")
        .def(py::init<const Problem&, const FreeEnergySettings&>(), "problem"_a, "settings"_a)
        .def(
            "estimate_supports",
            [](FreeEnergyEstimator& self, const std::vector<Array<int>>& supports) {
                std::vector<std::vector<int>> words;
                words.reserve(supports.size());
                for (const Array<int>& support : supports) {
                    if (support.ndim() != 1)
                        throw std::invalid_argument("supports must be vectors");
                    words.push_back(to_vector(support));
                }
                FreeEnergyReport report;
                FreeEnergyEstimator::Decision decision;
                {
                    const py::gil_scoped_release release;
                    decision = self.estimate_supports(words, &report);
                }
                return py::make_tuple(to_array(decision.support), decision.score, decision.explored,
                                      std::move(report));
            },
            "supports"_a);
}

void bind_ensemble(py::module_& m) {
    py::class_<EnsembleSettings>(m, "EnsembleSettings")
        .def(py::init([](int max_iterations, int patience, int chains, int search_every,
                         int search_after, int votes, int agree_votes, int lone_votes, double gap,
                         int votes_after_convergence, int idle_runs, int long_patience,
                         double scatter) {
                 return EnsembleSettings{max_iterations,
                                         patience,
                                         chains,
                                         search_every,
                                         search_after,
                                         votes,
                                         agree_votes,
                                         lone_votes,
                                         gap,
                                         votes_after_convergence,
                                         idle_runs,
                                         long_patience,
                                         scatter};
             }),
             "max_iterations"_a, "patience"_a, "chains"_a, "search_every"_a, "search_after"_a,
             "votes"_a, "agree_votes"_a, "lone_votes"_a, "gap"_a, "votes_after_convergence"_a,
             "idle_runs"_a, "long_patience"_a, "scatter"_a);
    py::class_<EnsembleResult>(m, "EnsembleResult")
        .def_property_readonly("support",
                               [](const EnsembleResult& self) { return to_array(self.support); })
        .def_readonly("runs_used", &EnsembleResult::runs_used)
        .def_readonly("converged_runs", &EnsembleResult::converged_runs)
        .def_readonly("searches", &EnsembleResult::searches)
        .def_readonly("bp_iterations", &EnsembleResult::bp_iterations);
    py::class_<Ensemble>(m, "Ensemble")
        .def(py::init([](const Problem& problem, const SearchSettings& search,
                         const FreeEnergySettings& estimator, const EnsembleSettings& settings,
                         const Array<float>& weights, const std::optional<Array<float>>& gammas,
                         const Array<float>& scalings, int threads) {
                 const auto all = [](const Array<float>& a) {
                     return std::span<const float>(a.data(), static_cast<size_t>(a.size()));
                 };
                 return std::make_unique<Ensemble>(problem, search, estimator, settings,
                                                   static_cast<int>(scalings.size()), all(weights),
                                                   gammas ? all(*gammas) : std::span<const float>(),
                                                   all(scalings), threads);
             }),
             "problem"_a, "search"_a, "estimator"_a, "settings"_a, "weights"_a,
             "gammas"_a = py::none(), "scalings"_a, "threads"_a = 1)
        .def("decode",
             [](Ensemble& self, const Array<uint8_t>& syndrome) {
                 const auto s = view(syndrome, self.num_rows(), "syndrome");
                 const py::gil_scoped_release release;
                 return self.decode(s);
             })
        .def("words", &Ensemble::words)
        .def("decode_batch", &decode_batch, "syndromes"_a, "observables"_a = false);
}

}  // namespace
}  // namespace feed

PYBIND11_MODULE(_core, m) {
    m.doc() = "Native kernels of feed. Use the classes of the Python package instead.";
    feed::bind_problem(m);
    feed::bind_search(m);
    feed::bind_free_energy(m);
    feed::bind_ensemble(m);
}
