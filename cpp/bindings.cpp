#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <stdexcept>
#include <string>

#include "free_energy.hpp"
#include "osd_search.hpp"
#include "perturbed_bp.hpp"
#include "relay_bp.hpp"
#include "serial_min_sum.hpp"

namespace py = pybind11;
using namespace pybind11::literals;

namespace feed {
namespace {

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
        .def(py::init([](int pair_columns, int shortlist, bool degeneracy_score,
                         bool two_step_moves, bool keep_raw_supports) {
                 SearchSettings settings{pair_columns, shortlist, degeneracy_score, two_step_moves};
                 settings.keep_raw_supports = keep_raw_supports;
                 return settings;
             }),
             "pair_columns"_a, "shortlist"_a, "degeneracy_score"_a, "two_step_moves"_a,
             "keep_raw_supports"_a = false);
}

void bind_min_sum(py::module_& m) {
    py::class_<SerialMinSum>(m, "SerialMinSum")
        .def(py::init([](const Array<int>& row_offsets, const Array<int>& row_columns,
                         const Array<double>& priors, double scaling, int max_iterations,
                         const Array<int>& schedule) {
                 return std::make_unique<SerialMinSum>(
                     to_lines(row_offsets, row_columns),
                     view(priors, static_cast<int>(priors.size()), "priors"), scaling,
                     max_iterations, to_vector(schedule));
             }),
             "row_offsets"_a, "row_columns"_a, "priors"_a, "scaling"_a, "max_iterations"_a,
             "schedule"_a)
        .def("decode",
             [](SerialMinSum& self, const Array<uint8_t>& syndrome) {
                 const auto s = view(syndrome, self.num_rows(), "syndrome");
                 const py::gil_scoped_release release;
                 return self.decode(s);
             })
        .def("set_llr_decay", &SerialMinSum::set_llr_decay, "decay"_a)
        .def_property_readonly(
            "osd_reliability",
            [](const SerialMinSum& self) { return to_array(self.osd_reliability()); })
        .def_property_readonly(
            "hard_decision",
            [](const SerialMinSum& self) { return to_array(self.hard_decision()); })
        .def_property_readonly(
            "posterior_llrs",
            [](const SerialMinSum& self) { return to_array(self.posterior_llrs()); })
        .def_property_readonly("iterations", &SerialMinSum::iterations)
        .def_property_readonly("num_unsatisfied", &SerialMinSum::num_unsatisfied);
}

void bind_relay(py::module_& m) {
    py::class_<RelayCandidates>(m, "RelayCandidates")
        .def_readonly("extended", &RelayCandidates::extended)
        .def_readonly("residuals", &RelayCandidates::residuals)
        .def_property_readonly("posteriors",
                               [](const RelayCandidates& r) {
                                   py::list items;
                                   for (const auto& v : r.posteriors) items.append(to_array(v));
                                   return items;
                               })
        .def_readonly("legs", &RelayCandidates::legs)
        .def_readonly("iterations", &RelayCandidates::iterations)
        .def_readonly("converged_legs", &RelayCandidates::converged_legs)
        .def_property_readonly("supports", [](const RelayCandidates& r) {
            py::list items;
            for (const auto& s : r.supports) items.append(to_array(s));
            return items;
        });
    py::class_<RelayBP>(m, "RelayBP")
        .def(py::init<const Problem&>())
        .def(
            "generate",
            [](RelayBP& self, const Array<uint8_t>& syndrome, uint64_t seed, double gamma0,
               double low, double high, double alpha, int pre_iter, int set_max_iter, int num_sets,
               int stop_nconv, const std::optional<Array<double>>& schedule, int competitive_nconv,
               int posterior_osd, int ordering, bool carry_posterior) {
                auto s = view(syndrome, self.num_rows(), "syndrome");
                std::span<const double> gammas;
                if (schedule) {
                    if (schedule->ndim() != 2 || schedule->shape(0) != num_sets ||
                        schedule->shape(1) != self.num_columns())
                        throw std::invalid_argument(
                            "gamma schedule must have shape (num_sets, num_mechanisms)");
                    gammas = {schedule->data(), static_cast<size_t>(schedule->size())};
                }
                py::gil_scoped_release release;
                return self.generate(s, seed, gamma0, low, high, alpha, pre_iter, set_max_iter,
                                     num_sets, stop_nconv, gammas, competitive_nconv, posterior_osd,
                                     ordering, carry_posterior);
            },
            "syndrome"_a, "seed"_a, "gamma0"_a, "low"_a, "high"_a, "alpha"_a, "pre_iter"_a,
            "set_max_iter"_a, "num_sets"_a, "stop_nconv"_a, "schedule"_a = py::none(),
            "competitive_nconv"_a = 0, "posterior_osd"_a = 0, "ordering"_a = 0,
            "carry_posterior"_a = true);
}

void bind_search(py::module_& m) {
    py::class_<Candidate>(m, "Candidate")
        .def_property_readonly("word", [](const Candidate& self) { return to_array(self.word); })
        .def_readonly("score", &Candidate::score)
        .def_readonly("label", &Candidate::label);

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
        .def("search",
             [](OsdSearch& self, const Array<uint8_t>& syndrome, const Array<double>& llrs) {
                 const auto s = view(syndrome, self.num_rows(), "syndrome");
                 const auto l = view(llrs, self.num_columns(), "llrs");
                 Candidate best;
                 OsdSearch::Status status;
                 {
                     const py::gil_scoped_release release;
                     status = self.search(s, l, best);
                 }
                 if (status == OsdSearch::Status::kInconsistentSyndrome)
                     throw std::invalid_argument("no error has this syndrome");
                 return best;
             })
        .def("search_shortlist",
             [](OsdSearch& self, const Array<uint8_t>& syndrome, const Array<double>& llrs) {
                 const auto s = view(syndrome, self.num_rows(), "syndrome");
                 const auto l = view(llrs, self.num_columns(), "llrs");
                 Candidate best;
                 std::vector<DescendedCandidate> shortlist;
                 OsdSearch::Status status;
                 {
                     const py::gil_scoped_release release;
                     status = self.search(s, l, best, nullptr, &shortlist);
                 }
                 if (status == OsdSearch::Status::kInconsistentSyndrome)
                     throw std::invalid_argument("no error has this syndrome");
                 return shortlist;
             })
        .def("save_information_set", &OsdSearch::save_information_set)
        .def("search_triples", &OsdSearch::search_triples, "anchor"_a, "max_columns"_a,
             "max_tested"_a, py::call_guard<py::gil_scoped_release>())
        .def("greedy_descent",
             [](OsdSearch& self, const Array<uint8_t>& word) {
                 view(word, self.num_columns(), "word");
                 std::vector<uint8_t> result = to_vector(word);
                 self.greedy_descent(result);
                 return to_array(result);
             })
        .def("score",
             [](OsdSearch& self, const Array<uint8_t>& word) {
                 return self.score(view(word, self.num_columns(), "word"));
             })
        .def("label", [](const OsdSearch& self, const Array<uint8_t>& word) {
            return self.label(view(word, self.num_columns(), "word"));
        });
}

void bind_perturbed_bp(py::module_& m) {
    py::class_<BpRun>(m, "BpRun")
        .def(py::init([](double scaling, int max_iterations, const Array<int>& schedule,
                         const Array<double>& priors, double llr_decay) {
                 BpRun run{scaling, max_iterations, to_vector(schedule), to_vector(priors)};
                 run.llr_decay = llr_decay;
                 return run;
             }),
             "scaling"_a, "max_iterations"_a, "schedule"_a, "priors"_a, "llr_decay"_a = 0.0);

    py::class_<DecodeResult>(m, "DecodeResult")
        .def_property_readonly("correction",
                               [](const DecodeResult& self) { return to_array(self.correction); })
        .def_readonly("runs_used", &DecodeResult::runs_used)
        .def_readonly("bp_iterations", &DecodeResult::bp_iterations)
        .def_readonly("bp_converged", &DecodeResult::bp_converged)
        .def_readonly("score", &DecodeResult::score)
        .def_readonly("explored", &DecodeResult::explored)
        .def_readonly("from_estimator", &DecodeResult::from_estimator)
        .def_readonly("converged_runs", &DecodeResult::converged_runs)
        .def_readonly("shortlists", &DecodeResult::shortlists)
        .def_property_readonly("shortlist_runs", [](const DecodeResult& self) {
            return to_array(self.shortlist_runs);
        });

    py::class_<FreeEnergySettings>(m, "FreeEnergySettings")
        .def(py::init([](int recombination_passes, bool recombination_within_class,
                         int recombination_parents, double margin_gate, double valley_cutoff,
                         double valley_expand_window, double valley_collect_window,
                         int valley_max_expansions, int valley_max_states, double beta,
                         bool valley_min, double lone_class_energy_limit, int valley_max_seeds,
                         bool adaptive_valleys, double adaptive_gap) {
                 return FreeEnergySettings{recombination_passes,
                                           recombination_within_class,
                                           recombination_parents,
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
             "recombination_passes"_a, "recombination_within_class"_a, "recombination_parents"_a,
             "margin_gate"_a, "valley_cutoff"_a, "valley_expand_window"_a,
             "valley_collect_window"_a, "valley_max_expansions"_a, "valley_max_states"_a, "beta"_a,
             "valley_min"_a, "lone_class_energy_limit"_a = 36.0, "valley_max_seeds"_a = 16,
             // native defaults; feed.FreeEnergyConfig always passes its own (true, 5.3)
             "adaptive_valleys"_a = false, "adaptive_gap"_a = 2.0)
        .def_readonly("adaptive_gap", &FreeEnergySettings::adaptive_gap)
        .def_readonly("adaptive_valleys", &FreeEnergySettings::adaptive_valleys)
        .def_readonly("recombination_passes", &FreeEnergySettings::recombination_passes)
        .def_readonly("recombination_within_class", &FreeEnergySettings::recombination_within_class)
        .def_readonly("recombination_parents", &FreeEnergySettings::recombination_parents)
        .def_readonly("margin_gate", &FreeEnergySettings::margin_gate)
        .def_readonly("valley_cutoff", &FreeEnergySettings::valley_cutoff)
        .def_readonly("valley_expand_window", &FreeEnergySettings::valley_expand_window)
        .def_readonly("valley_collect_window", &FreeEnergySettings::valley_collect_window)
        .def_readonly("valley_max_expansions", &FreeEnergySettings::valley_max_expansions)
        .def_readonly("valley_max_states", &FreeEnergySettings::valley_max_states)
        .def_readonly("beta", &FreeEnergySettings::beta)
        .def_readonly("valley_min", &FreeEnergySettings::valley_min)
        .def_readonly("lone_class_energy_limit", &FreeEnergySettings::lone_class_energy_limit)
        .def_readonly("valley_max_seeds", &FreeEnergySettings::valley_max_seeds);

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
        .def_readonly("score", &FreeEnergyReport::ClassEstimate::score)
        .def_readonly("earliest_slot", &FreeEnergyReport::ClassEstimate::earliest_slot);

    py::class_<FreeEnergyReport>(m, "FreeEnergyReport")
        .def_readonly("total_expansions", &FreeEnergyReport::total_expansions)
        .def_readonly("deep_search", &FreeEnergyReport::deep_search)
        .def_readonly("candidates", &FreeEnergyReport::candidates)
        .def_readonly("pool_size", &FreeEnergyReport::pool_size)
        .def_readonly("children", &FreeEnergyReport::children)
        .def_readonly("settled_by_gate", &FreeEnergyReport::settled_by_gate)
        .def_readonly("recombination_ran", &FreeEnergyReport::recombination_ran)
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

    py::class_<PerturbedBP>(m, "PerturbedBP")
        .def(py::init<const Problem&, const SearchSettings&, std::vector<BpRun>, int, int,
                      const std::optional<FreeEnergySettings>&, bool, bool, int, int, bool>(),
             "problem"_a, "settings"_a, "runs"_a, "votes"_a, "workers"_a,
             "estimator"_a = py::none(), "degeneracy_in_support_order"_a = false,
             "search_after_convergence"_a = false, "votes_after_convergence"_a = 0,
             "unanimous_stop"_a = 0, "unanimous_require_repeat"_a = false)
        .def(
            "decode",
            [](PerturbedBP& self, const Array<uint8_t>& syndrome, bool keep_shortlists,
               bool estimate) {
                const auto s = view(syndrome, self.num_rows(), "syndrome");
                const py::gil_scoped_release release;
                return self.decode(s, keep_shortlists, estimate);
            },
            "syndrome"_a, "keep_shortlists"_a = false, "estimate"_a = true);
}

}  // namespace
}  // namespace feed

PYBIND11_MODULE(_core, m) {
    m.doc() = "Native kernels of feed. Use the classes of the Python package instead.";
    feed::bind_problem(m);
    feed::bind_min_sum(m);
    feed::bind_search(m);
    feed::bind_relay(m);
    feed::bind_perturbed_bp(m);
}
