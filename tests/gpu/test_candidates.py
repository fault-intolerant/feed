"""Words for shots with weights of their own on the GPU against feed._core.Ensemble.candidates."""

from dataclasses import replace

import numpy as np
import pytest

from feed import DecodingProblem, EnsembleConfig
from feed.candidate_generators.ensemble import EnsembleGenerator

from . import needs_gpu
from .cases import Case, sample_block

ALL_RUNS = EnsembleConfig(max_runs=8, votes=8, agree_votes=8, lone_votes=8, votes_after_convergence=8)
CASES = {"bb72": (Case("bb72", 0.006), 60), "surface5": (Case("surface5", 0.012), 60),
         "color7": (Case("color7", 0.006), 40), "hgp": (Case("hgp", 0.02), 40), "bb144": (Case("bb144", 0.006), 30)}
SETTINGS = {"all": ALL_RUNS, "stops": EnsembleConfig(max_runs=40), "rare": EnsembleConfig(max_runs=24, search_every=3)}
TABLE = 64
EXACT = {"halves": False, "posterior": np.float32, "compact": False}  # as on the CPU


def samples(name, seed=3):
    """The problem, and syndromes, weights and first runs of shots."""
    case, shots = CASES[name]
    problem, rng = case.problem(), np.random.default_rng(seed)
    syndromes = sample_block(case, 60_000, shots)[0]
    syndromes[::9] = 0
    weights = problem.weights * rng.choice([0.05, 0.4, 1, 1, 1, 1.7], (shots, problem.num_mechanisms))
    weights *= rng.uniform(0.8, 1.2, weights.shape)
    return problem, syndromes, weights.astype(np.float32), rng.integers(0, TABLE - 40, shots)


def with_unit_weights(problem, checks=None):
    checks = problem.checks if checks is None else checks
    return DecodingProblem.from_matrices(checks, problem.observables, 1 / (1 + np.e), problem.dem_stabilizers)


def both(name, config, **options):
    """What the CPU and the GPU find, as (words, classes with votes) of every shot."""
    from feed.gpu.candidates import GpuCandidates

    problem, syndromes, weights, first = samples(name)
    unit, table = with_unit_weights(problem), replace(config, max_runs=TABLE)
    gpu = GpuCandidates(unit, config, table.tables(unit)[0], **options)
    order = gpu.plan.unit_rows.rows[gpu._bp.order]  # the checks as BP on the GPU visits them, then those it does not see
    order = np.concatenate([order, np.setdiff1d(np.arange(problem.num_checks), order)])
    cpu = EnsembleGenerator(with_unit_weights(problem, problem.checks.tocsr()[order]), table)._native
    expected = [cpu.candidates(syndromes[i : i + 1][:, order], weights[i : i + 1], int(first[i]),
                               max_runs=config.max_runs)[0] for i in range(len(first))]
    x = gpu.run(syndromes, weights, first)
    found = [([x.columns[x.offset[w] : x.offset[w] + x.length[w]].tolist() for w in range(*x.start[i : i + 2])],
              [(int(x.label[c]), int(x.votes[c])) for c in range(*x.class_start[i : i + 2])]) for i in range(len(first))]
    return [([list(w.support) for w in one.words], [tuple(c) for c in one.classes]) for one in expected], found


@pytest.mark.parametrize("settings", SETTINGS)
@pytest.mark.parametrize("name", CASES)
def test_same_words_as_the_cpu(name, settings):
    needs_gpu()
    expected, found = both(name, SETTINGS[settings], bp=EXACT)
    assert found == expected


@pytest.mark.parametrize("roomy", [True, False])
def test_a_second_attempt_changes_nothing(roomy, monkeypatch):
    """Lanes for which an array is too small are searched again by a kernel with more room, or on the CPU."""
    needs_gpu()
    from feed.gpu import candidates
    from feed.gpu.osd import GpuOSD

    stages = []

    def small(*args, **options):
        stages.append(GpuOSD(*args, **options, limits={"LOG": 200, "PMAX": 2}))
        if roomy:
            stages[-1]._second = GpuOSD(*args, **options, roomy=True)
        return stages[-1]

    monkeypatch.setattr(candidates, "GpuOSD", small)
    expected, found = both("bb72", ALL_RUNS, bp=EXACT)
    assert found == expected
    assert set(stages[0].fallback_causes) & {"log", "moves"} and (stages[0].fallbacks == 0) == roomy
