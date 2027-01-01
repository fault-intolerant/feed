"""SearchConfig.repeats: several searches of a shot, each with other runs."""

from dataclasses import replace

import numpy as np
import pytest

from feed.atom_loss import AtomLossFEED, CSSLossSimulator, SearchConfig
from feed.atom_loss import decoder as module
from feed.atom_loss.codes import rotated_surface
from feed.atom_loss.memory import ScheduledCode, UniformNoise, build_refreshed_memory
from feed.codes import BIVARIATE_BICYCLE_CODES

# So little effort that a search often misses the best class
RUNS = replace(module.CANDIDATES, max_runs=2, votes=2, agree_votes=2, lone_votes=2)
WEAK = SearchConfig(candidates=RUNS, sweeps=1, beam=1, free_words=0)


@pytest.fixture(scope="module")
def shots():
    code = ScheduledCode.from_bb(BIVARIATE_BICYCLE_CODES["[[72,12,6]]"])
    circuit = build_refreshed_memory(code, 4, UniformNoise(0.01), basis="Z", period=2)
    s = CSSLossSimulator(circuit).sample(150, 11)
    return circuit, (s.detectors, s.loss_flags, s.aux_detectors)


def decode(shots, settings):
    circuit, data = shots
    return AtomLossFEED.from_circuit(circuit, settings, threads=2).decode_batch(*data)


def classes(result, shot):
    found = np.isfinite(result.scores[shot])
    return dict(
        zip(result.labels[shot][found].tolist(), result.scores[shot][found].tolist(), strict=True)
    )


def test_a_clear_shot_is_searched_once(shots):
    once, more = decode(shots, WEAK), decode(shots, replace(WEAK, repeats=3))
    clear = once.checks == 0
    assert 20 < np.count_nonzero(clear) < 130
    for field, value in vars(once).items():
        np.testing.assert_array_equal(getattr(more, field)[clear], value[clear])
    assert (more.checks[~clear] >= once.checks[~clear] + 2).all()
    assert (more.sums >= once.sums).all()
    assert (more.scores[:, 0] == 0).all()


def test_a_class_keeps_its_largest_weight(shots, monkeypatch):
    """Three searches together against each of them alone. A decoder whose table has as many runs as
    that of a repeat makes the search of repeat r if its seed is r. Alone only relative weights are
    known. So the best class of all has a lead over the best one of every search, and none over that
    of the search that found it."""
    together = decode(shots, replace(WEAK, repeats=3))
    alone = [decode(shots, WEAK)]
    monkeypatch.setattr(module, "TABLE", module.REPEAT_TABLE)
    for r in 1, 2:
        alone.append(decode(shots, replace(WEAK, candidates=replace(RUNS, seed=r))))
    hard = np.flatnonzero(np.all([x.checks > 0 for x in alone], axis=0))
    np.testing.assert_array_equal(together.checks[hard], sum(x.checks for x in alone)[hard])
    np.testing.assert_array_equal(
        together.sums[hard], np.max([x.sums for x in alone], axis=0)[hard]
    )
    behind = []
    for shot in hard:
        found, parts = classes(together, shot), [classes(x, shot) for x in alone]
        if len(found) == module.MAX_CLASSES:
            continue  # some are left out
        assert found.keys() == set().union(*parts)
        lead = [max(x - found[label] for label, x in part.items()) for part in parts]
        assert min(lead) == pytest.approx(0, abs=1e-9)
        for label, x in found.items():
            most = max(p[label] - d for p, d in zip(parts, lead, strict=True) if label in p)
            assert x == pytest.approx(most, abs=1e-9)
        behind.append(max(lead))
    assert len(behind) > 20
    assert np.count_nonzero(np.array(behind) > 0.1) > 5


def test_a_repeat_has_other_runs(shots):
    """The factors of a search are not those of another one."""
    problem = AtomLossFEED.from_circuit(shots[0]).problems[0]
    rows = module._factors(problem, module.CANDIDATES, 4)
    assert len(rows) == module.TABLE + 3 * module.REPEAT_TABLE
    np.testing.assert_array_equal(
        rows[: module.TABLE], module._factors(problem, module.CANDIDATES, 1)
    )
    perturbed = rows[(rows != 1).any(axis=1)]
    assert len(perturbed) >= len(rows) - 4
    assert len(np.unique(perturbed, axis=0)) == len(perturbed)
    # The largest seed has a next one too.
    last = replace(module.CANDIDATES, seed=2**31 - 1)
    after = module._factors(problem, last, 2)[module.TABLE :]
    np.testing.assert_array_equal(after, rows[: module.REPEAT_TABLE])


def test_repeats_do_not_depend_on_the_threads(shots):
    circuit, data = shots
    settings = replace(WEAK, repeats=3)
    expected = decode(shots, settings)
    decoder = AtomLossFEED.from_circuit(circuit, settings, threads=3)
    single = np.flatnonzero(expected.checks)[0]
    for part in slice(None), slice(single, single + 1), slice(100, 105):
        found = decoder.decode_batch(*(x[part] for x in data))
        for field, value in vars(found).items():
            np.testing.assert_array_equal(getattr(expected, field)[part], value)


def test_repeats_with_one_sector():
    """Without detectors of the second sector, each search is only the first searches."""
    circuit = build_refreshed_memory(rotated_surface(3), 3, UniformNoise(0.02), period=2)
    circuit = replace(circuit, aux_detectors=[])
    s = CSSLossSimulator(circuit).sample(300, 3)
    once, more = (
        AtomLossFEED.from_circuit(circuit, SearchConfig(repeats=n)).decode_batch(
            s.detectors, s.loss_flags
        )
        for n in (1, 3)
    )
    assert (once.checks > 0).sum() > 30
    np.testing.assert_array_equal(more.checks, 3 * once.checks)
