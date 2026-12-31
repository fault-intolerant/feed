"""The decoder as a post-processor: the classes of given candidates."""

from dataclasses import replace

import numpy as np
import pytest
from loss_exact import ExactCircuit, ExactFilter, refreshed_surface3
from scipy.sparse import block_diag

from feed import EnsembleConfig, FEEDDecoder
from feed.atom_loss import AtomLossFEED, CSSLossSimulator, SearchConfig
from feed.atom_loss.codes import color_code, rotated_surface
from feed.atom_loss.memory import UniformNoise, build_refreshed_memory
from feed.codes import gf2


def shots(circuit, count, seed):
    """The syndromes of both sectors side by side, the loss flags, and the arguments of
    decode_batch."""
    s = CSSLossSimulator(circuit).sample(count, seed)
    batch = s.detectors, s.loss_flags, s.aux_detectors
    parts = [x for x in (s.detectors, s.aux_detectors) if x is not None]
    return np.hstack(parts), s.loss_flags, batch


def from_feed(decoder, syndrome, flags):
    """What FEED finds in each sector alone with the averaged priors, in all pairs."""
    first, errors = decoder.problems[0], []
    priors = np.split(decoder.averaged_priors(flags), [first.num_mechanisms])
    parts = np.split(syndrome, [first.num_checks])
    for problem, p, s in zip(decoder.problems, priors, parts, strict=False):
        runs = EnsembleConfig(max_runs=8, votes=8, agree_votes=8, lone_votes=8)
        found = FEEDDecoder(problem.with_priors(p), ensemble=runs).decode_detailed(s)
        errors.append([*found.candidates.dense(problem.num_mechanisms), found.correction])
    if len(errors) == 1:
        return errors[0]
    return [np.concatenate((e, f)) for e in errors[0] for f in errors[1]]


def any_errors(decoder, syndrome, rng, count):
    """Random configurations with this syndrome, of any class and with many faults."""
    words = []
    parts = np.split(syndrome, [decoder.problems[0].num_checks])
    for problem, s in zip(decoder.problems, parts, strict=False):
        kernel = gf2.nullspace(problem.checks.toarray())
        chosen = rng.integers(2, size=(count, len(kernel)))
        words.append(FEEDDecoder(problem).decode(s) ^ gf2.multiply(chosen, kernel))
    return np.hstack(words)


def one_or_two_sectors(circuit, sectors):
    return circuit if sectors == 2 else replace(circuit, aux_detectors=[])


@pytest.mark.parametrize("basis", ["Z", "X"])
def test_averaged_priors_against_all_loss_times(basis):
    """For every single lost atom, the exact reference says what is random at each loss time. The
    lost results are random here: a detector of lost results alone is always 0 otherwise, and the
    decoder counts it as random, see Coins.certain in test_template."""
    circuit = replace(refreshed_surface3(0.02, basis=basis, period=2), lost_results="random")
    decoder, exact = AtomLossFEED.from_circuit(circuit), ExactCircuit(circuit)
    first, second = decoder.problems
    p = np.concatenate((first.priors, second.priors))
    observable = np.pad(first.observables.toarray(), ((0, 0), (0, second.num_mechanisms)))
    outputs = np.vstack((block_diag((first.checks, second.checks)).toarray(), observable))
    masks = [sum(1 << int(i) for i in np.flatnonzero(column)) for column in outputs.T]
    none = np.zeros(decoder.graph.num_loss_flags, np.uint8)
    np.testing.assert_allclose(decoder.averaged_priors(none), p, rtol=1e-9)
    for atom, sites in enumerate(exact.sites):
        weights = np.exp([exact.log_prior({atom: site}) for site in sites])
        coins = [set(exact.columns({atom: site})[0]) for site in sites]
        q = weights @ [[mask not in c for mask in masks] for c in coins] / weights.sum()
        flags = none.copy()
        flags[atom] = 1
        found = decoder.averaged_priors(flags)
        assert found.max() > 0.1
        np.testing.assert_allclose(found, (1 - q) / 2 + q * p, rtol=1e-9)


@pytest.mark.parametrize("sectors, count", [(1, 100), (2, 30)])
def test_many_candidates_of_every_class_against_the_exact_weights(sectors, count):
    circuit = one_or_two_sectors(
        build_refreshed_memory(rotated_surface(3), 3, UniformNoise(0.02), basis="Z", period=2),
        sectors,
    )
    decoder = AtomLossFEED.from_circuit(circuit)
    syndromes, flags, (detectors, _, aux) = shots(circuit, count, 2)
    if aux is None:
        aux = np.zeros((len(flags), 0), np.uint8)
    p = ExactFilter(circuit, known_state=False).probabilities(detectors, aux, flags, 2)
    p /= p.sum(axis=1, keepdims=True)
    rng, errors, excess = np.random.default_rng(1), [], 0.0
    for s, f, exact in zip(syndromes, flags, p, strict=True):
        found = decoder.decode_candidates(f, any_errors(decoder, s, rng, 20), syndrome=s)
        assert sorted(found.labels[0, :2]) == [0, 1] and (found.scores[0, 2:] == -np.inf).all()
        first, second = exact[found.labels[0, :2].astype(int)]
        if min(first, second) > 0:
            errors.append(-found.scores[0, 1] - np.log(first / second))
        excess += exact.max() - first
    assert len(errors) > 0.9 * count
    assert np.sqrt(np.mean(np.square(errors))) < 0.35
    assert np.median(np.abs(errors)) < 0.15
    assert excess < 0.02 * (1 - p.max(axis=1)).sum()


@pytest.mark.parametrize("sectors", [1, 2])
def test_candidates_of_feed_give_the_class_of_decode_batch(sectors):
    circuit = one_or_two_sectors(
        build_refreshed_memory(color_code(3), 3, UniformNoise(0.02), basis="X", period=2), sectors
    )
    decoder = AtomLossFEED.from_circuit(circuit)
    assert len(decoder.problems) == sectors
    syndromes, flags, batch = shots(circuit, 120, 3)
    own = decoder.decode_batch(*batch)
    assert np.count_nonzero(own.checks) > 40
    same = 0
    for s, f, observables in zip(syndromes, flags, own.observables, strict=True):
        found = decoder.decode_candidates(f, from_feed(decoder, s, f), syndrome=s)
        assert found.observables.shape == (1, 1) and found.checks == 1 and found.scores[0, 0] == 0
        same += (found.observables[0] == observables).all()
    assert same > 0.95 * len(flags)


def test_the_result_depends_only_on_the_set_of_candidates():
    """Neither on their order, nor on repeated ones, the threads or the shots before. And
    decode_batch does not depend on the candidates before."""
    circuit = refreshed_surface3(0.02, period=2)
    decoder, more = (AtomLossFEED.from_circuit(circuit, threads=n) for n in (1, 3))
    syndromes, flags, batch = shots(circuit, 25, 5)
    before = decoder.decode_batch(*batch)
    rng = np.random.default_rng(1)
    for i in range(len(flags)):
        words = any_errors(decoder, syndromes[i], rng, 20)
        expected = AtomLossFEED.from_circuit(circuit).decode_candidates(flags[i], words)
        mixed = np.concatenate((words, words[:5]))[rng.permutation(25)]
        for d, w in (decoder, words), (decoder, mixed), (more, words), (more, mixed):
            for key, value in vars(d.decode_candidates(flags[i], w)).items():
                np.testing.assert_array_equal(getattr(expected, key), value)
        # A single shot is decoded by the same threads as the candidates.
        for key, value in vars(more.decode_batch(*(x[i : i + 1] for x in batch))).items():
            np.testing.assert_array_equal(getattr(before, key)[i : i + 1], value)
    for d in decoder, more:
        for key, value in vars(d.decode_batch(*batch)).items():
            np.testing.assert_array_equal(getattr(before, key), value)


def test_classes_come_only_from_the_candidates():
    """A class without a candidate is missing. One far above the best is not, whatever the window
    of the search is."""
    circuit = refreshed_surface3(0.02, period=2)
    for settings in SearchConfig(), SearchConfig(window=1e-3):
        decoder = AtomLossFEED.from_circuit(circuit, settings)
        flags = np.zeros(decoder.graph.num_loss_flags, np.uint8)
        none = np.zeros(decoder.graph.n_cols, np.uint8)
        found = decoder.decode_candidates(flags, none)  # a vector is one candidate
        assert found.labels[0, 0] == 0 and found.scores[0, 0] == 0
        assert (found.scores[0, 1:] == -np.inf).all()
        logical = none.copy()
        first = decoder.problems[0]
        kernel = gf2.nullspace(first.checks.toarray())
        logical[: decoder.graph.n_primary] = next(e for e in kernel if first.observables_of(e)[0])
        found = decoder.decode_candidates(flags, [none, logical])
        assert found.labels[0, :2].tolist() == [0, 1]
        assert -30 < found.scores[0, 1] < -1


def test_inputs_are_checked():
    circuit = refreshed_surface3(0.02, period=2)
    decoder = AtomLossFEED.from_circuit(circuit)
    decode, n = decoder.decode_candidates, decoder.graph.n_cols
    syndromes, flags, _ = shots(circuit, 1, 1)
    s, f = syndromes[0], flags[0]
    good = any_errors(decoder, s, np.random.default_rng(1), 4)
    decode(f, good, syndrome=s)
    for none in [], np.zeros((0, n), np.uint8):
        with pytest.raises(ValueError, match="at least one candidate"):
            decode(f, none)
    for bad in good[:, 1:], good[0, 1:], good[None], np.uint8(1):
        with pytest.raises(ValueError, match=f"shape \\(candidates, {n}\\)"):
            decode(f, bad)
    for bad in good + 1, good + 0.5, good.astype(np.int8) - 1:
        with pytest.raises(ValueError, match="only bits"):
            decode(f, bad)
    other = good.copy()
    other[1, 0] ^= 1
    with pytest.raises(ValueError, match="the same syndrome"):
        decode(f, other)
    with pytest.raises(ValueError, match="not have the given syndrome"):
        decode(f, good, syndrome=1 - s)
    with pytest.raises(ValueError, match="syndrome must be a binary vector"):
        decode(f, good, syndrome=s[1:])
    with pytest.raises(ValueError, match="loss_flags"):
        decode(f[1:], good)
    # Without loss no flag is possible.
    quiet = AtomLossFEED.from_circuit(
        build_refreshed_memory(rotated_surface(3), 2, UniformNoise(0.01, 0), basis="Z", period=2)
    )
    flags = np.ones(quiet.graph.num_loss_flags, np.uint8)
    with pytest.raises(ValueError, match="an atom that cannot be lost"):
        quiet.decode_candidates(flags, np.zeros(quiet.graph.n_cols, np.uint8))
