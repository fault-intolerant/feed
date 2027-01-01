"""AtomLossFEED: class probabilities from the words of both CSS sectors together."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .. import _core
from .._typing import BitArray, FloatArray, IntArray
from ..candidate_generators import EnsembleConfig
from ..energy import binary_vector
from ..problem import DecodingProblem
from .circuit import LossCircuit
from .loss_graph import LossGraph
from .second_sector import second_sector_labels
from .template import TemplateDEM

Device = Literal["cpu", "gpu"]
MAX_LABEL_BITS = 32
MAX_CLASSES = 64  # returned for each shot
TABLE = 256  # different BP runs of the first search of a shot
REPEAT_TABLE = 32  # and of each repeat, or more if a search has more than 8
# All 8 runs for every search, also if some converge before
CANDIDATES = EnsembleConfig(
    max_runs=8, votes=8, agree_votes=8, lone_votes=8, votes_after_convergence=8
)


@dataclass(frozen=True)
class DecodeResult:
    """The decisions for some shots, and the classes behind them.

    A class is the set of all configurations of faults that flip the same observables.

    observables: one row for each shot, the observables that the best class flips. Row i of `labels`
    has the classes of shot i that were found, best first. Bit k of a label is observable k. A score
    is ln P relative to the best class, or -inf where no other class was found. This does not mean
    that the others are impossible: also a shot with a single class can be wrong.

    checks: how often the classes were compared by their effective energies, 0 for an easy shot,
    which was clear after the first searches. Such a shot has at most two classes, and their scores
    compare the lowest configurations in the averaged DEM. With repeats, all searches count.

    sums: for how many connected changes the entropy looked for larger ones that contain them. At
    the limit of 500 some can be missing, and the weights of the classes can be too low. With
    repeats, this is the largest number of one search.
    """

    observables: BitArray
    labels: NDArray[np.uint32]
    scores: FloatArray
    checks: IntArray
    sums: IntArray


@dataclass(frozen=True)
class SearchConfig:
    """Effort of the search over both sectors.

    A word is a configuration of faults. The first sector is the one with the observables. The
    averaged DEM has one probability for every fault, averaged over the loss times by belief
    propagation (BP) with the syndrome and the loss flags.

    Candidates: the BP runs with OSD of one search, see EnsembleConfig. Every run gives words and
    votes for a class.

    First searches: up to `first_searches` times, `iterations` iterations of the BP for the averaged
    DEM and the runs for the first sector, with nothing known about the second one. If the search
    ends here, the shot is clear.

    Other shots get up to `sweeps` sweeps over both sectors. A sweep holds the `beam` best new words
    of the first sector fixed, and searches the second sector with the averaged DEM that each word
    implies. Then the other way round. The first sweep also holds up to `free_words` words of the
    second sector, of other classes, from a search with nothing known. New words of the first sector
    are also paired with the best word of the second one. Every pair of words is compared by its
    energy, which sums over the loss times and includes the faults that hit both sectors, and
    descends to a local minimum of it. Every sweep ends with searches of both sectors near the
    lowest minima of `beam` classes, once for every minimum, where a column costs what its flip
    alone changes the energy, and with a recombination of these minima with all others.

    Sum: the weight of a class of the first sector is the sum over the words around its minima. Such
    a word is the lowest one with a set of connected changes that are not linked by a check or by a
    Pauli error that hits both sectors.

    Window: words and classes that are more than `window` above the best one in ln P are dropped.
    After every step the search ends if the best class leads the next one by at least
    `lead` * (1 - ln v) / k. Here v is the share of the votes for the best class, and k the number
    of searches so far, two for each sweep. A larger lead, or no other class, counts as `lead`. A
    sweep that lowered the energy is not the last one. Any other one is, if there is no new word of
    the first sector to hold.

    Repeats: with repeats = N, a shot that is not clear gets this whole search N times, each time
    from the start and with other random factors of the BP runs. A class gets the largest weight
    that a search found for it, and the class with the largest one wins. So more repeats never lower
    the weight of a class. Time and memory grow with them. Repeat r has the factors of the seed
    candidates.seed + r, so decoders with neighbouring seeds share searches. Each search sums over
    other connected changes, and the same class can get slightly different weights. So a small lead
    of the best class is less exact than without repeats. decode_candidates has no search and
    ignores them.

    The BP for the averaged DEM sums exactly over the faults of up to `block_size` checks together
    where a lost atom joins them, at most 8. In the energies, the loss times are summed by BP
    between the atoms that depend on each other. This is exact if these atoms form no loop.
    """

    candidates: EnsembleConfig = CANDIDATES
    window: float = 36.0
    lead: float = 18.0
    first_searches: int = 2
    sweeps: int = 16
    beam: int = 6
    free_words: int = 4
    iterations: int = 4
    block_size: int = 6
    repeats: int = 1

    def __post_init__(self) -> None:
        counts = self.first_searches, self.sweeps, self.beam, self.iterations, self.repeats
        if min(*counts, self.block_size) < 1 or self.free_words < 0:
            raise ValueError("a count is too small")
        if not (0 < self.window <= 1000 and 0 < self.lead <= 1000):
            raise ValueError("the window and the lead must be between 0 and 1000")
        if self.candidates.max_runs > TABLE:
            raise ValueError(f"a search can have at most {TABLE} runs")
        if self.candidates.gamma_interval is not None:
            raise ValueError("the runs have no memory here, so they cannot use a gamma_interval")
        if self.block_size > 8:
            raise ValueError("a block can have at most 8 checks")

    def to_core(self) -> _core.JointSearchSettings:
        """The native settings without the candidates."""
        return _core.JointSearchSettings(
            iterations=self.iterations,
            block_size=self.block_size,
            window=self.window,
            lead=self.lead,
            first_searches=self.first_searches,
            sweeps=self.sweeps,
            beam=self.beam,
            free_words=self.free_words,
            repeats=self.repeats,
        )


def _factors(problem: DecodingProblem, config: EnsembleConfig, repeats: int) -> NDArray[np.float32]:
    """The random factors of the weights in one sector, for each run of the table. Every repeat has
    runs of its own, with the next seed."""
    unit = problem.with_priors(1 / (1 + np.e))  # all weights are 1
    parts = [replace(config, max_runs=TABLE).tables(unit)[0]]
    for r in range(1, repeats):
        seed = (config.seed + r) % 2**31  # the largest seed is 2**31 - 1
        again = replace(config, max_runs=_repeat_table(config), seed=seed)
        parts.append(again.tables(unit)[0])
    return np.concatenate(parts)


def _repeat_table(config: EnsembleConfig) -> int:
    return min(TABLE, max(REPEAT_TABLE, 4 * config.max_runs))


class AtomLossFEED:
    """Decodes CSS circuits whose atoms can be lost at unknown times.

    Make one with from_circuit, and use decode_batch. It searches the configurations of faults of
    both CSS sectors together, because they share the loss times, and sums over these times. The
    first sector has the observables. `second_labels` gives the class of every column of the second
    sector as a bit mask (second_sector_labels). It only organizes the search: the result sums over
    the classes of the second sector.

    With threads = N, a batch is decoded with N shots at the same time, and a single shot by N
    threads together. The results do not depend on N.

    With device="gpu" an NVIDIA GPU makes the BP runs with OSD and the greedy descent, for all shots
    at work together, and the threads do the rest. A thread that waits for the GPU leaves its
    processor to others, so there should be more threads than processors. BP visits the checks in
    another order there and with numbers of half precision, so a few shots get another result than
    on the CPU.

    problems: the decoding problem of each sector, for another decoder whose errors go to
    decode_candidates. Their priors know nothing about lost atoms, see averaged_priors.

    The decoder keeps the buffers of its threads for the next batch. Calls from several threads wait
    for each other. It cannot be pickled or used after a fork: make one in every process.
    """

    def __init__(
        self,
        template: TemplateDEM,
        second_labels: NDArray[np.int64] | None = None,
        settings: SearchConfig | None = None,
        *,
        threads: int = 1,
        device: Device = "cpu",
    ) -> None:
        if type(threads) is not int or threads < 1:
            raise ValueError("threads must be a positive integer")
        if device not in get_args(Device):
            raise ValueError("device must be 'cpu' or 'gpu'")
        self.graph = LossGraph(template)
        self.settings = settings = settings or SearchConfig()
        self.threads = threads
        self.device = device
        problems = [p.with_dem_stabilizers() for p in template.problems]
        self.problems = tuple(problems)
        self.num_observables = problems[0].num_observables
        if self.num_observables > MAX_LABEL_BITS:
            raise ValueError(f"at most {MAX_LABEL_BITS} observables are possible")
        dense = np.asarray(problems[0].observables.toarray(), np.int64)
        labels = [(dense << np.arange(len(dense))[:, None]).sum(axis=0)]
        if len(problems) == 2:
            if second_labels is None or len(second_labels) != problems[1].num_mechanisms:
                raise ValueError("expected one label for each column of the second sector")
            labels.append(np.asarray(second_labels, np.int64))
        runs = settings.candidates
        factors = [_factors(p, runs, settings.repeats) for p in problems]
        sizes, columns, shift = [], [], 0
        for p in problems:
            sizes.append(np.diff(p.dem_stabilizers.indptr))
            columns.append(p.dem_stabilizers.indices + shift)
            shift += p.num_mechanisms
        self._native = _core.AtomLossDecoder(
            graph=self.graph.native,
            move_offsets=np.cumsum(np.concatenate([[0], *sizes])),
            move_columns=np.concatenate(columns),
            column_labels=np.concatenate(labels).astype(np.uint32),
            settings=settings.to_core(),
            runs=[
                _core.RunSettings(
                    *runs.to_core(p), runs.max_runs, runs.scaling, TABLE, _repeat_table(runs)
                )
                for p in problems
            ],
            factors=factors,
        )
        if device == "gpu":
            from .gpu.server import serve_on_gpu

            serve_on_gpu(self, self._native, problems, labels, runs, factors)

    @classmethod
    def from_circuit(
        cls,
        circuit: LossCircuit,
        settings: SearchConfig | None = None,
        *,
        threads: int = 1,
        device: Device = "cpu",
    ) -> AtomLossFEED:
        """The decoder for the detectors, the observables and the loss flags of a circuit. What the
        circuit must have is explained in LossCircuit."""
        if circuit.num_observables > MAX_LABEL_BITS:
            raise ValueError(f"at most {MAX_LABEL_BITS} observables are possible")
        template = TemplateDEM.from_circuit(circuit)
        labels = second_sector_labels(circuit, template) if len(template.problems) == 2 else None
        return cls(template, labels, settings, threads=threads, device=device)

    def decode_batch(
        self,
        syndromes: ArrayLike,
        loss_flags: ArrayLike,
        aux_syndromes: ArrayLike | None = None,
    ) -> DecodeResult:
        """Decode shots, one row of bits each.

        syndromes: the detectors of the first sector. loss_flags: one for each atom that is read out
        with a flag, 1 if it is missing. aux_syndromes: the detectors of the second sector, required
        if the circuit has them.
        """
        s, flags = self.graph.inputs(syndromes, loss_flags, aux_syndromes)
        return self._result(
            *self._native.decode_batch(s, flags, max_classes=MAX_CLASSES, threads=self.threads)
        )

    def averaged_priors(self, loss_flags: ArrayLike) -> FloatArray:
        """The probability of every column in one shot, averaged over the loss times.

        A column is a fault mechanism. With the prior p of the column, this is (1 - q) / 2 + q p,
        where q is the probability that no lost atom makes the column random. This q follows from
        the loss flags alone, without the syndrome. The columns are those of both sectors, the first
        one in front. For another decoder:

            priors = decoder.averaged_priors(loss_flags)
            first, second = np.split(priors, [decoder.problems[0].num_mechanisms])
            problem = decoder.problems[0].with_priors(first)
        """
        p = np.concatenate([problem.priors for problem in self.problems])
        _, q = self.sum_loss_times(loss_flags, np.zeros(len(p)))
        return 0.5 - q * (0.5 - p)

    def decode_candidates(
        self, loss_flags: ArrayLike, candidates: ArrayLike, *, syndrome: ArrayLike | None = None
    ) -> DecodeResult:
        """Decode one shot with the candidates of another decoder instead of a search.

        candidates: one row of bits for each configuration of faults. All must have the same
        syndrome. The columns are those of both sectors, the first one in front. So errors e and f
        for problems[0] and problems[1] make the candidate np.concatenate((e, f)), and several
        errors of each sector make one candidate for every pair. With one sector it is e alone.
        syndrome: the detectors of both sectors in this order, to check that the candidates belong
        to the shot.

        Every candidate descends to a local minimum of the energy, which sums over the loss times.
        The lowest minima take the parts of all others that lower their energy. Then the classes are
        compared as in decode_batch, each one by the sum over the configurations around its minima.
        The order of the candidates does not matter, and a repeated one counts once.

        The result has one row, and `checks` is 1. It has the classes of the minima. The decoder
        does not look for others, so a likely class without a candidate is missing. Another decoder
        finds the likely ones much more often with the averaged_priors of the shot. `window` drops
        nothing here: a class far above the best one only gets a low score.
        """
        flags = self.graph.flags(loss_flags)
        words = np.asarray(candidates)
        if words.ndim == 1 and len(words):
            words = words[None]
        if words.ndim and not len(words):
            raise ValueError("at least one candidate is required")
        if words.ndim != 2 or words.shape[1] != self.graph.n_cols:
            raise ValueError(f"candidates must have shape (candidates, {self.graph.n_cols})")
        if not np.all((words == 0) | (words == 1)):
            raise ValueError("candidates must contain only bits")
        words = np.unique(words.astype(np.uint8), axis=0)  # in a fixed order
        sectors = np.split(words.T, [self.graph.n_primary])
        syndromes = np.concatenate(
            [(p.checks @ e) % 2 for p, e in zip(self.problems, sectors, strict=False)]
        )
        if np.any(syndromes != syndromes[:, :1]):
            raise ValueError("the candidates must have the same syndrome")
        s = np.ascontiguousarray(syndromes[:, 0])
        if syndrome is not None and np.any(s != binary_vector(syndrome, len(s), "syndrome")):
            raise ValueError("the candidates do not have the given syndrome")
        return self._result(
            *self._native.decode_candidates(
                s,
                flags,
                offsets=np.cumsum([0, *np.count_nonzero(words, axis=1)]),
                columns=np.nonzero(words)[1],
                max_classes=MAX_CLASSES,
                threads=self.threads,
            )
        )

    def _result(
        self,
        labels: NDArray[np.uint32],
        scores: FloatArray,
        checks: IntArray,
        sums: IntArray,
    ) -> DecodeResult:
        bits = np.arange(self.num_observables, dtype=np.uint32)
        observables = ((labels[:, :1] >> bits) & 1).astype(np.uint8)
        return DecodeResult(observables, labels, scores, checks, sums)

    def sum_loss_times(self, loss_flags: ArrayLike, biases: ArrayLike) -> tuple[float, FloatArray]:
        """ln of the sum over the loss times of one shot, as the energies and the averaged DEM use
        it.

        The columns are those of both sectors. A lost atom covers the columns that it makes random.
        `biases` holds x_j = E[(-1)^bit] of every column if nothing covers it. The sum is
        sum_t P(t, flags) prod_j 1 / (1 + x_j) over the covered columns, without those that are
        covered at all times. Also returns the probability of every column that nothing covers it,
        given the bits of all other columns.
        """
        return self.graph.native.sum_loss_times(self.graph.flags(loss_flags), biases)

    def energies(self, loss_flags: ArrayLike, words: Sequence[Sequence[int]]) -> FloatArray:
        """The effective energies of configurations of one shot, relative to the one without faults.

        An energy is -ln P, summed over the loss times. words: each configuration lists its columns.
        Those of the second sector count after those of the first.
        """
        offsets = np.cumsum([0, *map(len, words)])
        columns = np.array([j for word in words for j in sorted(word)], np.int32)
        return self._native.energies(self.graph.flags(loss_flags), offsets, columns)
