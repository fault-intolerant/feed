"""The stages of the ensemble on the CPU, the reference for those on the GPU, and the decoder with stages of both kinds."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from feed import DecodingProblem, EnsembleConfig, FreeEnergyConfig
from feed.gpu import ensemble
from feed.gpu.arrays import pack_bits
from feed.gpu.ensemble_stages import EnsemblePlan, RunBatch
from feed.gpu.native import pointers
from feed.gpu.reference import ReferenceEstimator, ReferenceOSD
from feed.gpu.stages import BPBatch, OSDBatch


@lru_cache(maxsize=1)
def _native() -> Any:
    """check_serial.cpp, compiled for the tests."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("needs the compiler c++")
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / "check_serial.so"
        source = Path(__file__).with_name("check_serial.cpp")
        subprocess.run([compiler, "-O2", "-std=c++20", "-ffp-contract=off", "-shared", "-fPIC", str(source), "-o", str(out)],
                       check=True)
        found = ctypes.CDLL(str(out))
    p, n = ctypes.c_void_p, ctypes.c_int
    found.check_serial.argtypes = [n, p, p, n, p, p, p, p, ctypes.c_float, n, n, p, p, p, p]
    return found


class ReferenceEnsembleBP:
    """Check-serial min-sum (check_serial.cpp), one lane after another. order: of the checks that are left."""

    xp = np

    def __init__(self, plan: EnsemblePlan, *, order: np.ndarray | None = None) -> None:
        self.plan, a = plan, plan.reduced
        self.order = np.arange(a.m) if order is None else order
        lengths = np.diff(a.check_offsets)[self.order]
        self._begin = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
        self._columns = np.concatenate([a.check_columns[a.check_offsets[r] : a.check_offsets[r + 1]]
                                        for r in self.order]).astype(np.int32)
        weights, gammas = plan.tables
        self._weights = weights.astype(np.float32, order="C")
        self._gammas = None if gammas is None else gammas.astype(np.float32)

    def reduce(self, syndromes: np.ndarray) -> np.ndarray:
        return self.plan.unit_rows.reduce(syndromes)

    def reserve(self, shots: int, rows: int) -> None:
        whole, a = self.plan.arrays, self.plan.reduced
        self._chain = np.zeros((shots, self.plan.config.chains, a.n), np.float32)
        self._hard = np.zeros((rows, whole.words), np.uint32)
        self._reliability = np.zeros((rows, whole.n), np.float32)

    def results(self) -> BPBatch:
        none = np.zeros(0)
        return BPBatch(none, none, none, self._hard, self._reliability)

    def run(self, syndromes: Any, shot: np.ndarray, run: np.ndarray, patience: np.ndarray, row: np.ndarray) -> RunBatch:
        decode = _native().check_serial
        c, a, unit, n = self.plan.config, self.plan.reduced, self.plan.unit_rows, self.plan.arrays.n
        lanes = len(shot)
        out = RunBatch(np.zeros(lanes, np.int32), np.zeros(lanes, np.int32), np.zeros(lanes, np.uint64))
        history, posterior = np.zeros((2, a.n), np.float32)
        hard = np.zeros(a.n, np.uint8)
        for i, (s, r) in enumerate(zip(shot.tolist(), run.tolist(), strict=True)):
            syndrome, fixed = np.ascontiguousarray(syndromes[s, : a.m][self.order]), syndromes[s, a.m :]
            start = self._chain[s, r % c.chains] if c.chains and r >= c.chains else None
            out.iterations[i] = decode(
                a.m, *pointers(self._begin, self._columns), a.n, *pointers(syndrome, self._weights[r]),
                0 if self._gammas is None else self._gammas[r].ctypes.data, 0 if start is None else start.ctypes.data,
                c.scaling, c.max_iterations, int(patience[i]), *pointers(history, posterior, hard),
                out.residual[i : i + 1].ctypes.data)
            if c.chains:
                self._chain[s, r % c.chains] = posterior
            if out.iterations[i] > 0:
                out.hash[i] = np.bitwise_xor.reduce(a.key[hard != 0], initial=np.uint64(0))
            # both for every run, which the decoder does not need
            word = np.zeros(n, np.uint8)
            word[unit.columns], word[unit.fixed] = hard, fixed
            self._hard[row[i]] = pack_bits(word)
            self._reliability[row[i], unit.columns] = history
            self._reliability[row[i], unit.fixed] = np.where(fixed, -1e30, 1e30)
        return out


class ReferenceEnsembleOSD:
    """feed._core.OsdSearch, one lane after another."""

    xp = np

    def __init__(self, plan: EnsemblePlan) -> None:
        self._search = ReferenceOSD(plan.touched, pair_columns=plan.pair_columns, single_columns=plan.single_columns,
                                    shortlist=plan.config.shortlist)

    def run(self, syndromes: Any, shot: np.ndarray, bp: BPBatch, row: np.ndarray, lower: np.ndarray) -> OSDBatch:
        return self._search.run(syndromes, shot, bp, row, lower)


def bp_outcomes(problem: DecodingProblem, syndromes: np.ndarray, shot: np.ndarray, run: np.ndarray) -> BPBatch:
    """Of these runs of perturbed BP, one row for each lane."""
    plan = EnsemblePlan(problem, EnsembleConfig())
    bp, lanes = ReferenceEnsembleBP(plan), len(shot)
    bp.reserve(len(syndromes), lanes)
    out = bp.run(bp.reduce(syndromes), shot, run, np.full(lanes, plan.config.patience), np.arange(lanes))
    found = bp.results()
    return BPBatch(out.iterations > 0, np.abs(out.iterations), np.zeros(lanes, np.uint64), found.hard, found.reliability)


def make_ensemble(problem: DecodingProblem, generator: str | EnsembleConfig = "perturbed_bp", *, bp: str = "gpu",
                  others: str = "gpu", free_energy: FreeEnergyConfig | None = None, workers: int | None = None,
                  **options: Any) -> ensemble.EnsembleDecoder:
    """bp, others: "gpu", or "cpu" for the stages above, for BP and for OSD with the estimator."""
    config = generator if isinstance(generator, EnsembleConfig) else EnsembleConfig.of(generator)  # type: ignore[arg-type]
    if bp == others == "gpu":
        return ensemble.make_ensemble(problem, config, free_energy=free_energy, workers=workers, **options)
    plan = EnsemblePlan(problem, config)

    def stages() -> ensemble.EnsembleWorker:
        if others == "cpu":
            return ensemble.EnsembleWorker(
                ReferenceEnsembleBP(plan), ReferenceEnsembleOSD(plan), ReferenceEstimator(plan.touched, free_energy))
        from feed.gpu.estimator import GpuEstimator
        from feed.gpu.osd import GpuOSD

        osd = GpuOSD(plan.touched, pair_columns=plan.pair_columns, single_columns=plan.single_columns,
                     shortlist=plan.config.shortlist)
        return ensemble.EnsembleWorker(ReferenceEnsembleBP(plan), osd, GpuEstimator(plan.touched, free_energy))

    return ensemble.EnsembleDecoder(plan, [stages() for _ in range(workers or 1)], **options)
