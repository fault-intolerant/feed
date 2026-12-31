"""The compiled circuit as arrays: both detector graphs and the loss sites of every atom."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import block_diag

from .. import _core
from .._typing import BitArray, FloatArray, IntArray
from ..energy import binary_vector
from .template import TemplateDEM


def _pauli_bits(template: TemplateDEM) -> tuple[FloatArray, IntArray, FloatArray]:
    """The Pauli faults as independent bits: one for each column, and one for each pair of columns
    of both sectors that some fault flips together. Returns the biases 1 - 2p of the columns, the
    pairs, and their biases."""
    priors = np.concatenate([p.priors for p in template.problems])
    if len(template.problems) == 1:
        return 1.0 - 2.0 * priors, np.empty((0, 2), np.int32), np.empty(0)
    n, m = (p.num_mechanisms for p in template.problems)
    a, b = template.fault_columns
    bias = 1.0 - 2.0 * template.fault_rates
    shared = (a >= 0) & (b >= 0)
    # Multiplying biases is the XOR of independent bits.
    keys, which = np.unique(a[shared].astype(np.int64) * m + b[shared], return_inverse=True)
    pairs = np.column_stack((keys // m, keys % m + n)).astype(np.int32)
    pair_bias = np.ones(len(keys))
    np.multiply.at(pair_bias, which, bias[shared])
    private = np.ones(n + m)
    for column, offset in ((a, 0), (b, n)):
        keep = (column >= 0) & ~shared
        np.multiply.at(private, column[keep] + offset, bias[keep])
    # Columns that only a lost atom flips keep the small probability of the template.
    every = private.copy()
    for side in (0, 1):
        np.multiply.at(every, pairs[:, side], pair_bias)
    marginal = 1.0 - 2.0 * priors
    assert np.allclose(every, marginal, rtol=0, atol=2.01e-7)
    private[every == 1] = marginal[every == 1]
    return private, pairs, pair_bias


def _bits(values: ArrayLike, width: int, name: str) -> BitArray:
    arr = np.atleast_2d(np.asarray(values))
    if arr.ndim != 2 or arr.shape[1] != width:
        raise ValueError(f"{name} must have shape (shots, {width})")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{name} must contain only bits")
    return np.ascontiguousarray(arr, dtype=np.uint8)


class LossGraph:
    """The columns of both sectors, those of the first one in front, and the loss sites of every
    atom.

    An atom here lasts from its reset to the readout with its loss flag, and has the number of this
    flag.

    native: the same for the C++ code, which has copies of the arrays.
    time_offsets: where the sites of each atom start. After its last site comes survival.
    time_prior: the probability of every site and of survival, together with the flag. Row 0: it is
      not raised. These are the numbers that the decoder reads at every shot, so a study can write
      other ones here between two calls, for example known loss times.
    instructions: the instruction of every site, -1 for survival.
    """

    def __init__(self, template: TemplateDEM):
        self.template = template
        problems = template.problems
        self.n_primary = problems[0].num_mechanisms
        self.n_aux_checks = sum(p.num_checks for p in problems[1:])
        checks = block_diag([p.checks for p in problems], format="csc")
        rows = checks.tocsr()
        shift = 0, self.n_primary  # the first column of each sector

        guards = {
            (g.atom, g.column + shift[g.sector]): (g.source, g.first) for g in template.guards
        }
        time_offsets, prior, instructions = [0], [], []
        mask_offsets, mask_cols, guard_sources = [0], [], []
        active_offsets, active_slots = [0], []
        for h, sites in enumerate(template.atoms):
            start = time_offsets[-1]
            masks: dict[int, list[int]] = {}
            survival = 1.0
            for t, site in enumerate(sites):
                prior.append(site.survival * site.p)
                instructions.append(site.instruction)
                survival *= 1.0 - site.p
                for columns, first in zip(site.columns, shift, strict=False):
                    for j in columns.tolist():
                        masks.setdefault(j + first, []).append(start + t)
            prior.append(survival)
            instructions.append(-1)
            time_offsets.append(len(prior))
            for j, slots in sorted(masks.items()):
                source = guards.pop((h, j), (-1, -1))
                # The sum over the loss times needs this.
                assert source[0] < 0 or slots == list(range(start, start + len(slots)))
                guard_sources.append(source)
                mask_cols.append(j)
                active_slots.extend(slots)
                active_offsets.append(len(active_slots))
            mask_offsets.append(len(mask_cols))
        assert not guards

        # For a gate that can lose both atoms at once: the probabilities that both survive, one is
        # lost, and both are lost, divided by those of independent losses.
        partners = np.full((len(prior), 2), -1, dtype=np.int32)
        ratios = np.ones((len(prior), 3))
        for gate in template.pairs:
            p, alpha = gate.p, gate.alpha
            if p == 1:  # a certain loss has nothing to correlate
                continue
            (a, _), (b, _) = gate.ends
            u, v = (time_offsets[h] + k for h, k in gate.ends)
            partners[u], partners[v] = (b, v), (a, u)
            ratios[u] = ratios[v] = (
                1 + alpha * p / (1 - p),
                1 - alpha,
                1 + alpha * (1 - p) / p,
            )
        raised = np.where(
            np.array(instructions) < 0, template.false_positive, 1.0 - template.false_negative
        )
        private, pairs, pair_bias = _pauli_bits(template)
        self.n_cols = len(private)
        self.time_offsets = np.asarray(time_offsets, np.int32)
        self.instructions = np.asarray(instructions, np.int32)
        self.num_loss_flags = len(template.atoms)
        self.native = _core.LossGraph(
            n_primary=self.n_primary,
            n_primary_checks=problems[0].num_checks,
            row_offsets=rows.indptr,
            row_cols=rows.indices,
            col_offsets=checks.indptr,
            col_rows=checks.indices,
            time_offsets=self.time_offsets,
            partners=partners.ravel(),
            time_prior=(np.array([1.0 - raised, raised]) * prior).ravel(),
            ratios=ratios.ravel(),
            mask_offsets=mask_offsets,
            mask_cols=mask_cols,
            active_offsets=active_offsets,
            active_slots=active_slots,
            guard_sources=np.array(guard_sources, np.int32).ravel(),
            private_bias=private,
            pair_cols=pairs.ravel(),
            pair_bias=pair_bias,
        )
        self.time_prior: FloatArray = self.native.time_prior

    def flags(self, loss_flags: ArrayLike) -> BitArray:
        """The loss flags of one shot."""
        return binary_vector(loss_flags, self.num_loss_flags, "loss_flags")

    def inputs(
        self, syndromes: ArrayLike, loss_flags: ArrayLike, aux_syndromes: ArrayLike | None
    ) -> tuple[BitArray, BitArray]:
        """The syndromes of both sectors side by side, and the loss flags, one row for each shot."""
        s = _bits(syndromes, self.template.problems[0].num_checks, "syndromes")
        flags = _bits(loss_flags, self.num_loss_flags, "loss_flags")
        if aux_syndromes is not None:
            aux = _bits(aux_syndromes, self.n_aux_checks, "aux_syndromes")
            if len(aux) != len(s):
                raise ValueError("inconsistent number of shots")
            s = np.concatenate((s, aux), axis=1)
        elif self.n_aux_checks:
            raise ValueError("aux_syndromes are required for this circuit")
        if len(flags) != len(s):
            raise ValueError("inconsistent number of shots")
        return s, flags
