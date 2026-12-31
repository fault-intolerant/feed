"""Uniform loss noise with teleportation: the circuit and the exact reference against Stim, then the
simulator."""

from collections import defaultdict
from dataclasses import replace

import numpy as np
import pytest
import stim
from loss_exact import ExactCircuit, distribution, refreshed_surface3

from feed.atom_loss import CSSLossSimulator, LossCircuit
from feed.atom_loss.codes import rotated_surface
from feed.atom_loss.memory import ScheduledCode, UniformNoise, build_refreshed_memory
from feed.codes import BIVARIATE_BICYCLE_CODES


def goodness(expected, codes, floor=20):
    """chi2 per cell, after requiring that no impossible outcome occurred."""
    count = np.bincount(codes, minlength=expected.size)
    assert count[expected < 1e-13].sum() == 0
    mean = expected * len(codes)
    use = mean > floor
    assert use.sum() > 10
    return ((count[use] - mean[use]) ** 2 / mean[use]).mean()


def pack(bits):
    return bits.astype(np.int64) @ (1 << np.arange(bits.shape[1]))


def literal(circuit, pauli, loss, basis, period, rounds=2):
    """The same memory written step by step with R, H, CX, M and one channel per operation.

    Takes only the gate order from `circuit`. Returns Stim text and the survival
    probability of each readout atom.
    """
    blocks, checks = 18 if period else 9, 4
    x = list(range(blocks, blocks + checks))
    z = list(range(blocks + checks, blocks + 2 * checks))
    layers = [
        list(zip(i.targets[::2], i.targets[1::2], strict=True))
        for i in circuit.instructions
        if i.op == "CX"
    ]
    # Steps as (name, atoms) lists. Atoms of one step are disjoint.
    data = list(range(9))
    steps, open_step = [], [("R", data)]
    for r in range(1, rounds + 1):
        if period and r % period == 0:
            new = [q + 9 for q in data] if data[0] == 0 else [q - 9 for q in data]
            steps += [open_step, [("R", new + z + x)], [("H", new + x)]]
            steps += [[("CX", layers.pop(0))] for _ in range(4)]
            steps += [[("H", x)], [("M", z + x)], [("CX", layers.pop(0))]]
            open_step = [("M", data)]
            data = new
        else:
            open_step.append(("R", x))
            steps += [open_step, [("H", x + (data if basis == "X" and r == 1 else []))]]
            steps += [[("CX", layers.pop(0))] for _ in range(4)]
            steps += [[("H", x)], [("M", x), ("R", z)]]
            steps += [[("CX", layers.pop(0))] for _ in range(4)]
            open_step = [("M", z)]
    steps.append(open_step)
    steps += [[("H", data)]] if basis == "X" else []
    steps.append([("M", data)])
    assert not layers
    lines, active, alive, survival = [], set(), defaultdict(lambda: 1.0), []
    for step in steps:
        touched = set()
        for name, atoms in step:
            flat = [q for pair in atoms for q in pair] if name == "CX" else atoms
            text = " ".join(map(str, flat))
            assert not touched & set(flat)
            touched |= set(flat)
            if name == "M":
                lines.append(f"M({pauli}) {text}")
                survival += [alive[q] for q in flat]
                active -= set(flat)
                continue
            assert name == "R" or set(flat) <= active
            lines.append(f"{name} {text}")
            noise = {"R": f"X_ERROR({pauli})", "CX": f"DEPOLARIZE2({pauli})"}
            lines.append(f"{noise.get(name, f'DEPOLARIZE1({pauli})')} {text}")
            for q in flat:
                if name == "R":
                    alive[q] = 1.0
                    active.add(q)
                alive[q] *= (1 - loss / 2) ** 2 if name == "CX" else 1 - loss
        idle = sorted(active - touched)
        if idle:
            lines.append(f"DEPOLARIZE1({pauli / 10}) " + " ".join(map(str, idle)))
        for q in idle:
            alive[q] *= 1 - loss / 10
    n = circuit.num_measurements
    rows = [i.targets for i in circuit.instructions if i.op == "DETECTOR"] + circuit.aux_detectors
    lines += ["DETECTOR " + " ".join(f"rec[{m - n}]" for m in row) for row in rows]
    for i in circuit.instructions:
        if i.op == "OBSERVABLE_INCLUDE":
            lines.append("OBSERVABLE_INCLUDE(0) " + " ".join(f"rec[{m - n}]" for m in i.targets))
    return "\n".join(lines), survival


def merged(faults):
    total = {}
    for v, p in faults:
        q = total.get(v, 0.0)
        total[v] = p + q - 2 * p * q
    return total


@pytest.mark.parametrize("basis", ["Z", "X"])
@pytest.mark.parametrize("period", [2, None])
@pytest.mark.parametrize("noise", [UniformNoise(0.02), UniformNoise(0.02, 0.8, pair_loss=False)])
def test_circuit_against_literal_steps(basis, period, noise):
    circuit = build_refreshed_memory(rotated_surface(3), 2, noise, basis=basis, period=period)
    text, survival = literal(circuit, noise.pauli, noise.loss, basis, period)
    model = ExactCircuit(circuit)
    faults = []
    dem = stim.Circuit(text).detector_error_model(approximate_disjoint_errors=False)
    for e in dem.flattened():
        if e.type == "error":
            bits = (t.val if t.is_relative_detector_id() else model.ns for t in e.targets_copy())
            faults.append((sum(1 << b for b in bits), e.args_copy()[0]))
    mine, stims = merged(model.columns({})[1]), merged(faults)
    assert mine.keys() == stims.keys()
    np.testing.assert_allclose([mine[v] for v in stims], list(stims.values()), rtol=1e-9)
    for h, expected in enumerate(survival):
        lost = 1 - np.prod([1 - circuit.instructions[i].arg for i in model.sites[h]])
        assert lost == pytest.approx(1 - expected)


@pytest.mark.parametrize("basis", ["Z", "X"])
@pytest.mark.parametrize("period, atoms", [(4, 2304), (None, 1872)])
def test_gross_code_without_noise(basis, period, atoms):
    code = ScheduledCode.from_bb(BIVARIATE_BICYCLE_CODES["[[144,12,12]]"])
    circuit = build_refreshed_memory(code, 12, UniformNoise(0), basis=basis, period=period)
    s = CSSLossSimulator(circuit).sample(64, 11)
    records = s.detectors, s.aux_detectors, s.loss_flags, s.observables
    assert [x.shape[1] for x in records] == [936, 11 * 72 + 6, atoms, 12]
    assert not any(x.any() for x in records)


def test_pair_loss_and_idle_steps():
    p = 0.2
    single, alpha = UniformNoise(p).gate_loss
    both = alpha * single + (1 - alpha) * single**2
    a = p / 4
    assert single == pytest.approx(a + (1 - a) * a)
    assert both == pytest.approx(a + (1 - a) * a * a)
    assert UniformNoise(p, pair_loss=False).gate_loss == (single, 0)
    # A data atom of a standard round idles in 10 of 16 steps.
    code = ScheduledCode.from_bb(BIVARIATE_BICYCLE_CODES["[[72,12,6]]"])
    loss = []
    for rounds in (3, 4):
        model = ExactCircuit(build_refreshed_memory(code, rounds, UniformNoise(p), period=None))
        ops = model.ops
        loss.append(np.prod([1 - ops[i].arg for i in model.sites[-1]]))
    assert loss[1] / loss[0] == pytest.approx((1 - single) ** 6 * (1 - p / 20) ** 10)


@pytest.mark.parametrize("name", ["[[72,12,6]]", "[[144,12,12]]"])
def test_layer_order(name):
    code = BIVARIATE_BICYCLE_CODES[name]
    n = code.num_cells
    s = ScheduledCode.from_bb(code)
    # Data minus check on the torus, first pair of each layer, from the authors' code file.
    # Their labels are the inverse of ours.
    x = [(0, 9, 0), (0, 0, 4), (0, 0, 5), (1, 10, 0), (1, 11, 0), (1, 0, 3)]
    z = [(0, 2, 0), (0, 1, 0), (0, 0, 3), (1, 3, 0), (1, 0, 2), (1, 0, 1)]
    for layers, steps, h in ((s.x_layers, x, code.hx), (s.z_layers, z, code.hz)):
        for layer, (block, dx, dy) in zip(layers, steps, strict=True):
            assert len({c for c, _ in layer}) == len({q for _, q in layer}) == n
            for c, q in layer:
                (a, b), (u, v) = divmod(c, code.m), divmod(q % n, code.m)
                assert q // n == block
                assert (a - u - dx) % code.l == (b - v - dy) % code.m == 0
        assert np.array_equal(
            sum(
                np.eye(n, dtype=int)[:, [c for c, _ in sorted(layer)]]
                @ np.eye(2 * n, dtype=int)[[q for _, q in sorted(layer)]]
                for layer in layers
            ),
            h,
        )
    with pytest.raises(ValueError):
        ScheduledCode.from_bb(code, ((0, 1, 2, 3, 4, 4), range(6)))


@pytest.mark.parametrize("period", [2, None])
@pytest.mark.parametrize(
    ("lost", "results"), [(0, "zero"), (1, "zero"), (3, "zero"), (3, "random")]
)
def test_fixed_times_against_stim(period, lost, results):
    circuit = replace(
        refreshed_surface3(0.06, basis="XZ"[lost % 2], period=period), lost_results=results
    )
    model = ExactCircuit(circuit)
    rng = np.random.default_rng(lost)
    picked = rng.choice(len(model.readouts), lost, replace=False)
    history = {int(h): int(rng.choice(model.sites[h])) for h in picked}
    gone = {}
    lines = []
    lost_at = {(model.readouts[h][0], i) for h, i in history.items()}
    for i, op in enumerate(circuit.instructions):
        for k in range(0, len(op.targets), 2 if op.op in ("CX", "DEPOLARIZE2") else 1):
            q = op.targets[k]
            if op.op in ("R", "RX"):
                gone[q] = False
                lines.append(f"{op.op} {q}")
            elif op.op in ("M", "MX"):
                random = gone[q] and results == "random"
                if gone[q]:
                    lines.append(f"{'R' if (op.op == 'M') != random else 'RX'} {q}")
                lines.append(f"{op.op}({0 if gone[q] else op.arg}) {q}")
            elif op.op in ("X_ERROR", "Z_ERROR", "DEPOLARIZE1") and not gone[q]:
                lines.append(f"{op.op}({op.arg}) {q}")
            elif op.op == "CX" and not (gone[q] or gone[op.targets[k + 1]]):
                lines.append(f"CX {q} {op.targets[k + 1]}")
            elif op.op == "DEPOLARIZE2" and not (gone[q] and gone[op.targets[k + 1]]):
                lines.append(f"DEPOLARIZE2({op.arg}) {q} {op.targets[k + 1]}")
            elif op.op in ("LOSS1", "LOSS2") and (q, i) in lost_at:
                gone[q] = True
    raw = stim.Circuit("\n".join(lines)).compile_sampler(seed=5).sample(200000)
    bits = np.stack([np.bitwise_xor.reduce(raw[:, r], axis=1) for r in model.parities], axis=1)
    prob = distribution(model, *model.columns(history)).reshape(-1)
    assert prob.sum() == pytest.approx(1)
    assert goodness(prob, pack(bits)) < 1.3


@pytest.mark.parametrize("missing", [0, 1])
@pytest.mark.parametrize("keep", [0, 1])
def test_survivor_noise_at_a_skipped_gate(missing, keep):
    p = 0.3
    c = LossCircuit()
    c.append("R", [0, 1])
    c.append("LOSS1", [missing], 0.5)
    c.append("CX", [0, 1])
    c.append("DEPOLARIZE2", [0, 1], p, keep)
    m = c.append("M", [0, 1], flag_loss=True)
    c.append("DETECTOR", [m[1 - missing]])
    c.append("OBSERVABLE_INCLUDE", [m[missing]])
    s = CSSLossSimulator(c).sample(200000, 7)
    gone = s.loss_flags[:, missing].astype(bool)
    # Eight of the fifteen Paulis flip a given atom in Z.
    assert s.detectors[gone].mean() == pytest.approx(keep * 8 / 15 * p, abs=0.004)
    model = ExactCircuit(c)
    ((weight, prob),) = model.mixture([missing])
    assert weight == pytest.approx(0.5)
    assert prob[:, 1].sum() == pytest.approx(keep * 8 / 15 * p)


@pytest.mark.parametrize("period", [2, None])
def test_simulator_follows_the_reference(period):
    circuit = refreshed_surface3(0.04, period=period)
    model = ExactCircuit(circuit)
    shots = 6000000
    s = CSSLossSimulator(circuit).sample(shots, 12)
    bits = np.hstack((s.detectors, s.aux_detectors, s.observables))
    data = [h for h, (q, _, _) in enumerate(model.readouts) if q < 18][:9]
    for flags in ((data[4],), (data[0], data[1]), (0, data[3])):
        want = np.isin(np.arange(circuit.num_loss_flags), flags)
        keep = (s.loss_flags == want).all(axis=1)
        parts = model.mixture(flags)
        total = sum(w for w, _ in parts)
        assert keep.mean() == pytest.approx(total, abs=5 * (total / shots) ** 0.5)
        if keep.sum() > 2000:
            expected = sum(w * d for w, d in parts).reshape(-1) / total
            assert goodness(expected, pack(bits[keep]), floor=5) < 1.5
