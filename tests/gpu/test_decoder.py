"""FEEDDecoder(problem, device="gpu"): its methods, and its errors, most of which need no GPU."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import sleep
from types import SimpleNamespace

import numpy as np
import pytest

from feed import DecodingProblem, EnsembleConfig, FEEDDecoder, FreeEnergyConfig
from feed.gpu.decoder import GpuEnsemble

from . import needs_gpu
from .cases import Case, sample_block

GENERATORS = ("perturbed_bp", "hybrid", "relay_bp")
SMALL = DecodingProblem.from_matrices([[1, 1, 0], [0, 1, 1]], [[1, 0, 0]], [0.1, 0.1, 0.1])


# ---- without a GPU -----------------------------------------------------------------------------------


def test_import_leaves_cupy_out():
    code = "import sys, feed, feed.gpu, feed.gpu.decoder; assert 'cupy' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def fake_cupy(devices=1, current=0, nvrtc=True, capability="89"):
    class CUDARuntimeError(RuntimeError):
        pass

    def count():
        if devices is None:
            raise CUDARuntimeError("no driver")
        return devices

    def compile(code):
        if not nvrtc:
            raise OSError("libnvrtc.so.12")
        return SimpleNamespace(get_function=lambda name: None)

    runtime = SimpleNamespace(CUDARuntimeError=CUDARuntimeError, getDeviceCount=count, getDevice=lambda: current)
    cuda = SimpleNamespace(runtime=runtime, Device=lambda: SimpleNamespace(compute_capability=capability))
    return SimpleNamespace(cuda=cuda, RawModule=compile)


@pytest.mark.parametrize("cupy, error, message", [
    (None, ImportError, r'needs CuPy.*pip install "cupy-cuda12x\[ctk\]"'),
    (fake_cupy(devices=0), RuntimeError, "no NVIDIA GPU"),
    (fake_cupy(devices=None), RuntimeError, "no NVIDIA GPU: no driver"),
    (fake_cupy(devices=2, current=1), RuntimeError, "CUDA_VISIBLE_DEVICES"),
    (fake_cupy(capability="61"), RuntimeError, "compute capability 7.0"),
    (fake_cupy(nvrtc=False), RuntimeError, r"parts of CUDA.*cupy-cuda12x\[ctk\]"),
])
def test_what_is_missing(cupy, error, message, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    with pytest.raises(error, match=message):
        FEEDDecoder(SMALL, device="gpu")


def test_other_systems(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(RuntimeError, match="Linux"):
        FEEDDecoder(SMALL, device="gpu")


@pytest.mark.parametrize("options, message", [
    ({"device": "cuda"}, "device must be"),
    ({"threads": 2}, "threads"),
    ({"generator": FEEDDecoder(SMALL).generator}, "generator"),
    ({"generator": "other"}, "generator must be"),
    ({"ensemble": EnsembleConfig(votes_after_convergence=2), "votes_after_convergence": 3}, "votes_after_convergence"),
    ({"ensemble": EnsembleConfig(shortlist=32)}, "shortlist"),
])
def test_refused_options(options, message):
    with pytest.raises(ValueError, match=message):
        FEEDDecoder(SMALL, **{"device": "gpu", **options})


def test_calls_from_several_threads_wait():
    """Of any decoders: the kernels of two must not be on the GPU together, see ensemble_wide.py."""
    problem, at_work, most = Case("bb72", 0.005).problem(), [], []

    def decode(syndromes, corrections):
        at_work.append(None)
        sleep(0.002)
        most.append(len(at_work))
        at_work.pop()
        return SimpleNamespace(label=np.zeros(len(syndromes), np.uint64))

    decoders = [object.__new__(GpuEnsemble) for _ in range(2)]
    for decoder in decoders:
        decoder._problem, decoder._decoder = problem, SimpleNamespace(decode=decode)
        decoder._process = os.getpid()
    with ThreadPoolExecutor(4) as pool:
        one = np.zeros((1, problem.num_checks), np.uint8)
        list(pool.map(lambda k: decoders[k % 2].decode_batch(one, True), range(20)))
    assert most == [1] * 20


def test_after_fork():
    decoder = object.__new__(GpuEnsemble)
    decoder._problem, decoder._process = SMALL, os.getpid() + 1
    with pytest.raises(RuntimeError, match="spawn"):
        decoder.decode_batch(np.zeros((1, 2), np.uint8))


# ---- on the GPU --------------------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["bb72", "kasai"])  # 12 observables, and 580: too many for a label
def decoded(request):
    """A decoder, syndromes, and the corrections of the batch."""
    needs_gpu()
    case = {"bb72": Case("bb72", 0.004), "kasai": Case("kasai", 0.018)}[request.param]
    problem, syndromes = case.problem(), sample_block(case, 81_000, 40)[0]
    syndromes[3] = 0
    decoder = FEEDDecoder(problem, device="gpu")
    return problem, decoder, syndromes, decoder.decode_batch(syndromes)


def test_methods_agree(decoded):
    problem, decoder, syndromes, corrections = decoded
    assert corrections.dtype == np.uint8 and corrections.shape == (len(syndromes), problem.num_mechanisms)
    flips = np.stack([problem.observables_of(word) for word in corrections])
    found = decoder.predict_observables_batch(syndromes)
    assert found.dtype == np.uint8 and found.shape == (len(syndromes), problem.num_observables)
    np.testing.assert_array_equal(found, flips)
    for s, syndrome in enumerate(syndromes):
        np.testing.assert_array_equal(problem.syndrome_of(corrections[s]), syndrome)
        one, seen = decoder.decode(syndrome), decoder.predict_observables(syndrome)
        assert one.dtype == seen.dtype == np.uint8
        np.testing.assert_array_equal(one, corrections[s])
        np.testing.assert_array_equal(seen, flips[s])
    assert not corrections[3].any()


def test_input_is_checked_as_on_the_cpu(decoded):
    problem, decoder, syndromes, corrections = decoded
    checks = problem.num_checks
    for method in (decoder.decode, decoder.predict_observables):
        for wrong in (np.zeros(checks + 1), np.full(checks, 2), np.zeros((1, checks))):
            with pytest.raises(ValueError, match="binary vector"):
                method(wrong)
    for method in (decoder.decode_batch, decoder.predict_observables_batch):
        with pytest.raises(ValueError, match="one column per detector"):
            method(np.zeros((2, checks + 1)))
        with pytest.raises(ValueError, match="binary"):
            method(np.full((2, checks), 2))
        assert len(method(np.zeros((0, checks)))) == 0
    # other types, and rows that are not contiguous
    np.testing.assert_array_equal(decoder.decode_batch(syndromes.astype(bool)), corrections)
    np.testing.assert_array_equal(decoder.decode_batch(np.asfortranarray(syndromes)[::2]), corrections[::2])


def test_what_only_the_cpu_has(decoded):
    _, decoder, syndromes, _ = decoded
    with pytest.raises(ValueError, match="decode_detailed"):
        decoder.decode_detailed(syndromes[0])
    with pytest.raises(ValueError, match="generator"):
        _ = decoder.generator
    with pytest.raises(ValueError, match="estimator"):
        _ = decoder.estimator


@pytest.mark.parametrize("generator", GENERATORS)
def test_close_to_the_cpu(generator):
    """BP visits the checks in another order, so a few shots differ."""
    needs_gpu()
    case = Case("bb72", 0.003)
    problem, syndromes = case.problem(), sample_block(case, 81_001, 400)[0]
    gpu, cpu = (FEEDDecoder(problem, generator=generator, device=device) for device in ("gpu", "cpu"))
    same = gpu.predict_observables_batch(syndromes) == cpu.predict_observables_batch(syndromes)
    assert np.mean(same.all(axis=1)) > 0.98


def test_settings():
    needs_gpu()
    case = Case("surface5", 0.01)
    problem, syndromes = case.problem(), sample_block(case, 81_002, 100)[0]
    free = FreeEnergyConfig(recombination_passes=0, margin_gate=0.0)
    decoder = FEEDDecoder(
        problem, ensemble=EnsembleConfig(max_runs=20, search_every=2), votes_after_convergence=3, free_energy=free, device="gpu")
    plan, stages = decoder._native._decoder.plan, decoder._native._decoder.workers[0]
    assert (plan.config.max_runs, plan.config.search_every, plan.config.votes_after_convergence) == (20, 2, 3)
    assert stages.estimator.config.recombination_passes == 0 and stages.estimator.config.margin_gate == 0
    for syndrome, word in zip(syndromes, decoder.decode_batch(syndromes), strict=True):
        np.testing.assert_array_equal(problem.syndrome_of(word), syndrome)


def test_from_dem():
    needs_gpu()
    import stim

    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3, after_clifford_depolarization=0.01)
    decoder = FEEDDecoder.from_dem(circuit.detector_error_model(), generator="hybrid", device="gpu")
    detectors, observables = circuit.compile_detector_sampler(seed=5).sample(2000, separate_observables=True)
    failures = (decoder.predict_observables_batch(detectors) != observables).any(axis=1).sum()
    assert 0 < failures < 100


def test_problems_that_the_gpu_does_not_take():
    needs_gpu()
    with pytest.raises(ValueError, match="use 'cpu'.*valley_min"):
        FEEDDecoder(Case("bb72", 0.004).problem(), device="gpu", free_energy=FreeEnergyConfig(
            adaptive_valleys=False, valley_min=True))
    with pytest.raises(ValueError, match="use 'cpu'.*fix all columns"):
        FEEDDecoder(DecodingProblem.from_matrices(np.eye(3), np.ones((1, 3)), np.full(3, 0.1)), device="gpu")
    ring = np.eye(40, dtype=np.uint8) + np.eye(40, k=1, dtype=np.uint8)
    ring[-1, 0] = 1  # its only stabilizer has all 40 mechanisms
    problem = DecodingProblem.from_matrices(ring[:-1], ring[:1] * 0, np.full(40, 0.01), dem_stabilizers=np.ones((1, 40)))
    with pytest.raises(ValueError, match="use 'cpu'.*32 mechanisms"):
        FEEDDecoder(problem, device="gpu")


def test_no_error_has_the_syndrome():
    """The same ValueError as on the CPU, and the next shots are decoded as before."""
    needs_gpu()
    checks = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1]])  # the sum of all vanishes
    problem = DecodingProblem.from_matrices(checks, [[1, 0, 0, 0]], np.full(4, 0.1))
    for device in ("cpu", "gpu"):
        decoder = FEEDDecoder(problem, device=device)
        for _ in range(2):
            for wrong in ([1, 0, 0, 0], [1, 1, 1, 0]):
                with pytest.raises(ValueError, match="no error has this syndrome"):
                    decoder.decode(wrong)
                with pytest.raises(ValueError, match="no error has this syndrome"):
                    decoder.decode_batch([wrong, [0, 0, 0, 0], [1, 1, 0, 0]])
            np.testing.assert_array_equal(decoder.decode([1, 1, 0, 0]), [0, 1, 0, 0])


def test_no_memory(monkeypatch):
    needs_gpu()
    from feed.gpu import ensemble

    problem = Case("bb72", 0.004).problem()
    decoder = FEEDDecoder(problem, device="gpu")

    def fails(*args, **kwargs):
        raise MemoryError("17 GB")

    monkeypatch.setattr(ensemble, "make_ensemble", fails)
    with pytest.raises(MemoryError, match="CUPY_GPU_MEMORY_LIMIT.*17 GB"):
        FEEDDecoder(problem, device="gpu")
    monkeypatch.setattr(decoder._native._decoder, "decode", fails)
    with pytest.raises(MemoryError, match="too little memory"):
        decoder.decode_batch(np.zeros((2, problem.num_checks)))


def test_decoders_in_turns():
    """Two decoders on the GPU and one on the CPU in a process, for single shots and batches: none changes another."""
    needs_gpu()
    cases = Case("bb72", 0.005), Case("surface5", 0.01)
    syndromes = [sample_block(case, 81_003, 60)[0] for case in cases]
    alone = [FEEDDecoder(case.problem(), device="gpu").decode_batch(x) for case, x in zip(cases, syndromes, strict=True)]
    decoders = [FEEDDecoder(case.problem(), device="gpu") for case in cases]
    cpu = FEEDDecoder(cases[0].problem())
    native = cpu.decode_batch(syndromes[0])
    for s in range(60):
        for decoder, some, expected in zip(decoders, syndromes, alone, strict=True):
            np.testing.assert_array_equal(decoder.decode(some[s]), expected[s])
        np.testing.assert_array_equal(cpu.decode(syndromes[0][s]), native[s])
        if s % 20 == 0:
            for decoder, some, expected in zip(decoders, syndromes, alone, strict=True):
                np.testing.assert_array_equal(decoder.decode_batch(some), expected)


def test_several_threads():
    """Decoders made in one thread and called from others, two threads to a decoder."""
    needs_gpu()
    cases = Case("bb72", 0.005), Case("surface5", 0.01)
    decoders = [FEEDDecoder(case.problem(), device="gpu") for case in cases]
    syndromes = [sample_block(case, 81_004, 100)[0] for case in cases]
    expected = [decoder.decode_batch(x) for decoder, x in zip(decoders, syndromes, strict=True)]

    def work(k):
        decoder, some = decoders[k % 2], syndromes[k % 2]
        for _ in range(3):
            np.testing.assert_array_equal(decoder.decode_batch(some), expected[k % 2])
            np.testing.assert_array_equal([decoder.decode(s) for s in some[:30]], expected[k % 2][:30])

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(work, range(4)))
