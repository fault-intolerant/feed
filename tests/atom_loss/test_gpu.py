"""The decoder with device="gpu". Without a GPU, the ensemble on the CPU takes the place of the
kernels."""

import gc
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from feed import FreeEnergyConfig, _core
from feed.atom_loss import AtomLossFEED, CSSLossSimulator, SearchConfig
from feed.atom_loss.codes import color_code, rotated_surface
from feed.atom_loss.gpu import server
from feed.atom_loss.memory import ScheduledCode, UniformNoise, build_refreshed_memory
from feed.atom_loss.mid_swap import build_mid_swap_memory
from feed.codes import BIVARIATE_BICYCLE_CODES


class CpuRuns:
    """What GpuCandidates does, by feed._core.Ensemble, with the factors of the native decoder."""

    most = 5

    def __init__(self, problem, config, factors):
        self.config = config
        self.native = _core.Ensemble(
            problem.to_core(),
            *(config.to_core(problem)[0], FreeEnergyConfig().to_core(), config.to_core(problem)[1]),
            factors,
            None,
            np.full(len(factors), config.scaling, np.float32),
        )

    def run(self, syndromes, weights, first_run):
        found = [
            self.native.candidates(
                syndromes[i : i + 1], weights[i : i + 1], int(first), max_runs=self.config.max_runs
            )[0]
            for i, first in enumerate(first_run)
        ]
        words = [np.asarray(w.support, np.int32) for x in found for w in x.words]
        classes = [c for x in found for c in x.classes]
        length = np.array([len(w) for w in words], np.int32)
        return SimpleNamespace(
            start=np.cumsum([0, *(len(x.words) for x in found)]),
            offset=np.cumsum(length) - length,
            length=length,
            columns=np.concatenate([np.zeros(0, np.int32), *words]),
            class_start=np.cumsum([0, *(len(x.classes) for x in found)]),
            label=np.array([c[0] for c in classes], np.uint64),
            votes=np.array([c[1] for c in classes], np.int64),
        )


def bb72():
    return ScheduledCode.from_bb(BIVARIATE_BICYCLE_CODES["[[72,12,6]]"])


CASES = {
    "color": lambda: build_refreshed_memory(
        color_code(5), 6, UniformNoise(0.006, 0.5), basis="X", period=3
    ),
    "surface, no refresh": lambda: build_refreshed_memory(
        rotated_surface(5), 5, UniformNoise(0.008, 0.5), basis="Z", period=None
    ),
    "bb72": lambda: build_refreshed_memory(
        bb72(), 8, UniformNoise(0.005, 0.5), basis="Z", period=4
    ),
    "mid-swap": lambda: build_mid_swap_memory(5, 8, 0.008, 0.5),
}


def samples(circuit, shots, seed=5):
    s = CSSLossSimulator(circuit).sample(shots, seed)
    return (s.detectors, s.loss_flags, s.aux_detectors), s.observables


@pytest.fixture
def stand_in(monkeypatch):
    """device="gpu" without a GPU."""

    def use(runs):
        monkeypatch.setattr(server, "serve_on_gpu", lambda *decoder: server.serve(*decoder, runs))

    return use


@pytest.mark.parametrize("name, repeats", [*((name, 1) for name in CASES), ("bb72", 3)])
def test_the_server_changes_nothing(name, repeats, stand_in):
    """The words come back complete and to the right search, however many threads ask."""
    circuit, settings = CASES[name](), SearchConfig(repeats=repeats)
    data, _ = samples(circuit, 60)
    expected = AtomLossFEED.from_circuit(circuit, settings, threads=2).decode_batch(*data)
    stand_in(CpuRuns)
    for threads, shots in (1, 60), (6, 60), (3, 1):
        decoder = AtomLossFEED.from_circuit(circuit, settings, threads=threads, device="gpu")
        for i in range(0, 60, shots):
            found = decoder.decode_batch(*(x[i : i + shots] for x in data))
            for field, value in vars(found).items():
                assert np.array_equal(value, getattr(expected, field)[i : i + shots]), field


def test_an_error_of_the_server_is_raised(stand_in):
    class Broken:
        most = 4

        def __init__(self, *_):
            pass

        def run(self, *_):
            raise MemoryError("the GPU is full")

    circuit = CASES["color"]()
    data, _ = samples(circuit, 40)
    stand_in(Broken)
    decoder = AtomLossFEED.from_circuit(circuit, threads=3, device="gpu")
    for _ in range(2):  # the decoder can still be used
        with pytest.raises(RuntimeError, match="MemoryError: the GPU is full"):
            decoder.decode_batch(*data)


def test_the_threads_end_with_the_decoder(stand_in):
    before = threading.active_count()
    stand_in(lambda *_: SimpleNamespace(most=4))
    decoder = AtomLossFEED.from_circuit(CASES["color"](), device="gpu")
    assert threading.active_count() == before + 2
    del decoder
    gc.collect()
    assert threading.active_count() == before


def needs_gpu():
    from feed.gpu.decoder import require_gpu

    try:
        require_gpu()
    except (ImportError, RuntimeError) as error:
        pytest.skip(str(error))


@pytest.mark.parametrize("name, repeats", [*((name, 1) for name in CASES), ("bb72", 4)])
def test_the_gpu_decides_like_the_cpu(name, repeats):
    """BP rounds in another way there, so a few shots differ. They do not depend on how many are
    decoded together."""
    needs_gpu()
    circuit, settings = CASES[name](), SearchConfig(repeats=repeats)
    data, observables = samples(circuit, 1500)
    cpu = AtomLossFEED.from_circuit(circuit, settings, threads=4).decode_batch(*data)
    decoder = AtomLossFEED.from_circuit(circuit, settings, threads=48, device="gpu")
    gpu = decoder.decode_batch(*data)
    wrong = [(x.observables != observables).any(axis=1) for x in (cpu, gpu)]
    assert (cpu.labels[:, 0] != gpu.labels[:, 0]).mean() < 0.02
    assert (
        abs(int(wrong[0].sum()) - int(wrong[1].sum()))
        <= 4 * max(1, (wrong[0] != wrong[1]).sum()) ** 0.5
    )
    few = AtomLossFEED.from_circuit(circuit, settings, device="gpu")
    few = few.decode_batch(*(x[:40] for x in data))
    for field in "labels", "scores", "checks", "sums":
        assert np.array_equal(getattr(few, field), getattr(gpu, field)[:40]), field


def test_without_a_gpu_the_message_is_clear(monkeypatch):
    from feed.gpu import decoder

    def missing():
        raise RuntimeError("device='gpu' finds no NVIDIA GPU")

    monkeypatch.setattr(decoder, "require_gpu", missing)
    with pytest.raises(RuntimeError, match="no NVIDIA GPU"):
        AtomLossFEED.from_circuit(CASES["color"](), device="gpu")


def test_the_device_is_checked():
    with pytest.raises(ValueError, match="device"):
        AtomLossFEED.from_circuit(CASES["color"](), device="tpu")
