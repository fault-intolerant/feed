"""frozen_defaults.json is a snapshot of the default settings."""

import json
from dataclasses import asdict
from importlib.resources import files
from unittest.mock import Mock

import pytest
import stim

import feed
from feed import FEEDDecoder, RelayBPConfig, _core
from feed.config import SearchSettings, restart_runs

FROZEN = json.loads(files("feed").joinpath("frozen_defaults.json").read_text(encoding="utf8"))


@pytest.mark.parametrize("name", [None, *FROZEN["generators"]])
def test_frozen_decoder_defaults(name, capacity_problem):
    kwargs = {} if name is None else {"generator": name}
    expected = FROZEN["generators"][name or FROZEN["default_generator"]]
    dem = stim.DetectorErrorModel("error(0.1) D0 L0")
    for d in (FEEDDecoder(capacity_problem, **kwargs), FEEDDecoder.from_dem(dem, **kwargs)):
        assert d.preset == FROZEN["preset"]
        assert asdict(d.config) == FROZEN["free_energy"]
        config = json.loads(json.dumps(asdict(d.generator.config)))
        # The snapshot lists the settings that later became fields of the configuration apart.
        for key in ("max_runs", "votes"):
            if key in config:
                assert config.pop(key) == FROZEN["fixed_settings"]["perturbed_bp"][key]
        if "shortlist" in config:
            assert config.pop("shortlist") == FROZEN["fixed_settings"]["osd2"]["shortlist"]
        assert config == next(iter(expected.values()))
    # New options are opt-in; the defaults stay those of the snapshot.
    assert FROZEN["version"] == "0.1.0"
    assert tuple(map(int, feed.__version__.split("."))) >= (0, 1, 0)
    assert FROZEN["status"] == "frozen"


def test_frozen_native_budgets(monkeypatch, capacity_problem):
    # Check the values handed to the kernel, including options outside the dataclasses.
    settings = []
    original = SearchSettings.to_core

    def record(self):
        settings.append(self)
        return original(self)

    monkeypatch.setattr(SearchSettings, "to_core", record)
    constructor = Mock(wraps=_core.PerturbedBP)
    monkeypatch.setattr(_core, "PerturbedBP", constructor)
    FEEDDecoder(capacity_problem)
    FEEDDecoder(capacity_problem, generator="hybrid")
    fixed = FROZEN["fixed_settings"]
    assert settings == [SearchSettings(**fixed["osd2"])] * 2
    spec = fixed["perturbed_bp"]
    args, kw = constructor.call_args
    assert len(args[2]) == spec["max_runs"]
    assert args[3:5] == (spec["votes"], FROZEN["workers"])
    assert kw["unanimous_stop"] == spec["unanimous_stop"]
    assert kw["unanimous_require_repeat"] == spec["require_repeated_minimum"]
    first, *others = restart_runs(spec["max_runs"])
    assert (first.scaling, first.max_iterations) == (spec["initial_scaling"], 25)
    cycle = spec["restart_scaling_and_weight_noise"]
    for i, run in enumerate(others):
        assert [run.scaling, run.weight_noise] == cycle[i % len(cycle)]
        assert run.seed == spec["restart_seed"] + i
        assert run.max_iterations == 15


def test_custom_relay_targets_remain_available():
    assert RelayBPConfig(competitive_nconv=None).competitive_nconv is None
    assert RelayBPConfig(stop_nconv=10).competitive_nconv is None
    assert RelayBPConfig(backend="upstream").competitive_nconv is None
    assert RelayBPConfig.upstream_reference().competitive_nconv is None
    assert RelayBPConfig.reliability().competitive_nconv is None
    assert RelayBPConfig.projected().competitive_nconv == 10
