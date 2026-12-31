"""The default settings. A change here changes the corrections of everybody who sets nothing."""

from dataclasses import asdict

import stim

import feed
from feed import EnsembleConfig, FEEDDecoder, FreeEnergyConfig

FREE_ENERGY = {
    "recombination_passes": 2,
    "recombination_parents": 36,
    "margin_gate": 7.5,
    "valley_cutoff": 10.0,
    "valley_expand_window": 4.2,
    "valley_collect_window": 6.5,
    "valley_max_expansions": 96,
    "valley_max_states": 4096,
    "beta": 1.0,
    "valley_min": False,
    "lone_class_energy_limit": 36.0,
    "valley_max_seeds": 16,
    "adaptive_valleys": True,
    "adaptive_gap": 5.3,
    "recombination_classes": 36,
}
PERTURBED_BP = {
    "max_runs": 256,
    "scaling": 0.9,
    "max_iterations": 100,
    "patience": 8,
    "long_patience": None,
    "scatter": 0.15,
    "noise": 0.15,
    "early_noise": 0.35,
    "gamma_interval": None,
    "gamma0": 0.0,
    "chains": 0,
    "search_every": 1,
    "search_after": 0,
    "votes": 8,
    "agree_votes": 5,
    "lone_votes": 4,
    "gap": 10.0,
    "votes_after_convergence": None,
    "idle_runs": 64,
    "pair_ratio": 0.35,
    "single_ratio": 3.0,
    "shortlist": 12,
    "seed": 0,
}
HYBRID = PERTURBED_BP | {"noise": 0.0, "gamma_interval": (-0.2, 0.2), "chains": 4}
GENERATORS = {
    "perturbed_bp": PERTURBED_BP,
    "hybrid": HYBRID,
    "relay_bp": HYBRID | {"search_after": 4},
}


def test_default_settings():
    assert feed.__version__ == "0.3.0"
    assert asdict(FreeEnergyConfig()) == FREE_ENERGY
    assert asdict(EnsembleConfig()) == PERTURBED_BP
    for name, settings in GENERATORS.items():
        assert asdict(EnsembleConfig.of(name)) == settings


def test_the_decoder_uses_them(random_problem):
    dem = stim.DetectorErrorModel("error(0.1) D0 L0")
    for name in (None, *GENERATORS):
        options = {} if name is None else {"generator": name}
        for decoder in (
            FEEDDecoder(random_problem, **options),
            FEEDDecoder.from_dem(dem, **options),
        ):
            assert asdict(decoder.config) == FREE_ENERGY
            assert asdict(decoder.generator.config) == GENERATORS[name or "perturbed_bp"]
