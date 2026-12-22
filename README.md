# FEED

**The free energy estimator for decoding (FEED), for quantum error correction.** FEED chooses a logical class among the candidates of another decoder by estimating the free energy of each class. This package contains FEED and three candidate generators: perturbed BP, Relay-BP, and a hybrid that runs OSD after short Relay-BP legs. Followed by FEED, they give the decoders perturbed BP-FEED (the default), Relay BP-FEED and Hybrid-FEED of the paper. A decoder predicts which logical observables flipped given a detector syndrome, and can also return a compatible fault configuration and the local free energies.

This package accompanies the paper *FEED: free energy estimator for decoding qLDPC codes under circuit-level noise*, whose comparison with other decoders uses version 0.1.0 with its default settings, apart from `votes_after_convergence=2` on the [[72,12,6]] code. The [paper-to-code map](docs/physics.md#paper-to-code-map) connects the two.

## Install

Use Python 3.10 or later and a C++20 compiler. In a fresh virtual environment, run

```sh
git clone https://github.com/fault-intolerant/feed.git
cd feed
python -m pip install ".[stim]"
python examples/candidate_generators.py
```

The distribution is named `feed-qec` and the Python module `feed`. For matrix input alone, `python -m pip install .` is enough and includes all three generators. The optional `relay` extra is only needed for the upstream reference implementation of Relay-BP.

## Decode one syndrome

```python
import numpy as np
import stim
from feed import FEEDDecoder

dem = stim.DetectorErrorModel("""
    error(0.03) D0 L1
    error(0.04) D1
    error(0.10) D0 D1 L0
""")
decoder = FEEDDecoder.from_dem(dem)
syndrome = [1, 0]
print(decoder.predict_observables(syndrome))  # One bit per logical observable.
correction = decoder.decode(syndrome)
np.testing.assert_array_equal(decoder.problem.syndrome_of(correction), syndrome)
```

Build the decoder once and reuse it across shots. A syndrome has one bit per detector. Choose the output that fits your experiment.

| Method | Return value |
|---|---|
| `predict_observables(syndrome)` | Predicted flips in observable index order. Compare these bits with the measured logical flips. |
| `decode(syndrome)` | One binary correction in **merged mechanism order**. Equivalent DEM mechanisms are merged and reordered. Use `decoder.problem` for the corresponding matrices. |
| `decode_batch(syndromes)` | One correction per row, with shape `(shots, num_mechanisms)`. |
| `decode_detailed(syndrome)` | Correction, observables, packed logical class, candidate pool and optional free energy estimate. Diagnostics cost extra. |

For matrix input use `DecodingProblem.from_matrices(checks, observables, priors, dem_stabilizers)` and pass the result to `FEEDDecoder(problem)`. Each row of `dem_stabilizers` is a DEM stabilizer, a set of mechanisms that flips no check and no observable. If you omit them, `problem.with_dem_stabilizers()` returns the problem with those of weight two to four. The decoder's `from_dem` constructor does this automatically. After equivalent mechanisms are merged there are none of weight two, so FEED uses those of weight three and four, as in the paper.

## Choose a candidate generator

Set `generator=` on either decoder constructor to one of these names, or to any object that follows the `CandidateGenerator` protocol (see [development notes](docs/development.md)). The [frozen default settings](src/feed/frozen_defaults.json) apply when you omit the configuration arguments. Explicit overrides remain available for experiments.

| Selector | Decoder in the paper | How it builds the pool | Default budget |
|---|---|---|---|
| `perturbed_bp` (default) | Perturbed BP-FEED | Serial BP with perturbed restart priors. OSD uses the signed sum of posterior LLRs within each unsuccessful run. | At most 25 iterations in the first run and 15 per restart, up to 32 runs |
| `relay_bp` | Relay BP-FEED | Relay-BP. Carry the posterior between legs and keep distinct converged configurations. | 5 convergences including repeats, extended to 10 if classes compete. At most 1 initial + 300 random legs |
| `hybrid` | Hybrid-FEED | A few short Relay-BP legs. Keep converged words and use the signed sum of posterior LLRs from each failed leg to order an OSD search with a combination sweep of order 60. | 4 legs of up to 10 iterations, at most 4 projections |

A Relay-BP pool that remains empty triggers channel-based OSD-1 by default. Check `result.candidates.fallback_used`. For a pure Relay-BP measurement, set `relay=RelayBPConfig(fallback="raise")` and count nonconvergence as a failure. [Relay-BP configuration and diagnostics](docs/relay.md) explain projections, stopping rules and the upstream reference.

### Use the default profiles

All three decoders use the original channel for energy and the same estimator, FEED. With the problem from the first example, construct them as follows.

```python
from feed import FEEDDecoder

problem = decoder.problem
perturbed = FEEDDecoder(problem)
relay = FEEDDecoder(problem, generator="relay_bp")
hybrid = FEEDDecoder(problem, generator="hybrid")
```

Settings are passed as `perturbed=PerturbedBPConfig(...)`, `relay=RelayBPConfig(...)` and `free_energy=FreeEnergyConfig(...)`, all available from `feed`.

The paper's $`R`$, $`M`$ and $`v`$ are `PerturbedBPConfig(max_runs=32, shortlist=12, votes=8)`, and $`\Delta`$ and $`E_{\mathrm{cut}}`$ are `FreeEnergyConfig(margin_gate=7.5, valley_cutoff=10.0)`. All energies in the code are in units of the paper's effective temperature $`T_{\mathrm{eff}}`$: the weight of a mechanism of probability $`p_j`$ is $`\ln[(1-p_j)/p_j]`$, the energy of a configuration is the sum of its weights, $`\mathcal{E}(e)/T_{\mathrm{eff}}`$, and the paper's $`\Delta=7.5\,T_{\mathrm{eff}}`$ is `margin_gate=7.5`. The [symbol table](docs/physics.md#symbols-and-settings) lists the others.

## How FEED decides

The candidates reproduce the same syndrome but can flip different logical observables. FEED lowers each of them by a greedy descent that flips DEM stabilizers, recombines them, and estimates the free energy of each competing class: the energy of its saddle point, the lowest configuration found, minus a local entropy that sums over the low-lying configurations around it. A class with several low-energy configurations can win even if another class has the cheapest single configuration. See the [worked example and paper-to-code map](docs/physics.md).

The default `preset="feed"` uses adaptive valley budgets. Perturbed BP stops once eight runs agree with the cheapest candidate so far on its class, and also after six runs if all agree and the lowest energy has occurred at least twice. `preset="fixed"` disables this early vote and uses fixed valley budgets. A converged perturbed BP run returns directly under either preset. With `votes_after_convergence=V`, no converged run returns: OSD also runs on its posterior, its BP decision joins the candidates after the greedy descent, and it votes like any other run. If the first run converges, the runs stop once the best class has V votes instead of v (eight by default). The paper uses V = 2 on the [[72,12,6]] code; this option is off by default.

```python
result = hybrid.decode_detailed(syndrome)
print(result.logical_class, len(result.candidates), result.candidates.fallback_used)
if result.estimate is not None:
    for c in result.estimate.classes:
        print(c.logical_class, c.saddle_energy, c.local_entropy, c.local_free_energy)
```

A direct BP return has `estimate=None`. An energy-only decision can have an estimate with `local_free_energy=None`. Bit k of `logical_class` encodes observable k.

## Citation

If you use FEED, please cite

M. He, Y. Gu and C. Xu, *FEED: free energy estimator for decoding qLDPC codes under circuit-level noise*, [arXiv:2612.35012](https://arxiv.org/abs/2612.35012) (2026).

The data and scripts behind the paper's figures and tables are on Zenodo: https://doi.org/10.5281/zenodo.25441305.

## License

FEED is distributed under the [MIT license](LICENSE).

[Compare all three generators](examples/candidate_generators.py) · [Development notes](docs/development.md) · [Frozen default settings](src/feed/frozen_defaults.json)
