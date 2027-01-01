# FEED

[![arXiv](https://img.shields.io/badge/arXiv-2612.35012-b31b1b.svg)](https://arxiv.org/abs/2612.35012 "FEED")
[![arXiv](https://img.shields.io/badge/arXiv-2612.50799-b31b1b.svg)](https://arxiv.org/abs/2612.50799 "AtomLossFEED: decoding atom loss")

**The free energy estimator for decoding (FEED), for quantum error correction.** Different sets of faults can explain the same detector syndrome and flip different logical observables. FEED takes such candidates from another decoder, estimates the free energy of each logical class, and chooses the class with the lowest. The package has FEED, three candidate generators (perturbed BP, Relay-BP and a hybrid with OSD), and versions for CPU and GPU.

It accompanies the paper *FEED: free energy estimator for decoding qLDPC codes under circuit-level noise*, whose results are from version 0.1.0. At the points of the paper, versions since 0.2.0 are 5 to 13 times faster and about as accurate or more accurate ([comparison and changes](docs/changes-0.2.0.md)). New in version 0.3.0 is `feed.atom_loss`, which [decodes atom loss](#decode-atom-loss).

## Quick start

```sh
python -m pip install "feed-qec[stim]"
```

This needs Python 3.10 or later on Linux or macOS. The package is called `feed-qec` and imported as `feed`.

```python
import stim
from feed import FEEDDecoder

dem = stim.DetectorErrorModel("""
    error(0.03) D0 L1
    error(0.04) D1
    error(0.10) D0 D1 L0
""")
decoder = FEEDDecoder.from_dem(dem)  # build it once, use it for all shots
syndrome = [1, 0]

error = decoder.decode(syndrome)               # the whole error: one bit per mechanism
flips = decoder.predict_observables(syndrome)  # only which logical observables it flips
```

Many shots at once, one per row:

```python
syndromes, actual_flips, _ = dem.compile_sampler(seed=1).sample(1000)
decoder = FEEDDecoder.from_dem(dem, threads=4)

errors = decoder.decode_batch(syndromes)               # shape (shots, mechanisms)
flips = decoder.predict_observables_batch(syndromes)   # shape (shots, observables)
print("logical failures:", (flips != actual_flips).any(axis=1).sum())
```

## Decode

| You want | One shot | Many shots |
|---|---|---|
| The whole error (the correction) | `decode(syndrome)` | `decode_batch(syndromes)` |
| Only the logical observables that it flips | `predict_observables(syndrome)` | `predict_observables_batch(syndromes)` |
| The error, all candidates and free energies | `decode_detailed(syndrome)` | |

- **Bit k of an error** is mechanism k of `problem = decoder.problem`, where equal mechanisms of the DEM are merged and reordered: column k of `problem.checks` and `problem.observables`, with probability `problem.priors[k]`. The error always has the given syndrome: `problem.syndrome_of(error)` equals `syndrome`.
- **`threads=N`** uses N threads of the CPU, 1 by default: all of them in a batch, up to four for a single shot. The results do not depend on it.
- **Matrices instead of a DEM:** `problem = DecodingProblem.from_matrices(checks, observables, priors).with_dem_stabilizers()`, then `FEEDDecoder(problem)`. The second step finds the DEM stabilizers, small sets of mechanisms that flip no check and no observable. `from_dem` does it by itself.

## Choose a candidate generator

| `generator=` | Decoder in the paper | Where a BP run starts | OSD |
|---|---|---|---|
| `"perturbed_bp"` (default) | Perturbed BP-FEED | The channel, with random factors on the log-likelihood ratios | Every failed run |
| `"hybrid"` | Hybrid-FEED | The posterior of an earlier run, with random memory strengths | Every failed run |
| `"relay_bp"` | Relay BP-FEED | The same | Only if the first four runs of a shot all fail |

```python
problem = decoder.problem
hybrid = FEEDDecoder(problem, generator="hybrid")
```

`perturbed_bp` is the fastest on the CPU. On large codes, `hybrid` can have fewer failures and takes about 30 % more time. [The candidate generators](docs/generators.md) has the numbers, how a shot is decoded, and the settings.

## Use FEED after another decoder

FEED can also take its candidates from a decoder of yours. Give it several errors with the same syndrome, one per row:

```python
from feed import FreeEnergyEstimator

estimator = FreeEnergyEstimator(problem)
candidates = [[1, 0, 0], [0, 1, 1]]  # from your decoder, for this syndrome
result = estimator.estimate(candidates, syndrome=syndrome)

error = result.correction               # the whole error
flips = problem.observables_of(error)   # which logical observables it flips
```

- **Run your decoder on `problem.checks` and `problem.priors`,** so that the columns of its errors are those of `problem`.
- **Give more than one candidate.** FEED chooses among the logical classes of the candidates and of their recombinations. A single candidate keeps its class.
- **To use `decode` and `decode_batch` with your decoder,** write a class with the attribute `problem` and a method `generate(syndrome)` that returns a `CandidatePool`, and pass an instance of it as `generator=`.

Both ways run on the CPU only.

## Decode on a GPU

```sh
python -m pip install "feed-qec[gpu]"
```

```python
decoder = FEEDDecoder(problem, device="gpu")
error = decoder.decode(syndrome)                       # one shot, with low latency
errors = decoder.decode_batch(syndromes)               # give it many thousand shots at once
flips = decoder.predict_observables_batch(syndromes)   # faster, if you need no errors
```

This needs Linux and an NVIDIA GPU. **So far it has been tested on one GPU only, an RTX 4090 D.** There, large batches are 3 to 9 times faster than on 16 cores of the CPU. A few shots get another correction than on the CPU, but the two fail equally often. The first decoder for a problem takes from 20 s to some minutes to compile its kernels. See [the GPU decoder](docs/gpu.md) for limits and times.

## Decode atom loss

In neutral-atom quantum computers, atoms can be lost during the circuit, and a loss is noticed only when the atom is read out. `feed.atom_loss` decodes such shots without knowing the loss times: `AtomLossFEED` sums over them.

```python
from feed.atom_loss import AtomLossFEED, CSSLossSimulator, build_mid_swap_memory

circuit = build_mid_swap_memory(distance=5, rounds=15, p=0.008, loss_share=0.5)  # surface code
shots = CSSLossSimulator(circuit).sample(1000, seed=1)

decoder = AtomLossFEED.from_circuit(circuit, threads=4)
result = decoder.decode_batch(shots.detectors, shots.loss_flags, shots.aux_detectors)
print("logical failures:", (result.observables != shots.observables).any(axis=1).sum())
```

It also takes CSS memory circuits of your own with Pauli errors and loss, and candidates from a decoder of yours. [Decoding atom loss](docs/atom_loss.md) has the steps, the settings and the limits.

## How FEED decides

FEED lowers each candidate by a greedy descent that flips DEM stabilizers, recombines the candidates, and estimates the free energy of each competing class: the energy of its saddle point, the lowest configuration found, minus a local entropy that sums over the low-lying configurations around it. So a class with several low-energy configurations can win even if another class has the cheapest single one.

```python
result = hybrid.decode_detailed(syndrome)
for c in result.estimate.classes:  # empty if the energies alone decide
    print(c.logical_class, c.saddle_energy, c.local_entropy, c.local_free_energy)
```

Bit k of `logical_class` is observable k. [From the paper to FEED](docs/physics.md) has a worked example, the units, and where the symbols of the paper are in the code.

## Citation

M. He, Y. Gu and C. Xu, *FEED: free energy estimator for decoding qLDPC codes under circuit-level noise*, [arXiv:2612.35012](https://arxiv.org/abs/2612.35012) (2026).

The data and scripts of the paper are on Zenodo: https://doi.org/10.5281/zenodo.25441305.

For `feed.atom_loss`, please also cite M. He, Y. Gu and C. Xu, *AtomLossFEED: decoding delayed erasures with an effective energy*, [arXiv:2612.50799](https://arxiv.org/abs/2612.50799) (2026). Its data and scripts are at https://doi.org/10.5281/zenodo.25834416.

[MIT license](LICENSE) · [Example with all three generators](examples/candidate_generators.py) · [Development notes](docs/development.md)
