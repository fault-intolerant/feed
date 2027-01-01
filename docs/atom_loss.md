# Decoding atom loss

`feed.atom_loss` decodes CSS codes on neutral atoms that can be lost during the circuit. A loss is noticed only when the atom is read out. So the decoder knows which atoms were lost, but not when, and every gate on an atom after its loss did nothing. For each configuration of faults, `AtomLossFEED` sums over all possible loss times. This gives an effective energy, and with it the class of lowest free energy is found as in FEED. A class is the set of all configurations with the measured syndrome that flip the same logical observables.

It accompanies the paper *AtomLossFEED: decoding delayed erasures with an effective energy* by M. He, Y. Gu and C. Xu, [arXiv:2612.50799](https://arxiv.org/abs/2612.50799) (2026). The data of the paper are on Zenodo: https://doi.org/10.5281/zenodo.25834416.

## Quick start

```python
from feed.atom_loss import (
    AtomLossFEED, CSSLossSimulator, ScheduledCode, UniformNoise, build_refreshed_memory,
)
from feed.codes import BIVARIATE_BICYCLE_CODES

code = ScheduledCode.from_bb(BIVARIATE_BICYCLE_CODES["[[144,12,12]]"])
circuit = build_refreshed_memory(code, 12, UniformNoise(0.006), basis="Z", period=4)

decoder = AtomLossFEED.from_circuit(circuit, threads=8)
shots = CSSLossSimulator(circuit).sample(2000, seed=1, threads=8)
result = decoder.decode_batch(shots.detectors, shots.loss_flags, shots.aux_detectors)

print((result.observables != shots.observables).any(axis=1).sum(), "logical errors")
```

This is a Z memory of the gross code over 12 rounds at p = 0.6%, with loss and Pauli errors in equal parts. Every fourth round moves the state to new atoms.

- **`threads=N`** decodes N shots at once, or uses N threads for a single shot. The results do not depend on it.
- **`loss_flags`** has one bit for every readout of an atom: 1 if the atom was missing.
- **Two sectors.** The X and the Z checks of a CSS code have separate detectors, and each of the two halves is called a sector. `detectors` are those of the first sector, which has the logical observables, here the Z checks. `aux_detectors` are those of the second one. The decoder needs both, because the two share the loss times.
- **`result`** has the `observables` that the best class of every shot flips. `labels` has the classes that were found, the best one first (bit k is observable k), and `scores` has ln of the probability of each relative to the best one. A score of -inf means that no other class was found, not that none is possible.

## Your own circuit

A circuit is a list of instructions with the names of Stim, and with `LOSS1` and `LOSS2` for losses of single atoms and of the pairs of a gate:

```python
from feed.atom_loss import LossCircuit

circuit = LossCircuit()                          # an outline, not a complete circuit
circuit.append("R", [0, 1])
circuit.append("LOSS1", [0, 1], 0.01)
...
measurements = circuit.append("M", [1], 0.001, flag_loss=True)  # also says if the atom is there
circuit.append("DETECTOR", measurements)
```

- **The only gate is `CX`,** with `R`, `RX`, `M` and `MX`. The docstring of `Instruction` lists all instructions and their arguments.
- **Detectors** are given by the numbers that `append` returned, not by `rec[-1]`. `DETECTOR` is for the first sector, `circuit.append_aux_detector(measurements)` for the second one.
- **With both sectors, the circuit must be a memory.** Its last `M` or `MX` reads all data atoms together, and the observables are independent logical operators of this readout.
- **An atom that can be lost** needs a readout with `flag_loss=True`, and then a reset before it is used again, which puts a new atom in its place. Otherwise the decoder refuses the circuit.
- `ScheduledCode.from_matrices(hx, hz)` makes the layers of gates for any CSS code, and `build_refreshed_memory` a memory circuit from them. `feed.atom_loss.codes` has surface, toric, color, hypergraph product and lifted product codes.
- **The result of a lost atom** is recorded as 0 (`lost_results="zero"`). A random bit in its place hides what the other results tell and gives more logical errors.
- **Wrong loss flags:** set `false_positive` and `false_negative` of the circuit, the probabilities of a flag for an atom that is there and of no flag for a lost one. Then an atom without a flag can be lost too, and the decoder includes this.

## Repeated searches

The BP runs of a search have random factors, so another search can find a class that the first one missed. With `repeats`, the decoder searches several times. For the `circuit` of the [quick start](#quick-start):

```python
from feed.atom_loss import SearchConfig

decoder = AtomLossFEED.from_circuit(circuit, SearchConfig(repeats=16), threads=8)
```

An easy shot is decoded as before. Every other one is searched 16 times from the start, each time with other random factors. A class gets the largest weight that a search found for it, and the class with the largest one wins.

Use it on large codes at high loss, where one search often misses the right class. On smaller codes one search is mostly enough. Logical errors, each row on the same shots:

| Code | p | Shots | `repeats=1` | `repeats=4` | `repeats=16` |
|---|---|---|---|---|---|
| [[288,12,18]] | 0.9% | 1,500 | 20 | 9 | 7 |
| Gross code | 0.6% | 20,000 | 20 | | 20 |
| Surface code, d = 5 | 0.8% | 20,000 | 507 | | 506 |
| Color code, d = 5 | 0.6% | 20,000 | 1,263 | | 1,271 |

All are Z memories with loss and Pauli errors in equal parts. The surface code is `build_mid_swap_memory(5, 15, p, 0.5)`, with 15 rounds. The others are `build_refreshed_memory(code, 12, UniformNoise(p), basis="Z", period=4)`, with 12 rounds and new atoms every fourth round. The step from 9 to 7 errors is too small to tell 16 repeats from 4.

- **Time and memory.** A shot that is not easy takes about `repeats` times as long. Memory grows too, by about 14 MB for each further search on the [[288,12,18]] circuit.
- **Small leads are less exact.** Every search sums over other connected changes, so the same class can get slightly different weights. Typically these differ by less than 0.01, in rare shots by up to about 1. This matters only if the best two classes are that close.
- **Seeds.** Repeat r has the factors of the seed `candidates.seed + r`. So with `repeats` above 1, decoders with neighbouring seeds are not independent.

## Candidates from another decoder

`decode_candidates` leaves out the search. It decodes one shot, and starts from the configurations that you give it. This example goes on with the `decoder` and the `shots` of the [quick start](#quick-start):

```python
import numpy as np
from feed import FEEDDecoder

flags = shots.loss_flags[0]                      # the first shot
syndromes = shots.detectors[0], shots.aux_detectors[0]

first = decoder.problems[0]                      # checks and priors of the first sector
priors = np.split(decoder.averaged_priors(flags), [first.num_mechanisms])  # of both sectors

errors = []                                      # here FEED takes the place of your decoder
for problem, p, syndrome in zip(decoder.problems, priors, syndromes):
    found = FEEDDecoder(problem.with_priors(p)).decode_detailed(syndrome)
    errors.append([found.correction, *found.candidates.dense(problem.num_mechanisms)])

candidates = [np.concatenate((e, f)) for e in errors[0] for f in errors[1]]
result = decoder.decode_candidates(flags, candidates, syndrome=np.concatenate(syndromes))
```

- **A candidate** is one row of bits over the faults of both sectors, those of `decoder.problems[0]` in front. All candidates must have the syndrome of the shot. This is checked only if you pass `syndrome=`.
- **Use `averaged_priors(flags)`,** the probabilities of the faults averaged over the loss times. The priors of the problems know nothing about the lost atoms of this shot, and a decoder that uses them can find poor candidates.
- **Give candidates of several classes.** Every candidate goes down to a local minimum of the effective energy, and the lowest minima take over parts of the others. A class that none of them leads to is missing in the result.
- **Do not expect the accuracy of `decode_batch`.** It searches the two sectors by turns, each with what it knows about the other one, and near the lowest minima again. One search in each sector, as here, was about as good on surface and color codes with d = 3 and 5, but on the [[72,12,6]] code (6 rounds, p = 0.8%) it made 34 errors in 200 shots, where `decode_batch` made 19.

## How it decides

Algorithm 1 of the paper starts from given candidates. The first four steps below find them, and the paper describes these only briefly.

| Step | What happens | Code in `cpp/atom_loss/` |
|---|---|---|
| Averaged DEM | Belief propagation (BP) over the faults and the loss times gives every fault one probability, from the syndrome and the loss flags of this shot | `joint_inference` |
| Candidates | Perturbed BP with OSD, the default generator of FEED, on this DEM: 8 runs for each search | `proposer` |
| Easy shots | If the averaged DEM clearly favors one class after one or two searches in the first sector, it is returned at once. Then `result.checks` is 0, and the scores are those of the averaged DEM | `joint_search` |
| Search in both sectors | The other shots get sweeps. A sweep holds the best configurations of one sector fixed and searches the other one, and then the other way around. Further searches start near the lowest minima of the effective energy | `joint_search` |
| Descent | Every candidate goes down to a local minimum by flips of DEM stabilizers, sets of at most four faults that flip no detector and no observable. Only the messages of BP near a flip are computed again | `joint_valleys`, `loss_times` |
| Recombination | The lowest minima take over those parts of the other minima that lower their energy | `recombine` in `joint_search` |
| Entropy | For each class the sum over the connected changes of its lowest minimum and their combinations. A connected change keeps the syndrome and the class, and its faults are linked, mostly by common detectors | `sum_up` in `joint_search`, `connected_parts` |
| Decision | The class of lowest free energy | `joint_search` |

Every sweep repeats the steps from the search on. The search ends after a sweep that found no lower energy, if one class then leads clearly or no new configuration is left to hold fixed. With `repeats`, all steps from the first one on are repeated, and the decision takes the largest weight of each class.

## Settings

All codes and noise models of the paper use the same settings, the defaults of `SearchConfig`. They were chosen on five codes together: the gross code, two other bivariate bicycle codes, a color code and a surface code. To change one, use `AtomLossFEED.from_circuit(circuit, SearchConfig(sweeps=8))`. Energies are -ln of a probability, that is, in units of the effective temperature of the paper, so 18 is a factor of about 7 × 10⁷.

| Setting | Default | Meaning |
|---|---|---|
| `candidates` | 8 runs, never fewer | The BP runs with OSD of one search, an `EnsembleConfig` of FEED |
| `iterations` | 4 | Iterations of the BP for the averaged DEM in each of the first searches. In the sweeps it is one |
| `block_size` | 6 | The most checks that this BP treats together, with an exact sum, where a lost atom joins them. At most 8 |
| `first_searches` | 2 | The most searches for an easy shot |
| `lead` | 18 | The lead of the best class that ends the search. Less is enough after more searches, and more is needed if the BP runs favor different classes |
| `sweeps` | 16 | The most sweeps over both sectors |
| `beam` | 6 | Configurations of each sector that a sweep holds fixed, and minima near which it searches |
| `free_words` | 4 | Configurations of the second sector that the first sweep adds, from a search without the first one |
| `window` | 36 | Configurations and classes further above the best one are dropped |
| `repeats` | 1 | How often a shot that is not easy is searched ([repeated searches](#repeated-searches)) |

Two limits are fixed in the code. The entropy takes only connected changes that raise the energy by less than 6.5. Larger ones are built from smaller ones, for at most 500 changes in each search of a shot. If `result.sums` is 500, some can be missing.

## Approximations

1. **Every lost atom has random flips of its own,** although two lost atoms can share one.
2. **Pauli errors of an atom after its loss stay in the DEM.** With known loss times, this and the first one together change the logical error rate of the gross code at p = 0.6% by +1.9% (95% interval −0.3 to +4.2).
3. **The sum over the loss times is made by belief propagation.** Two lost atoms are linked if one gate can lose both, or if both can make the same fault random. The sum is exact if these links form no loops.
4. **A Pauli error that flips detectors in both sectors, such as Y, is split into a fault in each.** If a configuration has both faults, the decoder includes that one error can cause them together. It does not include that two such errors can cancel in one sector.
5. **Changes of a configuration count as independent** in the entropy, unless they share a detector or one Pauli error can cause a fault of each. This neglects that a lost atom can link them.
6. **Easy shots are not searched further.** This raises the logical error rate of the gross code at p = 0.6% by about 5%.

## Noise models of the paper

Both have loss and Pauli errors in equal parts.

| | Gross code | Surface code |
|---|---|---|
| Circuit | `build_refreshed_memory(code, 12, UniformNoise(p), basis=..., period=4)` | `build_mid_swap_memory(d, 3 * d, p, 0.5)` |
| From | [arXiv:2612.30843](https://arxiv.org/abs/2612.30843) | [arXiv:2612.40386](https://arxiv.org/abs/2612.40386) |
| Memory | Z and X | Z |
| New data atoms | Every fourth round, by teleportation | In every round most check atoms change places with a data atom |
| Loss flags | Exact | Wrong with probability p/4, in both directions |
| Result of a lost atom | 0 | Random |

The table of the circuits and noise models in the paper has all rates. The docstrings of `feed.atom_loss.memory` and `feed.atom_loss.mid_swap` have the details, for example which noise the partner of a missing atom keeps.

## On a GPU

```python
decoder = AtomLossFEED.from_circuit(circuit, threads=64, device="gpu")
```

The GPU makes the BP runs, OSD and a first descent of the candidates that leaves out the loss times. All that knows about the loss times stays on the CPU. Most threads wait for the GPU, so use more of them than the CPU has cores: about 64 for the gross code, 256 for small codes.

**It was tested on one GPU only,** an RTX 4090 D. For many shots of the gross code at p = 0.7% it was 2.5 times as fast as 16 cores of the CPU. It gains less on small codes, and nothing on the surface code circuit above. An easy single shot takes longer than on the CPU. A few shots get another class than on the CPU, but the two fail equally often. It needs what [the GPU decoder of FEED](gpu.md) needs.

## Limits

- At most 32 logical observables.
- If the atoms are never replaced, the losses pile up, and a shot takes much longer.
- If loss flags can be wrong, every atom is part of the sum over the loss times, and a shot takes much longer too.
- The time varies. Most shots are easy, and a few take a hundred times as long as the median or more. On the gross code at p = 0.6% the mean is 8.2 ms on one thread of an AMD Ryzen 9 9950X (4,000 shots, compiled with gcc 14 as the packages for Linux), and most shots take less than half of that.
- Only memory experiments were tested. The results of the paper are for loss and Pauli errors in equal parts. There is no decoding in sliding windows.

## From the paper to the code

| Paper | Code |
|---|---|
| Effective energy, divided by the effective temperature | `AtomLossFEED.energies`, relative to the configuration without faults |
| Fault configuration | "Word" in the docstrings and in the C++ code |
| Free energy of a class, divided by the effective temperature | `-scores`, relative to the best class (except for easy shots) |
| Loss flags r, syndrome s | `loss_flags`; `detectors` and `aux_detectors` |
| DEM | `AtomLossFEED.problems`, one `DecodingProblem` per sector |
| Algorithm 1 on given candidates | `AtomLossFEED.decode_candidates` |
| Loss times | Loss sites: the instructions `LOSS1` and `LOSS2` at which an atom can leave |
