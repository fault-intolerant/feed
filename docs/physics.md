# From the paper to FEED

## A class that wins by local entropy

Take three independent mechanisms and a single detector. Each mechanism flips that detector. Only the last two flip the logical observable. The DEM stabilizer `[0, 1, 1]` exchanges those two single-fault explanations while preserving the syndrome and logical class.

```python
import numpy as np
from feed import DecodingProblem, FreeEnergyEstimator

weights = np.array([1.0, 1.3, 1.3])
problem = DecodingProblem.from_matrices(
    checks=[[1, 1, 1]],
    observables=[[0, 1, 1]],
    priors=1 / (1 + np.exp(weights)),
    dem_stabilizers=[[0, 1, 1]],
)
estimator = FreeEnergyEstimator(problem)
result = estimator.estimate_supports([[0], [1], [2]], syndrome=[1])
assert result.logical_class == 1
np.testing.assert_allclose(result.local_free_energy, 1.3 - np.log(2), atol=1e-6)
```

The weights are the energies of the faults. Class 0 contributes one state of energy 1, class 1 two states of energy 1.3. The local free energy of class 1 is 1.3 − log 2 ≈ 0.607, below 1, so it wins although class 0 has the cheapest configuration.

To run FEED on candidates of your own, use `estimate_supports` for lists of mechanism indices, or `estimate` for a binary matrix with one configuration per row or a `CandidatePool`. All of them must have the same syndrome, which `syndrome=` checks against yours. Repeated candidates add no weight.

## Paper-to-code map

The code measures energies in units of the paper's effective temperature T_eff. The weight of mechanism j is w_j = log((1−p_j)/p_j) = 1/T_j, and the energy of a configuration is Σ_j w_j e_j = ℰ(e)/T_eff. E_ℓ, F_ℓ, Δ, E_cut and the energy windows have the same units, so the paper's Δ = 7.5 T_eff is `margin_gate=7.5`, and β = 1 means T = T_eff.

| Paper concept | Implementation |
|---|---|
| Detector matrix D, observable matrix O and probabilities p of the DEM | `checks`, `observables` and `priors` of `feed.DecodingProblem` |
| Configuration e and syndrome s = De | `problem.syndrome_of(e)` |
| Logical class ℓ = Oe | `problem.logical_class(e)` |
| Energy ℰ(e)/T_eff | `feed.energy(problem, e)` |
| DEM stabilizers, the elements of S_DEM = ker D ∩ ker O | `feed.find_dem_stabilizers`, `DecodingProblem.with_dem_stabilizers` and `DecodingProblem.dem_stabilizers`, all of low weight |
| Generators: perturbed BP, Relay-BP, hybrid | `feed.EnsembleConfig.perturbed_bp()`, `relay_bp()` and `hybrid()`, settings of one engine in `cpp/ensemble.cpp` |
| Greedy descent | `FreeEnergyEstimator.greedy_descent` and `cpp/greedy_descent.cpp` |
| Recombination (section "The FEED algorithm") | `FreeEnergyEstimator::recombine` in `cpp/free_energy.cpp` |
| FEED on given candidates (algorithm "FEED") | `feed.FreeEnergyEstimator.estimate` |
| Saddle point and its energy E_ℓ/T_eff | `ClassEstimate.saddle_support`, `ClassEstimate.saddle_energy` and the winner's `FreeEnergyEstimate.saddle_point` |
| Local entropy S_ℓ and local free energy F_ℓ/T_eff = E_ℓ/T_eff − S_ℓ | `ClassEstimate.local_entropy` and `ClassEstimate.local_free_energy` |
| Perturbed BP-FEED (algorithm "Perturbed BP-FEED") | `feed.FEEDDecoder(problem)`, a generator followed by FEED |
| Relay BP-FEED, Hybrid-FEED | `feed.FEEDDecoder(problem, generator="relay_bp")`, `generator="hybrid"` |

A valley in the paper is a local minimum with its surroundings, and a class can have several. The settings named `valley_*` act on the search of a whole class, the low-lying configurations V_ℓ.

## Symbols and settings

The paper's values are those of its appendix "Implementation of perturbed BP-FEED", for version 0.1.0, whose generators work differently.

| Symbol | Setting | Paper | Default |
|---|---|---|---|
| R, maximum number of runs | `EnsembleConfig.max_runs` | 32 | 256 |
| M, cheapest OSD candidates kept per search | `EnsembleConfig.shortlist` | 12 | 12 |
| v, votes that stop the runs | `EnsembleConfig.votes`, with `agree_votes` and `lone_votes` for clear cases | 8 | 8, 5 and 4 |
| Votes needed after a converged run | `EnsembleConfig.votes_after_convergence`, or the argument of `FEEDDecoder` | 2 for the [[72,12,6]] code. For the others a converged run returns directly | 8 with a light logical error, else 0 |
| Δ, energy lead that skips recombination and entropy | `FreeEnergyConfig.margin_gate` (0: off) | 7.5 | 7.5 |
| E_cut, classes whose saddle-point energy lies within it of the lowest are compared | `FreeEnergyConfig.valley_cutoff` (None: off) | 10 | 10 |
| Energy window of V_ℓ | `FreeEnergyConfig.valley_collect_window` | 6.5 | 6.5 |
| Recombination passes | `FreeEnergyConfig.recombination_passes` (0: off) | 2 | 2 |
| Classes that add a parent to the recombination, besides the 36 cheapest candidates | `FreeEnergyConfig.recombination_classes` (None: no limit) | no limit | 36 |

Pass them as `FEEDDecoder(problem, ensemble=EnsembleConfig(...), free_energy=FreeEnergyConfig(...))`.

## The search for the local entropy

FEED moves between configurations by flipping DEM stabilizers of weight three and four, as in the paper. The saddle point is the lowest configuration found in a class, which need not be the lowest that exists. The local entropy is S_ℓ = log Σ_e exp(−β(ℰ(e)−E_ℓ)/T_eff) over the distinct configurations visited within the energy window, and the local free energy is E_ℓ/T_eff − S_ℓ/β.

The search of a class starts from up to 16 seeds and expands the configurations up to 4.2 above the lowest (in units of T_eff, as all numbers here). It has three budgets: 24 expansions for every class; 96 for classes within 5.3 of the winner; and 192, with 8192 instead of 4096 configurations, for the top two if the leader changed or they are less than 1.5 apart. `adaptive_valleys=False` gives every class 96 expansions.

## Good to know

- If one candidate is left or the margin gate decides, no local entropy is computed and `local_free_energy` is None.
- Weights are rounded to multiples of 2⁻²⁰, so that sums do not depend on their order. Only `feed.energy` uses floating-point weights.
- With more than 64 observables the kernels tell classes apart by fingerprints of 64 bits. The logical classes in the results come from the observables themselves.
- `with_dem_stabilizers()` finds only the DEM stabilizers of weight four that split into two pairs of mechanisms sharing a check, and with several observables it can miss some of weight three. For the Z sectors of the [[72,12,6]], [[144,12,12]] and [[288,12,18]] codes nothing is missed. Use `coverage="complete"` for other codes.
