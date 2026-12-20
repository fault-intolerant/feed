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

Energies are in units of T_eff (see the paper-to-code map), so each weight is the energy of one fault. Class 0 contributes one visited state of energy 1. Class 1 contributes two of energy 1.3. At β = 1 its local free energy is 1.3 − log 2 ≈ 0.607, below 1. This comparison uses the states found inside the local window. It does not enumerate all configurations with this syndrome.

To run FEED on an external candidate pool, use `estimate_supports` for lists of zero-based mechanism indices or `estimate` for a dense binary matrix with one configuration per row. `estimate` also accepts a `CandidatePool`. The estimator checks that all inputs share a syndrome. Passing `syndrome=` additionally checks it against your target. Repeated candidates do not add statistical weight.

## Paper-to-code map

Names refer to *FEED: free energy estimator for decoding qLDPC codes under circuit-level noise*.

All energies in the code are in units of the paper's effective temperature T_eff. The weight of mechanism j is w_j = log((1−p_j)/p_j) = 1/T_j, and the code's energy of a configuration is Σ_j w_j e_j = ℰ(e)/T_eff. This is log(P(0)/P(e)) in nats, with 0 the configuration without faults. E_ℓ, F_ℓ, Δ, E_cut and the energy windows are given in the same units: the paper's Δ = 7.5 T_eff is `margin_gate=7.5`. The inverse temperature β is in units of 1/T_eff, so β = 1 means T = T_eff.

| Paper concept | Implementation |
|---|---|
| Detector matrix D, observable matrix O and probabilities p of the DEM | `checks`, `observables` and `priors` of `feed.DecodingProblem` |
| Configuration e and syndrome s = De | `problem.syndrome_of(e)` |
| Logical class ℓ = Oe | `problem.logical_class(e)` |
| Energy ℰ(e)/T_eff | `feed.energy(problem, e)` |
| DEM stabilizers, the elements of S_DEM = ker D ∩ ker O | `feed.find_dem_stabilizers`, `DecodingProblem.with_dem_stabilizers` and `DecodingProblem.dem_stabilizers`, all of low weight |
| Generators: perturbed BP, Relay-BP, hybrid | `feed.PerturbedBP`, `feed.RelayBP`, `feed.Hybrid` |
| Greedy descent | `FreeEnergyEstimator.greedy_descent` and `cpp/greedy_descent.cpp` |
| Recombination (section "The FEED algorithm") | `FreeEnergyEstimator::recombine` in `cpp/free_energy.cpp` |
| FEED on given candidates (algorithm "FEED") | `feed.FreeEnergyEstimator.estimate` |
| Saddle point and its energy E_ℓ/T_eff | `ClassEstimate.saddle_support`, `ClassEstimate.saddle_energy` and the winner's `FreeEnergyEstimate.saddle_point` |
| Local entropy S_ℓ and local free energy F_ℓ/T_eff = E_ℓ/T_eff − S_ℓ | `ClassEstimate.local_entropy` and `ClassEstimate.local_free_energy` |
| Perturbed BP-FEED (algorithm "Perturbed BP-FEED") | `feed.FEEDDecoder(problem)`, a generator followed by FEED |
| Relay BP-FEED, Hybrid-FEED | `feed.FEEDDecoder(problem, generator="relay_bp")`, `generator="hybrid"` |

A valley in the paper is a local minimum with its surroundings, and a class can have several. The settings named `valley_*` act on the search of a whole class, the low-lying configurations V_ℓ.

## Symbols and settings

The defaults are those of the paper's appendix "Implementation of perturbed BP-FEED". Energies are in units of T_eff.

| Symbol | Setting | Default |
|---|---|---|
| R, maximum number of runs | `PerturbedBPConfig.max_runs` | 32 |
| M, cheapest OSD candidates kept per run | `PerturbedBPConfig.shortlist` | 12 |
| v, votes that stop the runs | `PerturbedBPConfig.votes` | 8 |
| Δ, energy lead that skips recombination and entropy | `FreeEnergyConfig.margin_gate` (0: off) | 7.5 |
| E_cut, classes whose saddle-point energy lies within it of the lowest are compared | `FreeEnergyConfig.valley_cutoff` (None: off) | 10 |
| Energy window of V_ℓ | `FreeEnergyConfig.valley_collect_window` | 6.5 |
| Recombination passes | `FreeEnergyConfig.recombination_passes` (0: off) | 2 |
| For the [[72,12,6]] code: converged runs join the candidates instead of returning, and v = 2 if the first run converges | `FEEDDecoder(..., votes_after_convergence=2)` | off |

Pass them as `FEEDDecoder(problem, perturbed=PerturbedBPConfig(...), free_energy=FreeEnergyConfig(...))`. The runs stop once v of them agree with the cheapest candidate so far on its class. The default preset also stops after six runs if all six agree and the lowest energy has occurred at least twice. Energies are compared after the greedy descent.

## Energies and search budgets

For a mechanism of probability p the weight is log((1−p)/p), its energy in units of T_eff. The standalone energy helper uses floating-point weights. Native sums use weights rounded to multiples of 2⁻²⁰. FEED searches by flipping the DEM stabilizers of the problem, by default those of weight two to four. After equivalent mechanisms are merged there are none of weight two, so FEED uses those of weight three and four, as in the paper. The reported saddle point is the lowest configuration found in its class. It need not be the lowest of the whole class.

For each class, the local entropy S_ℓ is the log of the sum of exp(−β(ℰ(e)−E_ℓ)/T_eff) over the visited, deduplicated states in the final collection window. The reported local free energy is E_ℓ/T_eff − S_ℓ/β. At β = 1 this is F_ℓ/T_eff = E_ℓ/T_eff − S_ℓ, −log of the truncated partition sum. This correction is distinct from the full Gibbs entropy. Repeated candidates carry no extra statistical weight.

In units of T_eff, the default class margin gate is 7.5 and the class cutoff is 10. The expansion and collection windows are 4.2 and 6.5. Up to 16 seeds per class are kept. After 24 expansions, classes within 5.3 of the initial winner continue to 96. If the leader changes or the top gap is below 1.5, the top two can go to 192 expansions and 8192 states. A saturated 4096-state search restarts when given a larger state budget. `total_expansions` includes discarded work. Fixed mode uses 96/4096 throughout. Seeds and descents to a new minimum can exceed the state budget.

## Interpreting the result

The decoder may settle on a single candidate or via the margin gate. `DecodeResult.candidates` lists the candidates after the greedy descent. For the words before it, use `PerturbedBP(problem, keep_raw_candidates=True)`. When no local sum is computed, `local_free_energy` is None. A direct perturbed BP return has `estimate=None`. A converged Relay-BP leg always supplies a candidate to the estimator. More than 64 observables use fingerprints inside the kernel, while public logical classes are recomputed from the actual observables. The search deduplicates supports using 64-bit hashes. Of weight four, the default `coverage="paired"` finds only the DEM stabilizers that split into two pairs of mechanisms sharing a check, and with several observables it can miss some of weight three. For the Z-sector problems of the [[72,12,6]], [[144,12,12]] and [[288,12,18]] memories over 6, 12 and 18 rounds, `coverage="complete"` finds the same numbers of weight three (2160, 8640, 25920) and weight four (9900, 40104, 120816), so nothing is missed there. Use "complete" for other codes.
