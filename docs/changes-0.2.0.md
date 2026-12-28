# Version 0.2.0 against 0.1.0

The three generators are new implementations with other settings, so a single correction can differ. To reproduce the paper, use version 0.1.0. New are `device="gpu"`, `predict_observables_batch`, `threads` and `EnsembleConfig`.

## The points of the paper

The comparisons with other decoders in the paper, repeated with both versions. All are Z memory experiments with BB codes, over as many noisy rounds as the distance. The circuits and their noise come from two sources:

- **The first 14 rows, against BP-OSD, Relay-BP and Tesseract:** the circuit noise of [Bravyi et al.](https://doi.org/10.1038/s41586-024-07107-7). Every CNOT is followed by two-qubit depolarizing noise and every idle step of a data qubit by one-qubit depolarizing noise, and preparations and measurements of ancillas flip, all with probability p. Only the detectors of the Z checks are used.
- **The last four rows, against [Cascade](https://arxiv.org/abs/2604.08358):** the [test circuits of Relay-BP](https://github.com/trmue/relay/tree/main/tests/testdata/bicycle_bivariate) with their uniform circuit noise, which Cascade uses too. It differs from the noise above only at the start and the end of the circuit. Above all, preparations of data qubits also flip with probability p. The detectors of the X and the Z checks are used.

Each row has new shots, the same for both versions. The times are means of single shots on one core of an AMD Ryzen 9 9950X, the median of three runs.

| Code, p | Shots | Failures, 0.1.0 → 0.2.0 | Time of a shot in ms, 0.1.0 → 0.2.0 | Times faster |
|---|---:|---:|---:|---:|
| [[72,12,6]], 0.1 % | 6,000,640 | 1,025 → 1,019 | 0.44 → 0.039 | 11.5 |
| [[72,12,6]], 0.2 % | 2,500,608 | 4,999 → 4,987 | 0.53 → 0.071 | 7.5 |
| [[72,12,6]], 0.3 % | 1,000,448 | 9,978 → 9,988 | 0.71 → 0.13 | 5.5 |
| [[72,12,6]], 0.4 % | 300,032 | 9,832 → 9,800 | 1.2 → 0.25 | 5.1 |
| [[72,12,6]], 0.5 % | 150,528 | 12,297 → 12,257 | 2.4 → 0.46 | 5.3 |
| [[72,12,6]], 0.6 % | 100,352 | 16,818 → 16,788 | 5.0 → 0.85 | 5.9 |
| [[144,12,12]], 0.2 % | 60,000,256 | 414 → 388 | 0.60 → 0.13 | 4.8 |
| [[144,12,12]], 0.3 % | 6,000,640 | 982 → 957 | 1.6 → 0.24 | 6.8 |
| [[144,12,12]], 0.4 % | 600,064 | 1,213 → 1,141 | 5.3 → 0.59 | 9.1 |
| [[144,12,12]], 0.5 % | 70,656 | 1,034 → 981 | 15 → 1.8 | 8.5 |
| [[144,12,12]], 0.6 % | 12,288 | 981 → 862 | 46 → 5.3 | 8.8 |
| [[288,12,18]], 0.4 % | 10,000,384 | 138 → 91 | 36 → 3.2 | 11.2 |
| [[288,12,18]], 0.5 % | 700,416 | 925 → 426 | 74 → 7.7 | 9.6 |
| [[288,12,18]], 0.6 % | 30,720 | 1,616 → 654 | 183 → 33 | 5.6 |
| [[144,12,12]], X and Z detectors, 0.2 % | 193,877,704 | 68 → 65 | 26 → 2.7 | 9.6 |
| [[144,12,12]], X and Z detectors, 0.3 % | 13,909,570 | 74 → 80 | 61 → 5.2 | 11.9 |
| [[144,12,12]], X and Z detectors, 0.4 % | 10,000,384 | 812 → 833 | 120 → 9.1 | 13.2 |
| [[144,12,12]], X and Z detectors, 0.55 % | 190,464 | 1,006 → 670 | 317 → 25 | 12.5 |

Version 0.2.0 fails significantly more often at none of these points, and clearly less often on the [[288,12,18]] code. Version 0.1.0 has the settings of the paper, with `votes_after_convergence=2` on the [[72,12,6]] code. The failures were counted on a GPU, those of 0.1.0 with a GPU version of its decoder that was not released.

## What to change in your code

| Gone | Write instead |
|---|---|
| `FEEDDecoder(preset="feed")` | Leave it out |
| `FEEDDecoder(preset="fixed")` | `free_energy=FreeEnergyConfig(adaptive_valleys=False)` for its valley budgets |
| `FEEDDecoder(perturbed=PerturbedBPConfig(...))`, `FEEDDecoder(relay=RelayBPConfig(...))` | `ensemble=EnsembleConfig(...)`, whose settings differ |
| `PerturbedBP(problem)`, `RelayBP(problem)`, `Hybrid(problem)` | `FEEDDecoder(problem, generator=...).generator` |
| `FEEDDecoder(workers=N)` | `FEEDDecoder(threads=N)`. `decode_batch` uses the threads too, with a shot in each |
| `RelayBPConfig(fallback="raise")` | `runs_used > 0` and `converged_runs == 0` in `result.candidates` tell a shot without a converged run |
| `CandidatePool.direct_bp`, `fallback_used`, `raw_supports` and `relay_*` | Nothing. `runs_used`, `converged_runs`, `posterior_osd_calls` and `bp_iterations` remain |
| `feed.osd.OSDSearch`, `feed.bp.SerialMinSumDecoder`, `feed.config.BPRunSettings`, `feed.sparse.has_odd_product` | Nothing |
| `degeneracy_score` and `two_step_moves` of `SearchSettings`, `recombination_within_class` of `FreeEnergyConfig` | Nothing. They were off in every decoder |
| The file `frozen_defaults.json` | `EnsembleConfig()` and `FreeEnergyConfig()` |
| The extra `relay` | Nothing. The package has no optional reference implementation |

Also changed: `votes_after_convergence` is None by default, which lets the code decide; `DecodeResult.estimate` is never None; `FEEDDecoder.generator` is read-only; and at most 36 classes add a parent to the recombination (`FreeEnergyConfig.recombination_classes`, None for no limit as in 0.1.0).
