# Developing FEED

You need a C++20 compiler (gcc or clang) and, in the folder of the repository:

```sh
python -m pip install -e ".[test]"     # again after every change in cpp/
python -m pytest
python examples/candidate_generators.py
python -m pip wheel --no-deps . -w dist
```

## Rules of the native code

- **Results must not depend on the machine.** Keep `-ffp-contract=off`, since fused operations round differently. On x86-64 Linux the BP kernel is compiled for several instruction sets (`target_clones`), which must all give the same results.
- **Results must not depend on the schedule.** The runs of a shot are used in the order of their numbers, whatever the order in which they end. This makes a result independent of the batch, the lanes and the threads.
- **Compare corrections bit by bit only between builds with the same C++ standard library.** The heaps of libc++ (macOS) and libstdc++ (Linux) return states of equal energy in different orders. This matters only in rare ties.
- **Settings and tables go into `Ensemble::Shared`**, which all threads read. The state of a shot stays out of it. Settings that follow from the problem come from `EnsembleConfig.resolved(problem)`, on the CPU and on the GPU.
- **A decoder owns scratch memory.** Create one per calling thread, and after a fork (which the GPU decoder does not support).

## A generator of your own

Implement the `CandidateGenerator` protocol: return a `CandidatePool` with sorted unique indices per support, and pass the object to `FEEDDecoder(problem, generator=...)`. Or give its pool to `FreeEnergyEstimator.estimate` with the syndrome.

## Tests

| File in `tests/` | What it checks |
|---|---|
| `test_defaults.py` | The default settings. Leave them unchanged and pass others explicitly |
| `test_feed.py`, `test_recombination.py`, `test_valley_coset.py` | The estimator: entropy, syndromes, and its steps against exhaustive search |
| `test_ensemble.py`, `test_lane_bp_rows.py`, `test_batch.py` | BP and the stopping rule against plain implementations, and that batches and threads change nothing |
| `test_osd*.py`, `test_truncated_elimination.py` | OSD against exhaustive search and plain elimination |
| `test_dem_stabilizers.py`, `test_generator_selectors.py` | DEM stabilizers; the three generators by name, and custom ones |
| `atom_loss/` | `feed.atom_loss` against an exact reference for small codes, `loss_exact`, which shares no code with the decoder, and the circuits against Stim. Needs the compiler `c++` |
| `gpu/` | The [GPU decoder](gpu.md#tests) against the native code. Run it after changes to `cpp/` too |
