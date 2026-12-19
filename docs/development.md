# Developing FEED

## Local checks

```sh
python -m pip install -e ".[test]"
python -m pytest
python examples/candidate_generators.py
python -m pip wheel --no-deps . -w dist
```

Rebuild after native changes. The core is C++20 with pybind11. Retain `-ffp-contract=off` when comparing serial min-sum results with ldpc. Decoder instances own scratch buffers. Create one per calling thread and instantiate after forking. The perturbed BP generator supports internal workers. Relay-BP uses one worker.

For a new candidate generator, implement the `CandidateGenerator` protocol, produce a `CandidatePool` with sorted unique indices per support, and pass the generator object to `FEEDDecoder(problem, generator=...)`, or its pool to `FreeEnergyEstimator.estimate` with the target syndrome. The public dense input accepts external generators too. Compare on fixed syndromes and report convergence failures, fallback rate, distinct configuration and class counts, logical failures and decoding time separately. The shortcut for direct BP convergence is specific to perturbed BP. A custom generator can request it by setting `direct_bp` in its pool.

## Where to look

- [FEED physics](physics.md) explains the search and its approximations. [Relay-BP diagnostics](relay.md) covers convergence, projection and fallback.
- `tests/test_feed.py` checks entropy, syndrome preservation and consistency between the fused and diagnostic paths. `test_generator_selectors.py` checks all three selectors, explicit projections and custom generators.
- `tests/test_bp*.py` compares native BP with ldpc and a Python reference. The OSD and DEM stabilizer tests include exhaustive checks on small problems. The reliability tests isolate changes to column ordering.

## Frozen defaults

The [parameter snapshot](../src/feed/frozen_defaults.json) ships in the distribution. Constructor defaults are checked against it by `tests/test_frozen_defaults.py`. To try other settings, pass them explicitly and leave the snapshot unchanged.
