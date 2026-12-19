# Relay-BP and the hybrid generator

Choose `generator="relay_bp"` for raw solutions or `generator="hybrid"` for raw solutions plus OSD projections. Both accept `relay=RelayBPConfig(...)`. The hybrid requires a positive `posterior_osd` budget. Passing a positive budget to `relay_bp` also gives the hybrid.

The estimator needs a pool of configurations with the same syndrome. A call to the optional upstream adapter retains only the best solution returned by each independent trajectory. The native generator retains all converged legs before ranking. It uses the unmodified channel priors again when FEED computes energies.

## One trajectory

Each trajectory starts from channel log likelihood ratios w. Leg zero uses a common memory strength gamma0. A later leg draws a separate strength for every mechanism. Each leg resets variable-to-check messages to w and retains the preceding posterior, even after a leg that did not converge.

Within a leg the C++ kernel uses the parallel normalized min-sum schedule. With check messages m, previous posterior L and memory strength g for one variable, its memory field is

    h = (1 - g) w + g L
    L_new = h + sum of all incoming m
    q_to_check = h + sum of m from the other checks

The check update uses the syndrome sign, the signs of other messages and alpha times the smallest magnitude among them. Each variable sends an exclusive sum, computed using prefix and suffix additions. The first hard decision satisfying D e = s ends the leg. A successful leg contributes a candidate, including leg zero. The estimator runs once after combining the trajectories. Its recombination and adaptive valley search use the same rules as after perturbed BP. The six-vote early exit of perturbed BP has no role in a Relay-BP trajectory.

The defaults for `generator="relay_bp"` are one trajectory, seed 0, gamma0 = 0.125, gamma interval [−0.24, 0.66), alpha = 0.9, 80 initial iterations and up to 300 additional legs of 60 iterations each. The initial target is five successful legs. If multiple logical classes have appeared by then, the target increases to ten for that trajectory. A second success on the same support consumes one convergence but adds no entropy. A zero syndrome immediately returns the zero configuration.

## Inspect the pool

Use a `DecodingProblem` and a syndrome in its detector order. This example raises `RuntimeError` on nonconvergence.

```python
from feed import FreeEnergyEstimator, RelayBP, RelayBPConfig

generator = RelayBP(problem, RelayBPConfig(fallback="raise"))
estimator = FreeEnergyEstimator(problem)
pool = generator.generate(syndrome)
classes = problem.logical_classes_of_supports(pool.supports)
print(pool.relay_iterations, pool.relay_legs, pool.relay_convergences)
print(len(pool), len(set(classes)))
estimate = estimator.estimate(pool, syndrome=syndrome)
print(estimate.logical_class, estimate.local_free_energy)
```

The standalone generator accepts the same problem as FEED. It needs DEM stabilizers for the greedy descent and the local entropy. The sparse supports follow merged DEM column order. The decoder owns reusable buffers and is not reentrant. The native random stream uses MT19937-64 reset to seed + trajectory index for each shot. Reordering shots leaves the results unchanged. Upstream 0.2.2 uses a different stream. Matching integer seeds do not imply equal trajectories.

- `runs_used` counts trajectories. `converged_runs` counts trajectories with at least one success.
- `relay_legs` includes the uniform initial legs. `relay_convergences` includes repeats. Both counts are unavailable for nonzero syndromes with the upstream adapter.
- `relay_iterations` excludes fallback. `len(pool)` counts all returned configurations, including any projected words. For native Relay-BP, `relay_unique` counts distinct raw solutions before projection or fallback.
- `fallback_used` is true when both the raw and projected pools are empty and the configured rescue supplies the candidates. `osd1` uses the channel ordering for an order-0/1 search. `perturbed_bp` runs the independent candidate generator only on these shots. `raise` reports nonconvergence with a RuntimeError.

## Allocating work to competing classes

The default `competitive_nconv="auto"` resolves to 10 for native Relay-BP with a five-hit target and no projection. Other targets, upstream calls and projected configurations default to fixed stopping unless given an explicit extension. Use `RelayBPConfig(competitive_nconv=None)` for a fixed five-hit rule. For a custom extension, set `competitive_nconv` above `stop_nconv`. When using `dataclasses.replace`, specify both targets because the existing config already stores the resolved value. For example, a 5-to-10 rule stops at five when the labels agree. Distinct supports in the same class do not trigger extra work. Even after an extension, `num_sets` is a hard limit on the number of random legs. This test uses the pre-descent logical labels, which the greedy descent preserves. With more than 64 observables it uses the kernel's 64-bit class fingerprints.

## Projecting failed legs

With `posterior_osd=k`, keep at most k finite reliability vectors from unsuccessful legs per trajectory. Their priority is the Hamming distance between the target syndrome and that of the hard decision. Break equal distances by earliest leg. Each selected vector defines an OSD reliability ordering. The existing OSD kernel searches orders zero and one plus pairs of the first 60 free columns, keeps the 12 cheapest words and performs the greedy descent with the original channel. This creates valid configurations even when the originating Relay-BP leg failed. The failed hard decisions themselves never enter the estimator. Keeping posterior snapshots requires up to k additional double vectors per active trajectory.

All raw Relay-BP configurations retain their order and precede the projected configurations. Duplicate supports are counted once. The configured fallback runs only if this union is empty. `fallback="raise"` with projection enabled therefore allows OSD-only pools. For pure Relay-BP measurements disable projection and set `fallback="raise"`. Competitive stopping and projection require the native backend.

- `pool.relay_extended` is the number of trajectories that continued past the first target.
- `pool.relay_unique` counts unique raw solutions. Those occupy the prefix `pool.supports[:pool.relay_unique]`. Zero syndrome takes the original zero-word shortcut without running any legs.
- `pool.posterior_osd_calls` counts projections even if all their words were duplicates. A shot with zero raw solutions and a nonzero projection count must not be reported as a Relay-BP convergence.
- `RelayBPConfig.projected()` selects 40 initial iterations, at most 12 more legs of 24 iterations, a 3-to-10 convergence rule and four projections. The number of projections is an upper bound.

## Using a short trajectory as an OSD ordering generator

```python
from feed import FEEDDecoder

decoder = FEEDDecoder.from_dem(dem, generator="hybrid")
```

The `Hybrid` generator uses `RelayBPConfig.reliability()` by default. This opt-in hybrid runs four legs of up to ten iterations each. A converged leg contributes a raw word. A failed leg contributes an ordering for one OSD search. The OSD ordering defaults to the signed LLR sum **only in this preset**. The ordinary Relay-BP and projected presets keep their original settings. The default generator remains perturbed BP.

The optional `ordering` setting controls which vector is sent to OSD. All statistics restart on every leg. They start at the first posterior update, excluding the initial channel prior. Smaller signed values sort first.

| Value | Statistic |
|---|---|
| `final` | Last posterior |
| `sum` | Column-wise sum over iterations |
| `min` | Column-wise minimum over iterations |
| `best` | Entire posterior at the earliest step with fewest unsatisfied checks |
| `blend` | Half the sum of the column-wise minimum and mean |

If fewer than all failed legs are retained, their selection still uses the residual of the last iteration. Changing the ordering alone neither changes the next leg's initialization nor the channel energy. `carry_posterior=False` resets to the channel between legs as an ablation. It retains the within-leg memory update. Non-default orderings require positive `posterior_osd` and a native backend.

## Validation

[Relay-BP](https://arxiv.org/abs/2506.01779) defines the algorithm. The tests compare against [relay-bp 0.2.2](https://pypi.org/project/relay-bp/0.2.2/) using explicit, matched gamma schedules. They compare convergence, iteration counts and the selected minimum-energy word. A symmetric two-column test checks all intermediate solutions in order, including one reached after an unsuccessful leg. The reference test alone cannot verify discarded intermediate solutions.
