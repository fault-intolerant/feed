# The candidate generators

All three are settings of one engine. `EnsembleConfig` documents every setting; this page has the idea and the ones worth changing.

## How a shot is decoded

- **Runs.** A shot gets many short BP runs side by side in the lanes of SIMD instructions: min-sum in single precision, the checks updated one after the other. A run ends once its number of violated checks has not fallen for eight iterations (`patience`), or for sixteen while the votes scatter over many classes (`long_patience`, `scatter`).
- **Votes.** A failed run goes to OSD, and the class of the cheapest word found gets a vote. The runs stop once the class of the cheapest word so far has enough votes.
- **Converged runs.** The first one ends the shot, unless a competing class has a vote or nearly the same energy. On codes with a logical error of at most six faults this would accept a wrong class too often (4 % more failures on the [[72,12,6]] code at p = 0.5 %). There a converged run has one vote like any other, and its class needs eight. The decoder looks for such an error when it is built, which takes less than a second for the problems below and 5 s for one with 213,408 mechanisms.
- **Threads.** In a batch every thread fills its lanes with the runs of several shots. On a single shot, further threads take OSD searches and, for perturbed BP, later runs. Neither changes a result.

## Perturbed BP

Every run starts from the channel, with random factors on the log-likelihood ratios. Runs 1 to 7 get larger ones (`early_noise`), so that they do not all find the same class.

## Relay-BP and hybrid

Both run BP with memory, as defined by [Relay-BP](https://arxiv.org/abs/2506.01779). The field of a variable is not its channel log-likelihood ratio w but

    h = (1 - g) w + g L

where L is its posterior after the previous iteration and g its memory strength, random for every variable and run (`gamma_interval`; run 0 has `gamma0`). The runs form four chains: runs 0 to 3 start from the channel, and run r continues from the posterior of run r - 4, whether that one converged or not. `early_noise` applies here too.

The two differ only in when OSD starts. `hybrid` searches after every failed run. `relay_bp` searches only if the first four runs of a shot all fail (`search_after=4`), and then begins with these runs.

Unlike the Relay-BP of version 0.1.0, which followed its paper, the checks are updated one after the other, a run ends by `patience`, and there are four chains instead of one.

## Accuracy and time

Failures and, after the comma, the mean time of a single shot in ms, on samples that were not used to choose the settings. The column 0.1.0 is its default decoder. The BB problems are the Z sectors of memory experiments with the circuit noise of [Bravyi et al.](https://doi.org/10.1038/s41586-024-07107-7) (`feed.codes.MemoryNoise`), the surface and color codes have distance 7 and circuit noise from Stim, and the last two have repeated measurements without a circuit.

| Problem | Shots | 0.1.0 | `perturbed_bp` | `hybrid` | `relay_bp` |
|---|---|---|---|---|---|
| [[72,12,6]] BB, p = 0.5 % | 524,288 | 46243, 1.9 | 43058, 0.45 | 43040, 0.53 | 43284, 0.54 |
| [[144,12,12]] BB, 0.3 % | 1,048,576 | 170, 1.8 | 157, 0.24 | 158, 0.27 | 176, 0.26 |
| [[144,12,12]] BB, 0.5 % | 393,216 | 6021, 16 | 5574, 1.7 | 5565, 2.1 | 5623, 2.1 |
| [[288,12,18]] BB, 0.6 % | 49,152 | 2558, 186 | 1073, 32 | 1011, 42 | 1011, 42 |
| Surface code, 0.8 % | 393,216 | 10614, 8.6 | 10584, 0.57 | 10574, 0.66 | 10674, 0.65 |
| Color code, 0.5 % | 524,288 | 13581, 5.7 | 13551, 0.62 | 13464, 0.73 | 13550, 0.93 |
| [[400,16,6]] HGP, 2 % | 524,288 | 7784, 1.4 | 7673, 0.52 | 7624, 0.69 | 7696, 0.61 |
| [[1152,580]] Kasai, 2 % | 65,536 | 3342, 41 | 880, 3.7 | 760, 4.7 | 760, 4.7 |

With `threads=4`, a single shot of the two largest codes takes about half as long. In batches on all 16 cores, `perturbed_bp` takes 0.010 to 4.8 ms per shot on these problems.

## Settings that trade time for accuracy

`votes_after_convergence=V` sets the votes that the class of a converged run needs. With 0 the first converged run ends the shot. The table has the failures of `perturbed_bp` on the shots of the table above, and in parentheses the time of a shot in ms. The default is in bold.

| Problem | V = 0 | V = 5 | V = 8 | V = 16 |
|---|---|---|---|---|
| [[72,12,6]] BB, p = 0.5 % | 44938 (0.27) | 43075 (0.42) | **43058 (0.46)** | 43061 (0.58) |
| [[144,12,12]] BB, 0.5 % | **5574 (1.7)** | 5558 (2.3) | 5558 (2.6) | 5557 (3.1) |
| Surface code, 0.8 % | **10584 (0.57)** | 10550 (0.72) | 10550 (0.81) | 10547 (0.98) |
| Color code, 0.5 % | 13585 (0.43) | 13551 (0.55) | **13551 (0.63)** | 13553 (0.76) |
| [[400,16,6]] HGP, 2 % | 8094 (0.18) | 7675 (0.41) | **7673 (0.52)** | 7673 (0.79) |

Where 8 is the default, V = 5 takes 8 to 21 % less time and has nearly the same number of failures here, but 0.3 % more on the [[72,12,6]] code at p = 0.2 %.

Smaller values of these save time and can cost failures:

| Setting | Meaning | Example |
|---|---|---|
| `lone_votes` (4) | Votes that end a shot if no other class is known | 3: 1.1 % more failures on the color code |
| `agree_votes` (5) | The same if no other class has a vote and all of them cost clearly more | |
| `idle_runs` (64) | Runs that a hard shot goes on while its cheapest word stays the same | 32: 14 % more on the Kasai code, 18 % on the [[288,12,18]] code |

To change a setting of the other two generators, use `dataclasses.replace(EnsembleConfig.hybrid(), ...)` or `EnsembleConfig.relay_bp()`.

## Inspect the candidates

```python
pool = decoder.decode_detailed(syndrome).candidates
print(len(pool), pool.runs_used, pool.converged_runs, pool.posterior_osd_calls, pool.bp_iterations)
```

These are the distinct configurations after the greedy descent, the runs that decided the shot, those of them that converged, the OSD searches, and the iterations of all runs. A shot with `converged_runs == 0` and `runs_used > 0` has its candidates from OSD alone and is not a convergence of Relay-BP. To use as little OSD as possible, set `search_every=0`: OSD then searches once, and only if no run converges.
