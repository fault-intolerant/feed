# The GPU decoder

`FEEDDecoder(problem, device="gpu")` runs BP, OSD and the free energy estimator on an NVIDIA GPU, for all three generators, for single shots and batches.

**It was tested on one GPU only**, an RTX 4090 D (24 GB) under WSL 2, with CUDA 12.9 and CuPy 14.3. The corrections should not depend on the model, but this has not been checked. The rules that choose between kernels were fitted to this GPU, so another one may be used less well.

## Install

You need Linux and an NVIDIA GPU with compute capability 7.0 (Volta, 2017) or later and its driver, but no CUDA toolkit.

```sh
python -m pip install "feed-qec[gpu]"
```

This adds [CuPy](https://docs.cupy.dev/en/stable/install.html) for CUDA 12 with the parts of CUDA that it uses (`cupy-cuda12x[ctk]`), a download of about 1.9 GB. To use a toolkit of your own, install `cupy-cuda12x` instead and let `CUDA_PATH` and `LD_LIBRARY_PATH` lead to it. For another version of CUDA there are other CuPy packages, such as `cupy-cuda13x[ctk]`, which have not been tried. If something is missing, `device="gpu"` says what.

The kernels are compiled for each problem, so the first decoder for a problem takes from 20 s to some minutes to build. CuPy keeps them in `~/.cupy/kernel_cache`, and later decoders start in a few seconds.

## Use

The four methods `decode`, `decode_batch`, `predict_observables` and `predict_observables_batch`, the three generators and their settings work as on the CPU. The rest raises a ValueError:

- `threads`, a generator of your own, `decode_detailed`, and the attributes `generator` and `estimator`: the candidates stay on the GPU;
- a `shortlist` above 31, `valley_min`, a `beta` other than 1, a `valley_collect_window` of 128 or more, and budgets of the local entropy (`valley_max_expansions`) of 0 or beyond the room of the kernel;
- a problem that the kernels cannot take, for example with too many checks or a DEM stabilizer of more than 32 mechanisms. The message names the reason.

Good to know:

- **Give it many shots per call.** A call of a few hundred shots takes about as long as its hardest shot. A batch may be larger than the memory of the GPU: the decoder takes its shots in parts.
- **Ask for the observables if you need no corrections.** With at most 64 observables, no correction then has to leave the GPU. Corrections take one byte per shot and mechanism on the host.
- **It uses GPU 0.** Set `CUDA_VISIBLE_DEVICES` before the program starts to choose another one.
- **One call at a time.** Calls from several threads, also to different decoders, wait for each other.
- **Use the start method `spawn` of `multiprocessing`**, and create a decoder in each process. After a fork, CUDA does not work in the child.

**Memory.** The decoder takes as much of the free memory as helps the speed, about 8 GB for the larger problems below. `CUPY_GPU_MEMORY_LIMIT`, in bytes, sets a limit. With too little memory it decodes in smaller parts, and raises a `MemoryError` only if that does not suffice. CuPy keeps freed memory; `cupy.get_default_memory_pool().free_all_blocks()` gives it back.

## Differences from the CPU

The rules, OSD and the greedy descent are the same bit for bit. BP visits the checks in another order, mostly with numbers of half precision, so a few shots get another correction. Rarer causes are candidates of equal energy, and states below the minimum of a class that turn up while its local entropy is summed: the GPU lowers only the cheapest of them. The table has (GPU - CPU) / CPU in failures on the same samples, in percent with the standard error of the paired difference. The CPU failures are those of `perturbed_bp`.

| Problem | Shots | CPU failures | `perturbed_bp` | `hybrid` | `relay_bp` |
|---|---:|---:|---:|---:|---:|
| [[72,12,6]] BB, p = 0.3 % | 1,744,896 | 17,573 | +0.1 ± 0.2 | +0.0 ± 0.2 | +0.3 ± 0.2 |
| [[72,12,6]] BB, 0.5 % | 311,296 | 25,413 | +0.0 ± 0.1 | +0.0 ± 0.1 | -0.0 ± 0.1 |
| [[144,12,12]] BB, 0.3 % | 14,848,000 | 2,359 | +0.6 ± 0.9 | +0.9 ± 0.9 | |
| [[144,12,12]] BB, 0.5 % | 512,000 | 7,279 | +0.9 ± 0.5 | +0.6 ± 0.5 | +0.4 ± 0.5 |
| [[288,12,18]] BB, 0.6 % | 24,576 | 575 | +1.9 ± 3.0 | +2.5 ± 3.2 | +2.5 ± 3.2 |
| Surface code, d = 7, 0.8 % | 307,200 | 8,244 | +0.2 ± 0.3 | +0.0 ± 0.3 | -0.2 ± 0.3 |
| Color code, d = 7, 0.5 % | 311,296 | 7,995 | +0.1 ± 0.4 | -0.0 ± 0.4 | +0.0 ± 0.4 |
| [[400,16,6]] HGP, 2 % | 614,400 | 8,983 | -0.8 ± 0.8 | -0.3 ± 0.8 | +0.2 ± 0.8 |
| [[1152,580]] Kasai, 2 % | 194,560 | 2,528 | -0.1 ± 1.1 | +0.4 ± 1.2 | +0.4 ± 1.2 |

Over all 26 pairs the difference is +0.06 ± 0.08 %, and none is significant (the smallest p-value is 0.08). Still, do not mix samples of the two decoders in one curve. On the GPU itself, a shot gets the same correction alone and in any batch.

## Time

The problems have the noise described in [The candidate generators](generators.md#accuracy-and-time), also those with X and Z detectors together. Measured on an RTX 4090 D under WSL with nothing else on it, from the syndrome to the observables, both in host memory. The CPU times are there too.

**One shot at a time**, mean time in ms over 2048 shots, the best of four rounds. It varies by about 10 % between runs.

| Problem | `perturbed_bp` | 99th percentile | `hybrid` | `relay_bp` |
|---|---:|---:|---:|---:|
| [[72,12,6]] BB, p = 0.1 % | 0.027 | 0.21 | 0.053 | 0.049 |
| [[72,12,6]] BB, 0.3 % | 0.11 | 0.50 | 0.17 | 0.14 |
| [[72,12,6]] BB, 0.5 % | 0.33 | 1.25 | 0.44 | 0.42 |
| [[144,12,12]] BB, 0.3 % | 0.12 | 0.76 | 0.13 | 0.11 |
| [[144,12,12]] BB, 0.5 % | 0.60 | 3.70 | 0.83 | 0.82 |
| [[288,12,18]] BB, 0.4 % | 1.13 | 2.75 | 1.19 | 1.13 |
| [[288,12,18]] BB, 0.6 % | 3.63 | 16.5 | 7.15 | 7.16 |
| Surface code, d = 7, 0.8 % | 0.39 | 1.44 | 0.42 | 0.41 |
| Color code, d = 7, 0.5 % | 0.38 | 1.01 | 0.48 | 0.61 |
| [[400,16,6]] HGP, 2 % | 0.27 | 0.78 | 0.34 | 0.20 |
| [[1152,580]] Kasai, 2 % | 0.71 | 9.02 | 0.95 | 0.94 |

**Many shots at once**, time per shot in µs, in calls of 8192 (the [[288,12,18]] code at 0.6 %) to 262,144 shots, and for `perturbed_bp` also in smaller calls.

| Problem | `perturbed_bp` | `hybrid` | `relay_bp` | 256 shots per call | 1024 | 4096 |
|---|---:|---:|---:|---:|---:|---:|
| [[72,12,6]] BB, p = 0.1 % | 0.42 | 0.60 | 0.57 | | | |
| [[72,12,6]] BB, 0.3 % | 1.92 | 1.84 | 2.02 | 18.6 | 7.2 | 3.5 |
| [[72,12,6]] BB, 0.5 % | 7.03 | 7.21 | 7.16 | 62.6 | 22.6 | 11.4 |
| [[144,12,12]] BB, 0.3 % | 1.33 | 1.56 | 1.45 | 22.4 | 8.4 | 3.5 |
| [[144,12,12]] BB, 0.5 % | 18.9 | 22.6 | 22.8 | 95.0 | 53.2 | 30.8 |
| [[288,12,18]] BB, 0.4 % | 33.8 | 39.0 | 38.5 | 112 | 56.2 | 41.4 |
| [[288,12,18]] BB, 0.6 % | 545 | 652 | 704 | | | |
| Surface code, d = 7, 0.8 % | 6.18 | 6.73 | 7.18 | 60.7 | 22.0 | 10.4 |
| Color code, d = 7, 0.5 % | 7.62 | 7.14 | 9.02 | 35.8 | 16.4 | 11.1 |
| [[400,16,6]] HGP, 2 % | 6.93 | 7.65 | 4.61 | 49.0 | 19.1 | 11.1 |
| [[1152,580]] Kasai, 2 % | 77.8 | 91.6 | 91.5 | 413 | 194 | 109 |
| [[144,12,12]] BB, X and Z detectors together, 0.2 % | 10.8 | 15.4 | 19.3 | | | |
| [[144,12,12]] BB, X and Z detectors together, 0.4 % | 67.6 | 105 | 107 | | | |

After a single shot, a decoder keeps some processors of the GPU busy for up to 10 ms, to start the next shot sooner.

## The code

A **lane** is one BP run of one shot. BP and OSD take a batch of lanes and treat every lane on its own; the estimator does the same with shots. Runs are computed ahead of need and in any order but used in the order of their numbers, so the schedule changes the time and not the decision.

| File | Content |
|---|---|
| `src/feed/gpu/decoder.py` | What `FEEDDecoder` calls: errors, and results in the form of the CPU decoder |
| `src/feed/gpu/waiting.py` | Sends the waiting kernels of one decoder away when another one starts |
| `src/feed/gpu/ensemble.py`, `cpp/gpu/ballots.hpp` | Batches: rounds of runs for many shots, and the rules of `cpp/ensemble.cpp` |
| `src/feed/gpu/stages.py`, `ensemble_stages.py` | What the stages for BP, OSD and the estimator take and return, and what the runs of a shot do |
| `src/feed/gpu/ensemble_bp.py`, `kernels/bp_tasks.cu` | BP, one block of threads per run |
| `src/feed/gpu/ensemble_wide.py`, `kernels/bp_team.cu` | BP for problems larger than the shared memory of a processor: teams of blocks decode 16 runs together |
| `src/feed/gpu/candidates.py` | The words of shots that each have weights of their own, as `Ensemble.candidates` in `cpp/ensemble.cpp` |
| `src/feed/gpu/layers.py` | Layers of checks that share no column |
| `src/feed/gpu/osd.py`, `kernels/osd.cu` | OSD and the greedy descent |
| `src/feed/gpu/words.py`, `pairs.py`, `kernels/pairs.cu` | The words found, which stay on the GPU, and tables for the descent |
| `src/feed/gpu/estimator.py`, `kernels/estimator.cu`, `cpp/gpu/batch.cpp` | Recombination and local entropy |
| `src/feed/gpu/single_ensemble.py`, `cpp/gpu/single_ensemble.cpp`, `kernels/bell.cu`, `rounds.cu`, `single_bp.cu`, `single_team.cu` | Single shots: the schedule, kernels that wait, and BP, for large problems in a team of blocks |
| `kernels/single_osd.cu`, `single_pivots.cu`, `single_word.cu` | Their searches, compiled after `osd.cu`: the parts that blocks share, the elimination, and the words |
| `src/feed/gpu/single_estimate.py`, `single_classes.py`, `cpp/gpu/single_estimate.cpp`, `kernels/single_classes.cu` | The estimator for single shots |
| `cpp/gpu/single_bell.hpp`, `single_lower.hpp`, `single_estimate.hpp` | What the C++ files for single shots share: the words for waiting kernels, the descent on the host, and the interface of the estimator |
| `src/feed/gpu/native.py` | The functions of `cpp/gpu`, which are part of `feed._core` |
| `src/feed/gpu/reference.py` | OSD and the estimator with the CPU code, for lanes and shots that exceed the room of a kernel |
| `src/feed/gpu/arrays.py`, `kernels.py` | Flat arrays of a problem; what all kernels have in common |

**Batches** advance in rounds: BP runs, then the searches of the failed runs and the descent of the converged words, then the rules on the host. A round computes for every shot the runs that the rules cannot do without, and more if the GPU has room. Finished shots make room for new ones. Two workers with stages of their own share the GPU, so that one uses the host while kernels of the other run. Decided shots wait for the estimator until 2048 are together; those that the margin gate settles never get there. If an allocation fails, the batch starts again with one worker, fewer shots at a time or fewer searches at once.

**BP.** The checks of a layer share no column, so updating them in parallel is serial BP that visits one check after the other. The arithmetic is float16, two numbers at a time, in shared memory. If the posteriors do not fit there, teams of blocks decode 16 lanes in step.

**OSD.** One block per lane. The paired columns grow with the problem, so pairs are bounded and summed in groups of 64 columns.

**Estimator.** The local entropy of all classes of all shots is one launch: a block takes the next class, and the last class of a phase decides what follows.

**Single shots.** A launch takes about 14 µs, but a kernel that is on the GPU already starts within 2 µs. So kernels are launched before their work is known and wait for a word from the host, for up to 10 ms. Runs start in groups of 16, later 32, and a search starts on the GPU when its run ends. The patience of a run can depend on votes that are not there yet; then it is guessed, or the run starts with both values. Blocks without a run of their own help with the searches of others.

**Weights for each shot.** For a noise model that depends on the shot, `GpuCandidates` takes the weights of every column with every syndrome, and gives the words and the votes of the classes, without the estimator. Run r multiplies the weights of its shot by row r of a table of factors. The kernels are the same ones, compiled with `OWN_WEIGHTS` (BP) or `OWN_COSTS` (OSD). They cannot sort the moves by costs before the start, so the descent looks at all moves of a column. A column can have a weight of up to 64, and memory strengths are not possible. Several threads can work at the same time, each with an object of its own. The decoder does not use this.

**Classes.** All stages know the class of a word by a label of 64 bits: the observables themselves if there are at most 64, else a fingerprint, with a chance of 2^-64 that two classes share one.

### Before you change it

- **All kernels ask for the largest share of shared memory** (`get_kernel` in `kernels.py`). Otherwise a kernel can wait until all running ones are over.
- **Blocks that wait for each other must all be on the GPU.** So no more of them are launched than fit, and only one decoder works at a time.
- **Memory that host and GPU share is dangerous after a failed allocation**: a number that outlives the object that counted it, or the address of an array that has been replaced, gives wrong labels without any error. `test_each_allocation_fails_once` and `test_made_again_after_no_memory` look for both.
- **Structures are written twice**, in C++ or CUDA and in Python. The comments say where.
- **Other numbers in `EnsembleConfig`** need nothing: the kernels are compiled for them. **Other rules** belong into `ballots.hpp` as into `cpp/ensemble.cpp`; `test_rules_are_those_of_feed` compares the two.
- With `CUDA_LAUNCH_BLOCKING=1`, every single shot waits for 10 s and is then decoded as a batch, because single shots need kernels that run at the same time.
- The code in `src/feed/gpu` and `cpp/gpu` does not follow the formatters.

### Tests

`python -m pytest tests/gpu`, also part of a plain `python -m pytest`. Without a GPU this takes less than a minute and tests only the host side. With one it takes 15 minutes or more the first time, 12 GB of GPU memory and 10 GB on the host.

- With all stages on the CPU, the corrections are those of the CPU decoder bit for bit. On the GPU, every schedule gives the same corrections.
- OSD and the greedy descent equal the CPU code bit for bit, and BP a reference with the same order of the checks.
- With weights for each shot, the words, their order and the votes are those of `Ensemble.candidates` bit for bit, with BP in float32 and the same order of the checks.
- The estimator equals `tests/gpu/estimator_model.py`, its rules in plain Python, in every word, class and decision. The CPU estimator leaves the order of equal costs to the C++ library, so it cannot be followed bit for bit.
- An allocation that fails, wherever it is in a call, changes no result.

To compare failure rates with the CPU, use the same samples and enough of them: at p = 0.3 % on the [[144,12,12]] code, differences of a few per cent need 20 million shots or more.
