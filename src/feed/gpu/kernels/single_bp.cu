// BP for single shots of the ensemble: the runs of bp_tasks.cu, bit for bit, for a kernel that waits for its shot
// and in which a run can go on from a run of the same or of another launch. Compiled after bell.cu and bp_tasks.cu, see
// ../single_ensemble.py.
//
// The host may be wrong about the patience of a run that starts ahead of need, and may change it while the run goes on.
// So a run also tells for which values its result holds.
//
// One run has a processor for itself, so nothing hides the time of its loads. The tables are copied to shared memory
// before the bell as far as there is room, else the next task is loaded during the one before. A read from the
// memory of the host takes as long as several layers, so a block of single_osd.cu does these reads for the orders.
//
// Defined by single_ensemble.py, besides what bp_tasks.cu needs: NEAR_TABLES and NEAR_CHECKS, whether the edges
// and tasks, and the checks of the tasks, are in shared memory; EDGE_BYTES, of the table.

#define RUNS_BITS 6  // as in single_ensemble.cpp
#define LOOK 100  // ns between two looks: a block that sleeps leaves the processor to the others

// What the host gets of a run, REPORT words, each with the number of the round above it, like those of `mail` and
// `hard`: so the host sees what has arrived, and nothing here has to wait for that.
enum { kIterations, kResidual, kHash, kHash2, kBefore, kStalled, kCancelled, REPORT = 8 };

struct BPJob {  // the layout is repeated in single_ensemble.py
    // tables, as in bp_tasks.cu
    const Warp* warps; const Task* tasks; const Places* edges; const u16* task_check;
    const u32* slot_checks; const int* slot_column; const u64* slot_key;
    const REAL* run_llr; const REAL* run_gamma; const uint2* run_memory;
    // of the launch, on the host
    const u64* mail;         // [MAIL] `first_order` to `syndrome` below, and the syndrome of the whole problem
    // [lanes][REPORT]: iterations, negative if not converged; checks that the hard decision violates; hash of the hard
    // decision without the fixed columns; the most iterations without progress, before the last one, and those at the
    // end; whether it was cancelled
    u64* report;
    // on the GPU
    u32* mail_here;          // [MAIL]
    const int* first_order;  // [lanes] patience, 0: none; negative: cancelled
    const u64* order;        // [lanes] number of the launch << 32 | what the host wants by now; or of a launch before
    const int* run;          // [lanes]
    const int* from;         // [lanes] the row of the run to go on from, -1: none
    const u32* from_number;  // [lanes] the launch of that run
    const u32* runs;         // lanes that have a run in this round, and above the RUNS_BITS lowest bits its number
    const u8* syndrome;      // [M + FIXED]
    char* scratch;           // [blocks][STATE]
    // by row, one for each lane of all launches in flight
    POSTERIOR* posterior;    // [rows][N] at the end of a run, if CHAINS
    u32* done;               // [rows] 4 * number of the launch + 0: failed, 1: converged, 2: cancelled
    u64* hard;               // [rows][ALL_WORDS] on the host
    REAL* reliability;       // [rows][ALL]
    u32* taken;              // [lanes] the last launch in which a block has taken the lane, after its first one
    u64* size;               // number of the launch << 32 | runs, for the searches
    u32* here;               // [blocks] on the host: the last launch whose block is on the GPU
    Bell* bell; Relay* relay; long long serial;  // see rounds.cu; of a round before the first one
    int first_row, step;     // block b does lane b, and then those from `step` on that no other one has taken
    u32 launch;
    int limit;
    REAL scaling;
};

__device__ __forceinline__ u32 fresh(const u32& x) { return *(const volatile u32*)&x; }
__device__ __forceinline__ u64 fresh(const u64& x) { return *(const volatile u64*)&x; }

/// By all threads of a block, many loads at once.
template <typename T>
__device__ __forceinline__ void copy(T* __restrict__ to, const T* __restrict__ from, int count) {
    constexpr int AT_ONCE = 8;
    for (int i = threadIdx.x; i < count; i += AT_ONCE * THREADS) {
        T x[AT_ONCE];
#pragma unroll
        for (int k = 0; k < AT_ONCE; ++k)
            if (i + k * THREADS < count) x[k] = from[i + k * THREADS];
#pragma unroll
        for (int k = 0; k < AT_ONCE; ++k)
            if (i + k * THREADS < count) to[i + k * THREADS] = x[k];
    }
}

/// The posteriors at the start of a run.
template <typename T>
__device__ __forceinline__ void set_start(const Posterior& posterior, Field* field, const T* __restrict__ start) {
    constexpr int MANY = 2 * AT_ONCE;
    for (int v = threadIdx.x; v < N; v += MANY * THREADS) {
        REAL x[MANY];
#pragma unroll
        for (int k = 0; k < MANY; ++k) x[k] = (REAL)start[min(v + k * THREADS, N - 1)];
#pragma unroll
        for (int k = 0; k < MANY; ++k) {
            const int u = v + k * THREADS;
            if (u >= N) break;
            *posterior.at(u) = (POSTERIOR)x[k];
            if (MEMORY) field[u] = (Field)x[k];
        }
    }
}

struct Step {  // what a thread needs for a task
    Edges edges;
    Message last;
    Task task;
};

extern "C" __global__ __launch_bounds__(THREADS, TOGETHER) void bp_single(const BPJob job) {
    __shared__ u32 unsatisfied[M / 32 + 1];
    __shared__ int sum, stopped;
    __shared__ u32 on_the_way[2];
    __shared__ u32 word[ALL_WORDS];
    __shared__ u64 hash;
#if ROOM > MOST_SHARED
    extern __shared__ __align__(16) u64 near[];
#else
    __shared__ __align__(16) u64 near[ROOM / 8];
#endif
    const int t = threadIdx.x;
    if (t == 0) *(volatile u32*)&job.here[blockIdx.x] = job.launch;
    const long long since = time_ns();
    long long serial = job.serial;
    char* const far = job.scratch + (size_t)blockIdx.x * STATE;
    const Posterior posterior = {(POSTERIOR*)near, (POSTERIOR*)(far + AT_FAR_POSTERIORS) - TIER};
    const Warp my = job.warps[t / 32];
    Sizes* const sizes = ARRAY(Sizes, MESSAGES);
    PART* const parts = (PART*)(sizes + SIZES) + my.parts * 32 + t % 32;
    PairOfSums* const history = ARRAY(PairOfSums, SUMS);
    Field* const field = ARRAY(Field, FIELD);
#if NEAR_TABLES
    u64* const tables = (u64*)((char*)near + AT_TABLES);
    copy(tables, (const u64*)job.edges, EDGE_BYTES / 8);
    copy(tables + EDGE_BYTES / 8, (const u64*)job.tasks, THREADS / 32 * TASKS);
    const Places* const my_edges = (const Places*)tables + (size_t)my.edges * 32 + t % 32;
    const Task* const program = (const Task*)(tables + EDGE_BYTES / 8) + t / 32 * TASKS;
#else
    const Places* const __restrict__ my_edges = job.edges + (size_t)my.edges * 32 + t % 32;
    const Task* const __restrict__ program = job.tasks + t / 32 * TASKS;
#endif
#if NEAR_CHECKS
    u16* const task_check = (u16*)((char*)near + AT_CHECKS);
    copy((u64*)task_check, (const u64*)job.task_check, THREADS * TASKS / 4);
#else
    const u16* const __restrict__ task_check = job.task_check;
#endif
    // Most likely the next ones are the first runs of a shot.
    while (set_start(posterior, field, job.run_llr + (size_t)blockIdx.x * N),
           next_round<MAIL, THREADS>(job.bell, job.relay, serial, since, nullptr, job.mail, job.mail_here)) {
        const u32 number = number_of(serial);
        const u64 mark = (u64)number << 32;
        const u32* const __restrict__ slot_checks = job.slot_checks;
        const u8* const syndrome = job.syndrome;
        const REAL scaling = job.scaling;

        // A block without a run may come so late that the next round has begun. Then it has nothing to do either.
        const u32 known = fresh(*job.runs);
        const int runs = known >> RUNS_BITS == number << RUNS_BITS >> RUNS_BITS ? known & ((1u << RUNS_BITS) - 1) : 0;
        if (blockIdx.x == 0 && t == 0) *(volatile u64*)job.size = mark | (u32)runs;
        for (int lane = blockIdx.x, next = job.step; lane < runs;) {
            const int run = job.run[lane], from = job.from[lane];
            const size_t row = job.first_row + lane;
            const u64* const order = job.order + lane;
            u64* const report = job.report + lane * REPORT;
            const auto wanted = [&](u64 order, int before) { return order >> 32 == number ? (int)(u32)order : before; };
            const REAL* const __restrict__ llr = job.run_llr + (size_t)run * N;
            const REAL* const __restrict__ gamma = job.run_gamma + (size_t)run * N;
            const uint2* const __restrict__ memory = job.run_memory + (size_t)run * COLUMN_PAIRS;
            if (t == 0) {
                stopped = wanted(fresh(*order), job.first_order[lane]);
                if (from >= 0 && stopped >= 0) {
                    const u32 number = job.from_number[lane];
                    for (u32 last; (last = fresh(job.done[from]) >> 2) != number && stopped >= 0;) {
                        __nanosleep(LOOK);
                        // The row may have another run already, as nobody needs this one any more. The order that says
                        // so comes from the kernel for the searches, and that one may not be there.
                        stopped = is_later(last, number) ? -1 : wanted(fresh(*order), stopped);
                    }
                    if ((fresh(job.done[from]) & 3) == 2) stopped = -1;
                    __threadfence();
                }
            }
            __syncthreads();
            int patience = stopped;
            bool cancelled = patience < 0;
            __syncthreads();
            u32 hard[HARD_WORDS] = {};
            int iteration = 0, fewest = M + 1, progress = 0, before = 0, stalled = 0;
            bool converged = false;
            if (!cancelled) {
                for (int w = t; w <= M / 32; w += THREADS) unsatisfied[w] = syndrome_word(syndrome, w);
                if (from >= 0)
                    set_start(posterior, field, job.posterior + (size_t)from * N);
                else if (lane != blockIdx.x || run != lane)
                    set_start(posterior, field, llr);
                if (t == 0 && NONE > N) {  // the last pair has only one column
                    *posterior.at(N) = (POSTERIOR)0;
                    if (MEMORY) field[N] = (Field)0;
                }
                // What a thread without an edge reads: no message changes it.
                if (t == 0) *posterior.at(NONE) = (POSTERIOR)__int_as_float(0x7f800000);
                // From the highest bit, the syndrome of the check of each task, for the first thread of the check.
                u32 odd[TASKS / 32 + 1] = {};
                __syncthreads();
                for (int k = 0; k < TASKS; k += AT_ONCE) {
                    u16 c[AT_ONCE];  // checks, or M, whose bit is 0
#pragma unroll
                    for (int q = 0; q < AT_ONCE; ++q)
                        c[q] = k + q < TASKS ? task_check[t / 32 * (TASKS * 32) + (k + q) * 32 + t % 32] : M;
#pragma unroll
                    for (int q = 0; q < AT_ONCE; ++q)
                        odd[(k + q) / 32 % (TASKS / 32 + 1)] |=
                            (unsatisfied[c[q] >> 5] >> (c[q] & 31)) << 31 >> ((k + q) & 31);
                }
                if (t == 0) on_the_way[0] = 0;
                bool stop = false;
                do {
                    // By a thread whose warp has little to do, and used at the end of the iteration.
                    const u64 asked = t == THREADS - 1 ? fresh(*order) : 0;
#if MEMORY && HALVES
                    for (int i = t; i < COLUMN_PAIRS; i += AT_ONCE * THREADS) {
                        uint2 w[AT_ONCE];
                        u32 f[AT_ONCE];
#pragma unroll
                        for (int k = 0; k < AT_ONCE; ++k) {
                            const int u = min(i + k * THREADS, COLUMN_PAIRS - 1);
                            w[k] = memory[u], f[k] = ((const u32*)field)[u];
                        }
#pragma unroll
                        for (int k = 0; k < AT_ONCE; ++k) {
                            const int u = i + k * THREADS;
                            if (u >= COLUMN_PAIRS) break;
                            u32& x = *posterior.pair(u);
                            const __half2 past = halves_of(x), from = halves_of(w[k].x);
                            const __half2 next = __hfma2(halves_of(w[k].y), __hsub2(past, from), from);
                            x = word_of(__hadd2(past, __hsub2(next, halves_of(f[k]))));
                            ((u32*)field)[u] = word_of(next);
                        }
                    }
#elif MEMORY
                    for (int v = t; v < N; v += AT_ONCE * THREADS) {
                        REAL w[AT_ONCE], g[AT_ONCE], f[AT_ONCE], x[AT_ONCE];
#pragma unroll
                        for (int k = 0; k < AT_ONCE; ++k) {
                            const int u = min(v + k * THREADS, N - 1);
                            w[k] = llr[u], g[k] = gamma[u], f[k] = field[u], x[k] = (REAL)*posterior.at(u);
                        }
#pragma unroll
                        for (int k = 0; k < AT_ONCE; ++k) {
                            const int u = v + k * THREADS;
                            if (u >= N) break;
                            const REAL next = w[k] + g[k] * (x[k] - w[k]);
                            *posterior.at(u) = (POSTERIOR)(x[k] + (next - f[k]));
                            field[u] = next;
                        }
                    }
#endif
                    u32 violated = 0;
                    const Places* here = my_edges;
                    PART* part = parts;
                    int groups = my.groups, log = my.log, size = my.size;
                    // All that a task needs is loaded at once, and each task tells where the next one has its messages.
                    const auto load_step = [&](Step& step, int k) {
                        step.task = program[k];
                        load(step.edges, here, groups);
                        if (iteration > 0) step.last.sizes = sizes[size + (t % 32 >> log)], step.last.part = *part;
                    };
                    Step now;
                    load_step(now, 0);
                    __syncthreads();
                    for (int k = 0; k < my.tasks; ++k) {
                        Sizes* const my_sizes = sizes + size + (t % 32 >> log);
                        PART* const my_part = part;
                        const int split = log;
                        const Task task = now.task;
                        here += 32 * groups;
                        if (task.kind != 255) part += 32;
                        groups = task.next_groups, log = task.next_log, size = task.next_size;
                        Step next;
                        if (!NEAR_TABLES && k + 1 < my.tasks) load_step(next, k + 1);
                        const u32 bit = odd[k >> 5] << (k & 31);
                        switch (task.kind) {
#define ONE(KIND, W)                                                                                                   \
        case KIND:                                                                                                     \
            violated +=                                                                                                \
                update<W>(now.edges, split, my_sizes, my_part, now.last, iteration > 0, bit, scaling, posterior);      \
            break;
                            KINDS(ONE)
                            default: break;  // nothing to do in these layers
                        }
#pragma unroll 1
                        for (int layers = task.layers; layers > 0; --layers) __syncthreads();
                        if (NEAR_TABLES && k + 1 < my.tasks) load_step(next, k + 1);
                        now = next;
                    }
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) violated += __shfl_xor_sync(FULL, violated, o);
                    const int turn = iteration & 1;
                    if (t % 32 == 0) atomicAdd(&on_the_way[turn], violated);
                    if (t == 0) on_the_way[!turn] = 0;
                    if (t == THREADS - 1) stopped = wanted(asked, patience);
                    // The signs of the posteriors, and the sums of them; those of the next stretch are loaded before
                    // this one is added.
                    u32 flips[HARD_WORDS];  // the columns whose bit changed, few of them
                    constexpr int SOME = NEAR_SUMS ? 2 : AT_ONCE;  // most threads have few pairs
                    PairOfSums sum[SOME], later[SOME];
                    const auto load_sums = [&](int i, PairOfSums (&sum)[SOME]) {
#pragma unroll
                        for (int k = 0; k < SOME; ++k) {
                            const int u = i + k * THREADS;
                            sum[k] = u < COLUMN_PAIRS && iteration ? history[u] : PairOfSums{};
                        }
                    };
                    load_sums(t, sum);
                    for (int w = 0, i = t; w < HARD_WORDS; ++w) {
                        u32 is = 0;
                        for (int half = 0; half < 16; half += SOME, i += SOME * THREADS) {
                            if (i >= COLUMN_PAIRS) break;
                            load_sums(i + SOME * THREADS, later);
#pragma unroll
                            for (int k = 0; k < SOME; ++k) {
                                const int u = i + k * THREADS;
                                if (u < COLUMN_PAIRS) {
                                    is |= signs_of_pair(posterior, u) >> (half + k);
                                    history[u] = added(sum[k], posterior, u);
                                }
                            }
#pragma unroll
                            for (int k = 0; k < SOME; ++k) sum[k] = later[k];
                        }
                        flips[w] = is ^ hard[w];
                        hard[w] = is;
                    }
                    u32 rows[AT_ONCE_FLIPS][DEGREE_WORDS];
                    int found = next_flips(flips, slot_checks, rows, t);
                    while (true) {
#pragma unroll
                        for (int q = 0; q < AT_ONCE_FLIPS; ++q)
                            if (q < found)
                                for (int j = 0; j < 2 * DEGREE_WORDS; ++j) {
                                    const u32 c = j & 1 ? rows[q][j / 2] >> 16 : rows[q][j / 2] & 0xffff;
                                    if (c < M) atomicXor(&unsatisfied[c >> 5], 1u << (c & 31));
                                }
                        if (found < AT_ONCE_FLIPS) break;
                        found = next_flips(flips, slot_checks, rows, t);
                    }
                    ++iteration;
                    __syncthreads();
                    u32 wrong = 0;
                    for (int w = t; w <= M / 32; w += THREADS) wrong |= unsatisfied[w];
                    const int met = on_the_way[turn];
                    patience = stopped;
                    converged = !__syncthreads_or(wrong);
                    if (met < fewest) fewest = met, progress = iteration;
                    before = max(before, stalled);
                    stalled = iteration - progress;
                    stop = iteration >= job.limit || (patience > 0 && stalled >= patience);
                    cancelled = !converged && !stop && patience < 0;
                } while (!converged && !stop && !cancelled);
            }

            if (!cancelled) {
                for (int w = t; w < ALL_WORDS; w += THREADS) word[w] = 0;
                if (t == 0) hash = 0, sum = 0;
                u32 residual = 0;
                for (int w = t; w <= M / 32; w += THREADS) residual += __popc(unsatisfied[w]);
                __syncthreads();
                if (residual) atomicAdd((u32*)&sum, residual);
                if (CHAINS)
                    for (int v = t; v < N; v += THREADS) job.posterior[row * N + v] = *posterior.at(v);
                if (converged) {
                    u64 mine = 0;
                    for (int w = 0; w < HARD_WORDS; ++w)
                        for (u32 bits = hard[w]; bits; bits &= bits - 1) {
                            const int v = slot_of_bit(t, w, __ffs(bits) - 1), column = job.slot_column[v];
                            atomicOr(&word[column >> 5], 1u << (column & 31));
                            mine ^= job.slot_key[v];
                        }
                    if (mine) atomicXor(&hash, mine);
                    for (int k = t; k < FIXED; k += THREADS) {
                        const int column = job.slot_column[N + k];
                        if (syndrome[M + k]) atomicOr(&word[column >> 5], 1u << (column & 31));
                    }
                    __syncthreads();
                    for (int w = t; w < ALL_WORDS; w += THREADS) job.hard[row * ALL_WORDS + w] = mark | word[w];
                } else {
                    REAL* const reliability = job.reliability + row * ALL;
                    const HISTORY* const sums = (const HISTORY*)history;
                    for (int v = t; v < N; v += THREADS)
                        reliability[job.slot_column[v]] = (REAL)sums[v] * (1 / SUM_UNIT);
                    for (int k = t; k < FIXED; k += THREADS)
                        reliability[job.slot_column[N + k]] = syndrome[M + k] ? (REAL)-1e30 : (REAL)1e30;
                    __syncthreads();
                }
            }
            const auto tell = [&] {
                if (t >= kCancelled + 1) return;
                const u32 values[] = {(u32)(converged ? iteration : -iteration), (u32)sum, (u32)hash, (u32)(hash >> 32),
                                      (u32)before, (u32)stalled, cancelled};
                *(volatile u64*)&report[t] = mark | values[t];
            };
            if (t == 0) {  // while the round cannot be over yet
                while (next < runs && atomicExch(&job.taken[next], number) == number) ++next;
                stopped = next;
            }
            if (converged) tell();  // first, as the host is waiting for it; for a failed run the search is
            __threadfence();
            __syncthreads();
            if (t == 0) *(volatile u32*)&job.done[row] = number << 2 | (cancelled ? 2 : converged);
            if (!converged) tell();
            __syncthreads();
            lane = stopped, next = lane + 1;
            __syncthreads();
        }
    }
}
