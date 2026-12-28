// BP for single shots of the ensemble if the posteriors do not fit into the shared memory of a processor: the runs
// of bp_team.cu, bit for bit, by one team of all blocks, which waits for its shot like bp_single. Compiled after
// bell.cu, the first part of bp_team.cu and rounds.cu, see ../single_ensemble.py. What the host gives and gets is as in
// single_bp.cu, where it is explained.
//
// The first block does what concerns the whole team: it gives runs to the free lanes, looks for new orders of the host
// in every iteration, and reports.

#define RUNS_BITS 6  // as in single_ensemble.cpp

enum { kIterations, kResidual, kHash, kHash2, kBefore, kStalled, kCancelled, REPORT = 8 };

struct TeamJob {  // the layout is repeated in single_ensemble.py
    // tables, as in bp_team.cu
    const u8* step_flags; const u16* tasks; const uint4* rows; const u16* step_check; const u32* column_checks;
    const u64* column_key; const int* fixed_column; const One* run_weight; const Term* run_terms;
    // as in BPJob, but scratch is one for all blocks, and posterior is [rows][N] with the numbers of bp_team.cu
    const u64* mail; u64* report;
    u32* mail_here; const int* first_order; const u64* order; const int* run; const int* from; const u32* from_number;
    const u32* runs; const u8* syndrome; char* scratch;
    One* posterior; u32* done; u64* hard; float* reliability; u32* taken; u64* size;
    u32* here; Bell* bell; Relay* relay; long long serial;
    int first_row, step;
    u32 launch;
    int limit;
    float scaling;
    u32* teams;  // at work, in all groups
};

struct Crew {
    Team team;
    int patience[LANES];  // what the host wants by now, negative: cancelled
    u32 more;             // whether runs wait for a free lane
    u32 ready;            // whether one of them can start
};

struct Lane {  // what a block knows of a lane, in shared memory: registers are short in the updates
    int lane;  // of the round, -1: none
    int run, iteration, fewest, progress, patience, before, stalled;
    bool begins, ended, converged;
    __device__ __forceinline__ bool is_cancelled(int limit) const {
        return !converged && iteration < limit && patience < 0;
    }
};

/// Whether run `lane` of a round can start: 1; 0: not yet, as the run that it goes on from is at work; -1: not needed.
__device__ int can_start(const TeamJob& job, int lane, u32 number, int& patience) {
    const u64 order = fresh(job.order[lane]);
    patience = order >> 32 == number ? (int)(u32)order : job.first_order[lane];
    if (patience < 0) return -1;
    const int from = job.from[lane];
    if (from < 0) return 1;
    const u32 wanted = job.from_number[lane], done = fresh(job.done[from]);
    // The row may have another run already, as nobody needs this one any more.
    if (done >> 2 != wanted) return is_later(done >> 2, wanted) ? -1 : 0;
    __threadfence();  // before its posteriors are read
    return (done & 3) == 2 ? -1 : 1;
}

__shared__ Shared shared;
__shared__ u16 my_tasks[STEPS][WARPS];
__shared__ u8 flags[STEPS];
__shared__ u32 given[STEPS / 16 + 1][THREADS];  // the syndromes of the checks of 16 steps, twice for two lanes

/// The updates of an iteration, all layers. Returns the violated checks of two lanes. Inlined it is no faster.
__device__ __noinline__ u32 update_all(Team& team, u32& met, int seat, u32 old, float scaling,
                                       const uint4* __restrict__ rows, Record* records, Sizes* all_sizes,
                                       Two* posterior) {
    const int t = threadIdx.x, p = t / PAIRS;
    u32 meetings = met;
    const auto sizes_of_check = [&](int k, int log) {  // at the first place of the check
        return all_sizes + (size_t)(k * SEATS + (seat & -(1 << log))) * PAIRS;
    };
    const auto fetch = [&](Work& work, int k) {
        const int task = my_tasks[k][t / 32];
        load(work, 4 * (task & 15), rows + (size_t)(k * SEATS + seat) * (WIDTH / 4),
             sizes_of_check(k, task >> 4 & 15), records + (size_t)k * (SEATS * PAIRS));
    };
    Work work;
    fetch(work, 0);
    meet(team, meetings);  // even if nothing has changed since the last one: the loads take that long, and without it
                           // the iterations took a tenth longer
    u32 violated = 0;  // two counts of 16 bits
    for (int k = 0; k < STEPS; ++k) {
        const int flag = flags[k], task = my_tasks[k][t / 32], log = task >> 4 & 15;
        if (task) {
            const u32 bit = given[k / 16][t] >> (2 * (k % 16)), odd = (bit << 15 & 0x8000) | bit >> 1 << 31;
            Sizes* const sizes = sizes_of_check(k, log);
            Record* const record = records + (size_t)k * (SEATS * PAIRS);
            switch (4 * (task & 15)) {
#define CASE(W) \
    case W: \
        violated += update<W>(work, log, task >> 8, flag & 2, old, odd, scaling, sizes, record, posterior, shared, \
                              p) >> 15 & ONES; \
        break;
                WIDTHS(CASE)
            }
        } else if (flag & 2) {
            __syncthreads();
        }
        // While the blocks wait for each other, all is on the way but the posteriors that this layer changes.
        if (k + 1 < STEPS) fetch(work, k + 1);
        if (flag & 1) arrive(team, meetings);
        if (k + 1 < STEPS) {
            const int next = my_tasks[k + 1][t / 32];
            load_posteriors<WIDTH>(work, next >> 8, next & 15, posterior);
        }
        if (flag & 1) wait(team, meetings);
        else if (flag & 2) __syncthreads();  // before the next step writes its parts of the checks
    }
    met = meetings;
    return violated;
}

extern "C" __global__ __launch_bounds__(THREADS, TOGETHER) void bp_single(const TeamJob job) {
    __shared__ u32 any, more;
    __shared__ Lane lanes[LANES];  // thread l keeps lane l
    __shared__ int met[LANES], wrong[LANES];
#if NEAR_HARD
    __shared__ u32 hard_bits[MY_BATCHES][THREADS];  // signs of the columns of a batch, for two lanes
#endif
    const int t = threadIdx.x, pair = t % PAIRS, p = t / PAIRS;
    const int member = blockIdx.x, seat = member * PLACES + p, me = member * THREADS + t;
    const bool leads = me == 0;
    if (t == 0) *(volatile u32*)&job.here[member] = job.launch;
    const long long since = time_ns();
    long long serial = job.serial;
    Crew& crew = *(Crew*)job.scratch;
    Team& team = crew.team;
    char* next_array = job.scratch + ROUND_UP(sizeof(Crew));
    const auto array = [&](size_t bytes) {
        char* const here = next_array;
        next_array += ROUND_UP(bytes);
        return here;
    };
    One* const posteriors = (One*)array(sizeof(One) * (N + 36) * LANES);          // [N + 36][LANES]
    One* const sums = (One*)array(sizeof(One) * N * LANES);                      // [N][LANES], as the next one
    One* const fields = (One*)array(MEMORY * sizeof(One) * N * LANES);
    // both [STEPS][SEATS][PAIRS]
    Record* const records = (Record*)array(sizeof(Record) * STEPS * SEATS * PAIRS) + seat * PAIRS + pair;
    Sizes* const all_sizes = (Sizes*)array(sizeof(Sizes) * STEPS * SEATS * PAIRS) + pair;
    u32* const unsatisfied = (u32*)array(4 * BITMAP * LANES);                     // [BITMAP][LANES], a bit per check
    u32* const words = (u32*)array(4 * WORDS * LANES);                            // [LANES][WORDS], of converged runs
#if NEAR_HARD
    u32* const hard = &hard_bits[0][t];
    constexpr size_t NEXT_BATCH = THREADS;
#else
    constexpr size_t NEXT_BATCH = TEAM * THREADS;
    u32* const hard = (u32*)array(4 * MY_BATCHES * NEXT_BATCH) + me;
#endif
    const int first_batch = member * WARPS + t / 32;
    /// Column k of batch b for this thread, or one that is not less than N.
    const auto column_of = [&](int b, int k) { return (size_t)b * BATCH + k * NEAR + p % NEAR; };
#define ALL_BATCHES for (int i = 0, b = first_batch; b < BATCHES; ++i, b += TEAM * WARPS)
#define EVERY(k) UNROLL (int k = 0; k < AT_ONCE; ++k)
    Two* const posterior = (Two*)posteriors + pair;
    Two* const sum = (Two*)sums + pair;
    [[maybe_unused]] Two* const field = (Two*)fields + pair;
    const u8* const syndrome = job.syndrome;  // not __restrict__: every round brings another one

    // so that the compiler knows that they do not change, and the loads may stay in the cache of the processor
    const uint4* const __restrict__ rows = job.rows;
    const u16* const __restrict__ step_check = job.step_check;
    const u32* const __restrict__ column_checks = job.column_checks;
    const One* const __restrict__ run_weight = job.run_weight;
    const Term* const __restrict__ run_terms = job.run_terms;

    for (int k = t; k < STEPS; k += THREADS) flags[k] = job.step_flags[k];
    for (int k = t; k < STEPS * WARPS; k += THREADS)
        my_tasks[k / WARPS][k % WARPS] = job.tasks[(k / WARPS * TEAM + member) * WARPS + k % WARPS];
    if (leads) {
        team.arrived = 0;
        for (int l = 0; l < LANES; ++l)
            team.lane[l] = -1, team.wrong[l] = team.met[0][l] = team.met[1][l] = 0, team.hash[l] = 0;
        __threadfence();
        atomicExch(&team.launch, job.launch);
    } else if (t == 0) {
        while (fresh(team.launch) != job.launch) {}
    }
    u32 meetings = 0;
    int turn = 0;

    /// The posteriors of a lane at the start of a run, but for the fixed columns.
    const auto set_start = [&](int h, int run, const One* start) {
        const int l = 2 * pair + h;
        const One* const weight = run_weight + (size_t)run * N;
        ALL_BATCHES {
            u32& signs = hard[i * NEXT_BATCH];
            signs &= h ? 0xffff : 0xffff0000u;
            One x[AT_ONCE], weights[AT_ONCE];
            EVERY(k) {
                const size_t v = min(column_of(b, k), (size_t)N - 1);
                x[k] = start[v], weights[k] = FIXED ? weight[v] : one(0);
            }
            EVERY(k) {
                const size_t v = column_of(b, k);
                if (v >= N) continue;
                const bool known = FIXED && number(weights[k]) == KNOWN;
                if (!known) posteriors[v * LANES + l] = x[k];
                if (MEMORY) fields[v * LANES + l] = known ? weights[k] : x[k];
            }
        }
        if (seat < 32)  // for no edge
            posteriors[(size_t)(ROUND_UP_4(N) + seat) * LANES + l] = one(__int_as_float(0x7f800000));
    };
    /// Most likely the next ones are the first runs of a shot.
    const auto expect_first_runs = [&] {
        UNROLL (int h = 0; h < 2; ++h) {
            const int run = min(2 * pair + h, RUNS - 1);
            set_start(h, run, run_weight + (size_t)run * N);
        }
    };

    while (expect_first_runs(),
           next_round<MAIL, THREADS>(job.bell, job.relay, serial, since, job.teams, job.mail, job.mail_here)) {
        const u32 round = number_of(serial);
        const u64 mark = (u64)round << 32;
        // no block can miss a round, as the others wait for it
        const int runs = fresh(*job.runs) & ((1u << RUNS_BITS) - 1);
        if (leads) *(volatile u64*)job.size = mark | (u32)runs, atomicAdd(job.teams, 1u);
        const auto tell = [&](int lane, int iterations, u32 residual, u64 hash, int before, int stalled,
                              bool cancelled) {
            const u32 values[] = {(u32)iterations, residual, (u32)hash, (u32)(hash >> 32), (u32)before, (u32)stalled,
                                  cancelled};
            const auto finish = [&] {
                __threadfence();
                *(volatile u32*)&job.done[job.first_row + lane] = round << 2 | (cancelled ? 2 : iterations > 0);
            };
            if (iterations <= 0) finish();  // first, as the search is waiting for it; for a converged run the host is
            UNROLL (int k = 0; k < kCancelled + 1; ++k)
                *(volatile u64*)&job.report[(size_t)lane * REPORT + k] = mark | values[k];
            if (iterations > 0) finish();
        };
        for (int first = 0; first < STEPS; first += 16) {
            u32 c[16], bits = 0;
            UNROLL (int k = 0; k < 16; ++k) c[k] = first + k < STEPS ? step_check[(first + k) * SEATS + seat] : M;
            UNROLL (int k = 0; k < 16; ++k) bits |= (u32)(syndrome[min(c[k], M - 1u)] != 0 && c[k] < M) << 2 * k;
            given[first / 16][t] = 3 * bits;
        }

        bool prepared = true;
        if (t < LANES) lanes[t] = {-1, 0, 0, 0, 0, 0, 0, 0, false, true, false};
        int next = 0;        // of the first block: the first run that has no lane yet
        bool waits = false;  // of the first block: a run waits for another one, and there is a free lane
        while (true) {
            // Runs for the free lanes, by the first block
            meet(team, meetings);
            if (leads) {
                waits = false;
                for (int l = 0; l < LANES && !waits; ++l)
                    while (fresh(team.lane[l]) < 0 && next < runs) {
                        int wanted;
                        const int state = can_start(job, next, round, wanted);
                        waits = state == 0;
                        if (waits) break;
                        if (state > 0) crew.patience[l] = wanted, team.lane[l] = next;
                        else tell(next, 0, 0, 0, 0, 0, true);
                        ++next;
                    }
                crew.more = next < runs;
            }
            meet(team, meetings);
            if (t == 0) more = fresh(crew.more), any = 0;
            __syncthreads();
            if (t < LANES) {
                Lane& mine = lanes[t];
                mine.begins = false;
                if (mine.ended) {
                    mine = {fresh(team.lane[t]), 0, 0, M + 1, 0, 0, 0, 0, false, true, false};
                    if (mine.lane >= 0) {
                        mine.run = job.run[mine.lane], mine.patience = fresh(crew.patience[t]);
                        mine.begins = true, mine.ended = false;
                    }
                }
                if (mine.lane >= 0) any = 1;
            }
            __syncthreads();
            UNROLL (int h = 0; h < 2; ++h) {
                const int l = 2 * pair + h;
                if (!lanes[l].begins) continue;
                const int run = lanes[l].run;
                int count = 0;
                for (int w = seat; w < BITMAP; w += SEATS) {
                    u32 bits = 0;
                    UNROLL (int b = 0; b < 32; ++b)
                        if (32 * w + b < M) bits |= (u32)(syndrome[32 * w + b] != 0) << b;
                    unsatisfied[w * LANES + l] = bits;
                    count += __popc(bits);
                }
                if (count) atomicAdd(&team.wrong[l], count);
                const int from = job.from[lanes[l].lane];
                if (!prepared || run != l || from >= 0)
                    set_start(h, run, from >= 0 ? job.posterior + (size_t)from * N : run_weight + (size_t)run * N);
                for (int w = seat; w < WORDS; w += SEATS) words[l * WORDS + w] = 0;
                for (int k = seat; k < FIXED; k += SEATS) {
                    const One x = one(syndrome[M + k] ? -1.f : 1.f);  // of these only the sign matters
                    posteriors[(size_t)job.fixed_column[k] * LANES + l] = x;
                }
            }
            prepared = false;
            if (MEMORY && FIXED) meet(team, meetings);  // the values of these columns are from other blocks
            __syncthreads();
            if (!any) {
                if (!more) break;
                if (t == 0) __nanosleep(200);  // the runs that others go on from are at work
                continue;
            }

            bool some_ended;
            do {  // Iterations until a lane ends. A thread without lanes goes through the same steps, for the shuffles.
#if MEMORY
                {
                    const Term* const terms[2] = {run_terms + (size_t)lanes[2 * pair].run * N,
                                                  run_terms + (size_t)lanes[2 * pair + 1].run * N};
                    ALL_BATCHES
#pragma unroll 1
                        for (int half = 0; half < AT_ONCE; half += AT_ONCE / 2) {  // for lack of registers
                            Two x[AT_ONCE / 2], f[AT_ONCE / 2];
                            Term a[AT_ONCE / 2], c[AT_ONCE / 2];
                            UNROLL (int k = 0; k < AT_ONCE / 2; ++k) {
                                const size_t v = min(column_of(b, half + k), (size_t)N - 1);
                                x[k] = posterior[v * PAIRS], f[k] = field[v * PAIRS];
                                a[k] = terms[0][v], c[k] = terms[1][v];
                            }
                            UNROLL (int k = 0; k < AT_ONCE / 2; ++k) {
                                const size_t v = column_of(b, half + k);
                                if (v >= N) continue;
                                const Two next = remembered(x[k], weights_of(a[k], c[k]), gammas_of(a[k], c[k]));
                                posterior[v * PAIRS] = sum_of(x[k], sum_of(next, flipped(f[k], SIGNS)));
                                field[v * PAIRS] = next;
                            }
                        }
                }
#endif
                const u32 old = (lanes[2 * pair].iteration ? 0xffffu : 0) |
                                (lanes[2 * pair + 1].iteration ? 0xffff0000u : 0);
                u32 violated = update_all(team, meetings, seat, old, job.scaling, rows, records, all_sizes, posterior);
                if (t < LANES) met[t] = wrong[t] = 0;
                if (member == 0 && t < LANES) team.met[!turn][t] = 0;  // read in the iteration before
                __syncthreads();
                const u64 asked = member == 0 && t < LANES && lanes[t].lane >= 0 ? fresh(job.order[lanes[t].lane]) : 0;
                {
                    UNROLL (int o = PAIRS; o < 32; o <<= 1) violated += __shfl_xor_sync(FULL, violated, o);
                    if (t % 32 < PAIRS) {
                        atomicAdd(&met[2 * pair], violated & 0xffff);
                        atomicAdd(&met[2 * pair + 1], violated >> 16);
                    }
                    // the sums of the posteriors, and the checks of the columns whose sign changed
                    int change[2] = {};
                    ALL_BATCHES {
                        u32 is = 0;
                        Two x[AT_ONCE], s[AT_ONCE];
                        EVERY(k) {
                            const size_t v = min(column_of(b, k), (size_t)N - 1);
                            x[k] = posterior[v * PAIRS], s[k] = old ? sum[v * PAIRS] : two(0, 0);
                        }
                        EVERY(k) {
                            const size_t v = column_of(b, k);
                            if (v >= N) continue;
                            sum[v * PAIRS] = with_units(of_lanes(s[k], old), x[k]);
                            is |= (signs_of(x[k]) >> 15 & ONES) << k;
                        }
                        u32& was = hard[i * NEXT_BATCH];
                        const u32 flips = is ^ was;
                        was = is;
                        for (u32 rest = flips; rest; rest &= rest - 1) {  // rare
                            const int bit = __ffs(rest) - 1, h = bit / 16;
                            const size_t v = column_of(b, bit % 16);
                            if (lanes[2 * pair + h].lane < 0) continue;
                            for (int j = 0; j < DEGREE_WORDS; ++j)
                                for (u32 both = column_checks[DEGREE_WORDS * v + j], q = 0; q < 2; ++q, both >>= 16) {
                                    const u32 c = both & 0xffff, one = 1u << (c & 31);
                                    if (c == M) continue;
                                    u32& word = unsatisfied[(c >> 5) * LANES + 2 * pair + h];
                                    change[h] += atomicXor(&word, one) & one ? -1 : 1;
                                }
                        }
                    }
                    UNROLL (int h = 0; h < 2; ++h)
                        if (change[h]) atomicAdd(&wrong[2 * pair + h], change[h]);
                }
                if (t == 0) any = 0;
                __syncthreads();
                if (t < LANES) {
                    if (wrong[t]) atomicAdd(&team.wrong[t], wrong[t]);
                    if (met[t]) atomicAdd(&team.met[turn][t], met[t]);
                    if (asked >> 32 == round) crew.patience[t] = (int)(u32)asked;
                }
                if (leads) {
                    int wanted;
                    crew.ready = waits && can_start(job, next, round, wanted) != 0;
                }
                meet(team, meetings);
                if (t < LANES && lanes[t].lane >= 0) {
                    Lane& mine = lanes[t];
                    const int seen = fresh(team.met[turn][t]);
                    mine.converged = fresh(team.wrong[t]) == 0;
                    mine.patience = fresh(crew.patience[t]);
                    ++mine.iteration;
                    if (seen < mine.fewest) mine.fewest = seen, mine.progress = mine.iteration;
                    mine.before = max(mine.before, mine.stalled);
                    mine.stalled = mine.iteration - mine.progress;
                    mine.ended = mine.converged || mine.iteration >= job.limit || mine.patience < 0 ||
                                 (mine.patience > 0 && mine.stalled >= mine.patience);
                    if (mine.ended) any = 1;
                }
                if (t == 0 && more && fresh(crew.ready)) any = 1;
                turn ^= 1;
                __syncthreads();
                some_ended = any;
                __syncthreads();
            } while (!some_ended);

            UNROLL (int h = 0; h < 2; ++h) {
                const int l = 2 * pair + h;
                const Lane& its = lanes[l];
                if (its.lane < 0 || !its.ended || its.is_cancelled(job.limit)) continue;
                const bool converged = its.converged;
                const size_t row = job.first_row + its.lane;
                const One* const weight = run_weight + (size_t)its.run * N;
                u64 mine = 0;
                ALL_BATCHES {
                    if (converged) {
                        for (u32 rest = hard[i * NEXT_BATCH] >> (16 * h) & 0xffff; rest; rest &= rest - 1) {
                            const size_t v = column_of(b, __ffs(rest) - 1);
                            atomicOr(&words[l * WORDS + v / 32], 1u << (v & 31));
                            mine ^= job.column_key[v];
                        }
                        if (!CHAINS) continue;
                    }
                    One x[AT_ONCE], s[AT_ONCE], weights[AT_ONCE];
                    EVERY(k) {
                        const size_t v = min(column_of(b, k), (size_t)N - 1);
                        if (CHAINS || FIXED) x[k] = posteriors[v * LANES + l];
                        if (FIXED) weights[k] = weight[v];
                        s[k] = sums[v * LANES + l];
                    }
                    EVERY(k) {
                        const size_t v = column_of(b, k);
                        if (v >= N) continue;
                        if (CHAINS) job.posterior[row * N + v] = x[k];
                        if (converged) continue;
                        float y = number(s[k]) * (1 / SUM_UNIT);
                        if (FIXED && number(weights[k]) == KNOWN) y = number(x[k]) < 0 ? -1e30f : 1e30f;
                        job.reliability[row * N + v] = y;
                    }
                }
                if (mine) atomicXor(&team.hash[l], mine);
            }
            meet(team, meetings);
            UNROLL (int h = 0; h < 2; ++h) {
                const int l = 2 * pair + h;
                const Lane& its = lanes[l];
                if (its.lane < 0 || !its.ended) continue;
                if (its.converged)
                    for (int w = seat; w < WORDS; w += SEATS)
                        job.hard[(size_t)(job.first_row + its.lane) * WORDS + w] = mark | words[l * WORDS + w];
                if (seat != 0) continue;
                tell(its.lane, its.converged ? its.iteration : -its.iteration, fresh(team.wrong[l]),
                     fresh(team.hash[l]), its.before, its.stalled, its.is_cancelled(job.limit));
                team.lane[l] = -1, team.wrong[l] = team.met[0][l] = team.met[1][l] = 0, team.hash[l] = 0;
            }
        }
        if (leads) atomicSub(job.teams, 1u);
    }
}
