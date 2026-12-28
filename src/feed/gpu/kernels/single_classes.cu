// The classes of one shot in one launch, compiled with pairs.cu and estimator.cu: as compare_classes, but each class
// has a block and a room of its own from the start, and this kernel leaves the counters as the next one needs them.

/// first_seed, slot and the seeds may be in page-locked memory. gone: blocks that have left.
extern "C" __global__ void __launch_bounds__(32 * TEAM, SEATS) compare_one(const Contest a, u32* gone) {
    __shared__ Crew s;
    static_assert(sizeof(Crew) <= 49152, "more shared memory than a block can have");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (u32 what = blockIdx.x; what != FULL;) {  // class | phase << 30 | start again << 29
        const int phase = what >> 30, c = what & ((1u << 29) - 1), from = a.first_seed[c];
        const bool reset = phase == 0 || (what >> 29 & 1);
        Header h = {};
        if (!reset) h = a.header[c];
        const Seeds seeds = {a.first_seed[c + 1] - from, a.v.seed_word + from, a.v.seed_cost + from,
                             a.v.seed_hash + from};
        const u64 sum = search(
            warp, lane, a.v, s, a.v.rooms[c], seeds, reset,
            phase == 2 ? 2 * a.budget : phase == 1 || a.phases == 1 ? a.budget : a.first_expansions,
            phase == 2 ? 2 * a.states : a.states, h);
        if (warp == 0) {
            u32 left = 0;
            if (lane == 0) {
                a.header[c] = h;
                a.sum[c] = (double)sum / 1099511627776.0;
                a.score[c] = log(a.sum[c]) - (double)h.minimum / 1048576.0;
                __threadfence();
                left = phase == 0 ? a.classes - atomicAdd(&a.counters[kNextClass], 1u)
                                  : atomicAdd((u32*)a.pending, ~0u);
            }
            left = __shfl_sync(FULL, left, 0);
            __threadfence();
            if (left == 1) decide(lane, a, 0, phase);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            u32 next = FULL;
            while (!fresh(a.counters[kDone])) {
                if (take_one(&a.counters[kReady_])) {
                    next = wait_for(a.ready[atomicAdd(&a.counters[kReadyTaken], 1u)]);
                    break;
                }
                for (const i64 start = clock64(); clock64() - start < 500;) {}
            }
            __threadfence();
            s.what = next;
        }
        __syncthreads();
        what = s.what;
        __syncthreads();
    }
    if (threadIdx.x == 0 && atomicAdd(gone, 1u) + 1 == gridDim.x) {
        for (int k = 0; k < kCounters; ++k) a.counters[k] = 0;
        for (int k = 0; k < 3; ++k) a.ring[k] = 0;
        for (int k = 0; k < a.classes; ++k) a.empty_rooms[k] = a.ready[2 * k] = a.ready[2 * k + 1] = FULL;
        *gone = 0;
    }
}
