// The moves that contain two given columns: tables of ../pairs.py. PAIR_BITS: 2^PAIR_BITS slots.

struct PairTables {
    const int4* slots;      // columns c < d, first one in moves, number; -1: empty
    const int* moves;       // of each pair, ascending
    const int* lone_start;  // [N + 1]
    const int* lone_move;   // moves in which the column costs more than all others together
};

/// Where the search for the columns c and d starts.
__device__ __forceinline__ unsigned int slot_of_pair(int c, int d) {
    const unsigned int low = c < d ? c : d, high = c < d ? d : c;
    return (low * 0x9E3779B1u ^ high * 0x85EBCA77u) * 0xC2B2AE3Du >> (32 - PAIR_BITS);
}

/// The moves with columns c and d: numbers begin .. begin + count - 1 of `moves`. slot: the one at slot_of_pair(c, d).
__device__ __forceinline__ void moves_of_pair(const PairTables& p, int c, int d, int& begin, int& count, int4 slot) {
    const int low = c < d ? c : d, high = c < d ? d : c;
    begin = count = 0;
    for (unsigned int at = slot_of_pair(c, d); slot.x >= 0;) {
        if (slot.x == low && slot.y == high) {
            begin = slot.z, count = slot.w;
            return;
        }
        at = (at + 1) & ((1u << PAIR_BITS) - 1);
        slot = p.slots[at];
    }
}

/// By one warp, whose lanes have the ranges begin .. begin + count - 1: visit(i, owner, place) for all i of all ranges, 32 at
/// a time; owner: the lane whose range it is; place: i - begin of that lane; i and place are -1 at the end. Stops if visit returns false in any lane.
template <typename V>
__device__ __forceinline__ bool each_of_ranges(int lane, int begin, int count, V visit) {
    int sum = count;
    for (int o = 1; o < 32; o <<= 1) {
        const int other = __shfl_up_sync(0xffffffffu, sum, o);
        if (lane >= o) sum += other;
    }
    const int total = __shfl_sync(0xffffffffu, sum, 31), shift = begin - (sum - count);
    for (int base = 0; base < total; base += 32) {
        int at = 0;  // the first lane with sum > base + lane
        for (int o = 16; o; o >>= 1)
            if (__shfl_sync(0xffffffffu, sum, at + o - 1) <= base + lane) at += o;
        const int i = base + lane + __shfl_sync(0xffffffffu, shift, at), first = __shfl_sync(0xffffffffu, begin, at);
        const bool is = base + lane < total;
        if (!visit(is ? i : -1, at, is ? i - first : -1)) return false;
    }
    return true;
}
