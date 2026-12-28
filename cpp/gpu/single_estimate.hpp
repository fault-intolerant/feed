// The estimator for one shot: single_estimate.cpp.

#pragma once

#include "single_bell.hpp"

struct Header {  // of a class, as in estimator.cu
    int64_t minimum;
    int32_t size, expanded, slots, best, status, empty;
};

extern "C" {

// The layout of these is repeated in single_estimate.py.
struct EstimatorSettings {
    Launch launch;
    Query query;
    void *stream, *combine, *explore;
    uint8_t *pair_args, *valley_args;
    // for the pairs: a block of `head` bytes on the GPU and in page-locked memory, there followed by `rows` words
    uint8_t* staged;
    uint64_t on_gpu;
    int64_t head, rows;
    uint8_t* seeds_staged;  // for the classes, `seed_bytes` of page-locked memory
    int64_t seed_bytes;
    // results in page-locked memory
    int32_t* status;
    int64_t* out_cost;
    uint64_t *out_hash, *out_label;
    uint32_t *out_record, *out_counters;
    const Header* out;
    double* out_sum;
    int64_t keep, capacity, support_bytes;         // of the words of the OSD
    int64_t cap, words, records, classes, seeds;  // capacities; words of a class to start from
    int64_t warps, processors, wide;               // of a block for the pairs; of the GPU; threads for a class
    int64_t passes, parents, beside;               // beside: other classes whose cheapest word is a parent too
    int64_t budget, states, phases, first_expansions;
    int64_t cutoff;  // as a cost
    double gate, lone, gap;
    // offsets in the arguments
    int64_t at_counters, at_salt, at_pairs, at_parents, at_parent_word, at_parent_cost, at_parent_hash,
        at_parent_label, at_parent_old, at_shots, at_number, at_num_new, at_heads, at_chunks, at_staged, at_target,
        at_staged_words, at_staged_length;
    int64_t at_num_seeds, at_seed_word, at_seed_cost, at_seed_hash, at_task, at_reset, at_max_expansions, at_max_states;
    uint64_t salt;
    int64_t number;  // of the last launch for pairs
    void* decoding;  // of single_ensemble.cpp, or null
    // Up to `few` pairs are looked at on the host first, see is_barren(). The checks and costs of the columns
    int64_t few, most_different;
    const int32_t *check_start, *check;
    const int64_t* cost;
    // All classes in one launch, see kernels/single_classes.cu. contest: null without it, or if the correction is
    // wanted. The first shots are decided both ways, to see which one takes less time
    void* contest;
    uint8_t* contest_args;
    void* contest_gone;  // the address of its other argument
    int64_t contest_classes, contest_threads, at_contest_classes;
    int32_t *contest_first, *contest_slot, *contest_first_seed, *contest_seed_word;
    int64_t* contest_seed_cost;
    uint64_t* contest_seed_hash;
    int32_t* contest_winner;
    int64_t tried;    // these shots
    double spent[2];  // their seconds, but for the first one, when the kernels are new: in phases, in one launch
    int64_t error;  // of the driver, if kFailed; 0: a kernel has ended without its results
};

struct Estimate {
    uint64_t label;
    int64_t explored, keys;  // keys: new ones in the table on the GPU
    // Where the correction is. Not explored: word is the place of the word among those given. Else word is its
    // row in the store on the GPU, or valley >= 0 the row of the results of the kernel for the classes; with valley
    // kGiven it is also the place among those given.
    int64_t word, valley;
};

struct Candidate {  // a word of the ensemble
    int64_t cost;
    uint64_t label, hash;
    const uint8_t* support;  // its columns, support_bytes each
    int64_t length;
};

enum { kGiven = -2 };
enum { kDone = 0, kGivenBack = 2, kFailed = 3 };

/// For words that all differ, in the order of their slots.
int estimate_words(EstimatorSettings* settings, int64_t count, const Candidate* words, Estimate* estimate);

}  // extern "C"
