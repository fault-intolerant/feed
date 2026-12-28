#pragma once
#include <cstddef>  // defines __GLIBC__ where it applies

// FEED_CLONES before a function: one copy per instruction set, chosen when the program starts. All
// copies give the same results. FEED_POPCOUNT_CLONES is for functions that count bits. The choice
// needs glibc; elsewhere there is one copy. gcc knows avx512vl here only as part of x86-64-v4.
#if defined(__x86_64__) && defined(__GLIBC__) && defined(__clang__)
#define FEED_CLONES __attribute__((target_clones("avx512vl", "avx2", "default")))
#define FEED_POPCOUNT_CLONES \
    __attribute__((target_clones("avx512vpopcntdq", "avx2", "popcnt", "default")))
#elif defined(__x86_64__) && defined(__GLIBC__) && __GNUC__ >= 12
#define FEED_CLONES __attribute__((target_clones("arch=x86-64-v4", "avx2", "default")))
#define FEED_POPCOUNT_CLONES \
    __attribute__((target_clones("arch=x86-64-v4", "avx2", "popcnt", "default")))
#elif defined(__x86_64__) && defined(__GLIBC__)
#define FEED_CLONES __attribute__((target_clones("avx2", "default")))
#define FEED_POPCOUNT_CLONES __attribute__((target_clones("avx2", "popcnt", "default")))
#else
#define FEED_CLONES
#define FEED_POPCOUNT_CLONES
#endif
