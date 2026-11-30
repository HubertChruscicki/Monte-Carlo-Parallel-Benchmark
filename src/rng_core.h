#ifndef RNG_CORE_H
#define RNG_CORE_H

#include <stdint.h>

// Rdzeń generatora SplitMix64 wspólny dla CPU (rng.c) i GPU (cuda_main.cu).
// Funkcje są static inline i oznaczone __host__ __device__ przy kompilacji przez nvcc,
// dzięki czemu GPU liczy dokładnie te same bity co CPU dla tej samej pary (seed, index).
#ifdef __CUDACC__
#define RNG_HD __host__ __device__
#else
#define RNG_HD
#endif

// Funkcja mieszająca SplitMix64: zamienia przewidywalny stan w losowo wyglądające bity
static inline RNG_HD uint64_t splitmix64_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// 64 losowe bity dla próbki o numerze index: stan = seed + (index+1)·G, potem mieszanie
static inline RNG_HD uint64_t rng_bits(uint64_t seed, uint64_t index) {
    return splitmix64_mix(seed + (index + 1) * 0x9E3779B97F4A7C15ULL);
}

// Liczba z [0, 1) w double: górne 53 bity / 2^53 (pełna precyzja mantysy double)
static inline RNG_HD double rng_uniform_double(uint64_t seed, uint64_t index) {
    return (double)(rng_bits(seed, index) >> 11) * (1.0 / 9007199254740992.0);
}

// Liczba z [0, 1) we float: górne 24 bity / 2^24 (pełna precyzja mantysy float).
// Te same losowe bity co wersja double, tylko mniej ich użytych.
static inline RNG_HD float rng_uniform_float(uint64_t seed, uint64_t index) {
    return (float)(rng_bits(seed, index) >> 40) * (1.0f / 16777216.0f);
}

#endif
