#include "rng.h"
#include "rng_core.h"

// Zamiast zwykłego rand(), liczymy unikalny stan dla konkretnego numeru próbki ('index').
// Dzięki temu wątki OpenMP, procesy MPI i wątki GPU mogą liczyć próbki niezależnie,
// a dla tej samej pary (seed, index) zawsze dostaniemy ten sam wynik.
// Sam algorytm (SplitMix64) jest w rng_core.h, wspólnym dla CPU i GPU.
double rng_uniform(uint64_t seed, uint64_t index) {
    return rng_uniform_double(seed, index);
}
