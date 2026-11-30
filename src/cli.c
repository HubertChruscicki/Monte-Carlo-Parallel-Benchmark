#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "cli.h"

// Wypisuje błąd (o ile nie quiet) i zwraca 1, żeby można było napisać: return fail(...)
static int fail(int quiet, const char *message, const char *detail) {
    if (!quiet) {
        fprintf(stderr, "ERROR: %s%s\n", message, detail ? detail : "");
    }
    return 1;
}

int parse_options(int argc, char *argv[], Options *options, int quiet) {
    const char *function_name = "sin";
    const char *method_name = "classic";
    const char *timing_name = "full";
    const char *impl_name = "omp";
    long long samples = 1000000;
    int layer_count = 10;
    long long batch = 10000;
    int thread_count = 4;
    unsigned long long seed = 1;

    // Parametry w parach: --nazwa wartość
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) {
            return fail(quiet, "brak wartości dla opcji ", argv[i]);
        }
        const char *option = argv[i];
        const char *value = argv[i + 1];
        if (strcmp(option, "--func") == 0) function_name = value;
        else if (strcmp(option, "--method") == 0) method_name = value;
        else if (strcmp(option, "--samples") == 0) samples = atoll(value);
        else if (strcmp(option, "--layers") == 0) layer_count = atoi(value);
        else if (strcmp(option, "--batch") == 0) batch = atoll(value);
        else if (strcmp(option, "--threads") == 0) thread_count = atoi(value);
        else if (strcmp(option, "--seed") == 0) seed = strtoull(value, NULL, 10);
        else if (strcmp(option, "--timing") == 0) timing_name = value;
        else if (strcmp(option, "--impl") == 0) impl_name = value;
        else return fail(quiet, "nieznana opcja ", option);
    }

    if (!find_test_function(function_name, &options->test_function)) {
        if (!quiet) {
            fprintf(stderr, "ERROR: nieznana funkcja %s (dozwolone: sin, poly)\n", function_name);
        }
        return 1;
    }
    if (samples < 2) return fail(quiet, "liczba próbek musi być >= 2", NULL);
    if (thread_count < 1) return fail(quiet, "liczba wątków musi być >= 1", NULL);
    if (batch < 1) return fail(quiet, "rozmiar partii musi być >= 1", NULL);

    if (strcmp(timing_name, "full") == 0) options->timing = TIMING_FULL;
    else if (strcmp(timing_name, "rng") == 0) options->timing = TIMING_RNG_ONLY;
    else {
        if (!quiet) {
            fprintf(stderr, "ERROR: nieznany tryb pomiaru %s (dozwolone: full, rng)\n",
                    timing_name);
        }
        return 1;
    }

    if (strcmp(impl_name, "omp") == 0) options->sequential = 0;
    else if (strcmp(impl_name, "seq") == 0) options->sequential = 1;
    else {
        if (!quiet) {
            fprintf(stderr, "ERROR: nieznana implementacja %s (dozwolone: omp, seq)\n",
                    impl_name);
        }
        return 1;
    }
    if (options->sequential && options->timing == TIMING_RNG_ONLY) {
        return fail(quiet, "tryb rng jest dostępny tylko dla --impl omp", NULL);
    }

    if (strcmp(method_name, "classic") == 0) {
        options->stratified = 0;
        layer_count = 1;  // klasyczna = jedna warstwa, --layers ignorowane
    } else if (strcmp(method_name, "stratified") == 0) {
        options->stratified = 1;
        if (layer_count < 1) return fail(quiet, "liczba warstw musi być >= 1", NULL);
        if (samples % layer_count != 0) {
            return fail(quiet, "liczba próbek musi być podzielna przez liczbę warstw", NULL);
        }
        if (samples / layer_count < 2) {
            return fail(quiet, "za mało próbek na warstwę (minimum 2)", NULL);
        }
    } else {
        if (!quiet) {
            fprintf(stderr, "ERROR: nieznana metoda %s (dozwolone: classic, stratified)\n",
                    method_name);
        }
        return 1;
    }

    options->layer_count = layer_count;
    options->samples = samples;
    options->batch = batch;
    options->thread_count = thread_count;
    options->seed = (uint64_t)seed;
    return 0;
}

void print_result(const Options *options, MonteCarloResult result) {
    double absolute_error = fabs(result.estimate - options->test_function.exact_value);
    double confidence_interval_low = result.estimate - 1.96 * result.standard_error;
    double confidence_interval_high = result.estimate + 1.96 * result.standard_error;
    printf("%.10f,%.10e,%.10f,%.10f,%.10e,%.9f,%.9f\n", result.estimate, absolute_error,
           confidence_interval_low, confidence_interval_high, result.standard_error,
           result.time_core_seconds, result.time_agg_seconds);
}
