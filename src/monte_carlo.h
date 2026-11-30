#ifndef MONTE_CARLO_H
#define MONTE_CARLO_H

#include <stdint.h>
#include "functions.h"

// Tryb pomiaru: pełny (losowanie + f(x) + sumy) albo tylko losowanie (koszt generatora)
typedef enum {
    TIMING_FULL = 0,
    TIMING_RNG_ONLY = 1
} TimingMode;

// Wynik pojedynczego przebiegu
typedef struct {
    double estimate;           // estymata całki
    double standard_error;     // błąd standardowy estymaty
    double time_core_seconds;  // pętla próbkowania: losowanie, f(x), sumy partii (wall clock)
    double time_agg_seconds;   // scalenie partii, estymata i wariancja (wall clock)
} MonteCarloResult;

// Podział pracy wspólny dla wszystkich wersji (OpenMP, MPI, później GPU):
// przedział dzielimy na layer_count warstw, próbki każdej warstwy na partie po `batch`.
// Partie numerujemy globalnie: 0 .. total_batches-1, warstwa po warstwie.
typedef struct {
    int layer_count;              // liczba warstw (1 = metoda klasyczna)
    long long samples_per_layer;  // n = N / layer_count
    long long batch;              // rozmiar partii
    long long batches_per_layer;  // ceil(n / batch)
    long long total_batches;      // batches_per_layer * layer_count
    double width;                 // szerokość warstwy
} BatchLayout;

BatchLayout make_layout(const TestFunction *test_function, long long n, int layer_count,
                        long long batch);

// Suma i suma kwadratów f(x) dla jednej partii o numerze b
void compute_batch(const TestFunction *test_function, const BatchLayout *layout, long long b,
                   uint64_t seed, TimingMode timing, double *sum, double *sum_sq);

// Liczy partie od first do last-1 (sekwencyjnie) i DODAJE ich sumy do tablic warstw
// layer_sum[layer_count] i layer_sum_sq[layer_count]. Używane przez MPI: każdy proces
// liczy swój ciągły zakres partii.
void sum_batch_range(const TestFunction *test_function, const BatchLayout *layout,
                     long long first, long long last, uint64_t seed, TimingMode timing,
                     double *layer_sum, double *layer_sum_sq);

// Scalenie: z sum warstw liczy estymatę Σ w·μ_s i błąd standardowy sqrt(Σ w²·s_s²/n)
void merge_layers(const BatchLayout *layout, const double *layer_sum,
                  const double *layer_sum_sq, double *estimate, double *standard_error);

// Klasyczne Monte Carlo (OpenMP): jedna warstwa obejmująca cały przedział
MonteCarloResult monte_carlo_classic(const TestFunction *test_function, long long n,
                                     long long batch, uint64_t seed, int thread_count,
                                     TimingMode timing);

// Próbkowanie warstwowe (OpenMP): layer_count warstw po n/layer_count próbek
// Wymaga n % layer_count == 0 oraz n/layer_count >= 2 (sprawdzane w cli.c)
MonteCarloResult monte_carlo_stratified(const TestFunction *test_function, long long n,
                                        int layer_count, long long batch, uint64_t seed,
                                        int thread_count, TimingMode timing);

// Referencja sekwencyjna: ta sama logika bez OpenMP, do sprawdzania poprawności
MonteCarloResult monte_carlo_sequential(const TestFunction *test_function, long long n,
                                        int layer_count, long long batch, uint64_t seed);

#endif
