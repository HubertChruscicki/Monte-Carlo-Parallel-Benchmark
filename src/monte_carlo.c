#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include "monte_carlo.h"
#include "rng.h"

// Losowanie próbki o globalnym indeksie j w warstwie zaczynającej się od layer_start.
// Tryb RNG_ONLY zwraca samo u (bez f(x)), żeby zmierzyć koszt generatora.
static inline double sample_value(const TestFunction *tf, double layer_start, double width,
                                  uint64_t seed, long long j, TimingMode timing) {
    double u = rng_uniform(seed, (uint64_t)j);
    if (timing == TIMING_RNG_ONLY) {
        return u;
    }
    return tf->function(layer_start + u * width);
}

BatchLayout make_layout(const TestFunction *tf, long long n, int layer_count, long long batch) {
    BatchLayout layout;
    layout.layer_count = layer_count;
    layout.samples_per_layer = n / layer_count;
    layout.batch = batch;
    layout.batches_per_layer = (layout.samples_per_layer + batch - 1) / batch;
    layout.total_batches = layout.batches_per_layer * layer_count;
    layout.width = (tf->interval_end - tf->interval_start) / layer_count;
    return layout;
}

void compute_batch(const TestFunction *tf, const BatchLayout *layout, long long b,
                   uint64_t seed, TimingMode timing, double *sum, double *sum_sq) {
    // Z numeru partii: warstwa, numer partii w warstwie, zakres globalnych indeksów próbek
    long long layer = b / layout->batches_per_layer;
    long long chunk = b % layout->batches_per_layer;
    long long layer_end = (layer + 1) * layout->samples_per_layer;
    long long first = layer * layout->samples_per_layer + chunk * layout->batch;
    long long last = first + layout->batch;
    if (last > layer_end) {
        last = layer_end;
    }
    double layer_start = tf->interval_start + (double)layer * layout->width;
    double part_sum = 0.0;
    double part_sum_sq = 0.0;
    for (long long j = first; j < last; j++) {
        double value = sample_value(tf, layer_start, layout->width, seed, j, timing);
        part_sum += value;
        part_sum_sq += value * value;
    }
    *sum = part_sum;
    *sum_sq = part_sum_sq;
}

void sum_batch_range(const TestFunction *tf, const BatchLayout *layout, long long first,
                     long long last, uint64_t seed, TimingMode timing, double *layer_sum,
                     double *layer_sum_sq) {
    for (long long b = first; b < last; b++) {
        double part_sum, part_sum_sq;
        compute_batch(tf, layout, b, seed, timing, &part_sum, &part_sum_sq);
        long long layer = b / layout->batches_per_layer;
        layer_sum[layer] += part_sum;
        layer_sum_sq[layer] += part_sum_sq;
    }
}

void merge_layers(const BatchLayout *layout, const double *layer_sum,
                  const double *layer_sum_sq, double *estimate, double *standard_error) {
    // Estymata = Σ w·μ_s, wariancja = Σ w²·s_s²/n
    double n = (double)layout->samples_per_layer;
    double w = layout->width;
    double total = 0.0;
    double variance = 0.0;
    for (int layer = 0; layer < layout->layer_count; layer++) {
        double layer_mean = layer_sum[layer] / n;
        double layer_variance = (layer_sum_sq[layer] - layer_sum[layer] * layer_sum[layer] / n)
                                / (n - 1);
        total += w * layer_mean;
        variance += w * w * layer_variance / n;
    }
    *estimate = total;
    *standard_error = sqrt(variance);
}

// Silnik OpenMP. Klasyczne Monte Carlo to przypadek layer_count = 1.
// Partie rozdzielane między wątki (schedule static), każda partia liczona w całości przez
// jeden wątek i zapisywana do własnej komórki tablicy, więc bez synchronizacji.
// Potem partie sumujemy po kolei w każdej warstwie, dlatego wynik nie zależy od liczby wątków.
static MonteCarloResult run_batched(const TestFunction *tf, long long n, int layer_count,
                                    long long batch, uint64_t seed, int thread_count,
                                    TimingMode timing, int use_openmp) {
    BatchLayout layout = make_layout(tf, n, layer_count, batch);

    double *batch_sum = malloc((size_t)layout.total_batches * sizeof(double));
    double *batch_sum_sq = malloc((size_t)layout.total_batches * sizeof(double));
    double *layer_sum = calloc((size_t)layer_count, sizeof(double));
    double *layer_sum_sq = calloc((size_t)layer_count, sizeof(double));
    if (!batch_sum || !batch_sum_sq || !layer_sum || !layer_sum_sq) {
        fprintf(stderr, "ERROR: brak pamięci na statystyki partii\n");
        exit(1);
    }

    // Rozgrzewka: pusta sekcja równoległa tworzy pulę wątków przed startem stopera, żeby czas
    // rdzenia nie zawierał tworzenia wątków (w MPI procesy też istnieją przed pomiarem).
    // Kolejna sekcja równoległa używa już istniejących wątków.
    if (use_openmp) {
        #pragma omp parallel num_threads(thread_count)
        {
            (void)0;
        }
    }

    // Pętla próbkowania: jedna sekcja równoległa dla całej pętli
    double t0 = omp_get_wtime();
    #pragma omp parallel for if(use_openmp) num_threads(thread_count) schedule(static)
    for (long long b = 0; b < layout.total_batches; b++) {
        compute_batch(tf, &layout, b, seed, timing, &batch_sum[b], &batch_sum_sq[b]);
    }
    double t1 = omp_get_wtime();

    // Scalanie: partie -> sumy warstw -> estymata i błąd standardowy
    for (long long b = 0; b < layout.total_batches; b++) {
        long long layer = b / layout.batches_per_layer;
        layer_sum[layer] += batch_sum[b];
        layer_sum_sq[layer] += batch_sum_sq[b];
    }
    MonteCarloResult result;
    merge_layers(&layout, layer_sum, layer_sum_sq, &result.estimate, &result.standard_error);
    double t2 = omp_get_wtime();

    free(batch_sum);
    free(batch_sum_sq);
    free(layer_sum);
    free(layer_sum_sq);

    result.time_core_seconds = t1 - t0;
    result.time_agg_seconds = t2 - t1;
    return result;
}

MonteCarloResult monte_carlo_classic(const TestFunction *test_function, long long n,
                                     long long batch, uint64_t seed, int thread_count,
                                     TimingMode timing) {
    return run_batched(test_function, n, 1, batch, seed, thread_count, timing, 1);
}

MonteCarloResult monte_carlo_stratified(const TestFunction *test_function, long long n,
                                        int layer_count, long long batch, uint64_t seed,
                                        int thread_count, TimingMode timing) {
    return run_batched(test_function, n, layer_count, batch, seed, thread_count, timing, 1);
}

MonteCarloResult monte_carlo_sequential(const TestFunction *test_function, long long n,
                                        int layer_count, long long batch, uint64_t seed) {
    return run_batched(test_function, n, layer_count, batch, seed, 1, TIMING_FULL, 0);
}
