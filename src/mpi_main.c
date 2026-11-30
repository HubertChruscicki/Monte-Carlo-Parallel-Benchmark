// mc_mpi: wersja MPI. Uruchamianie: mpirun -np P ./src/mc_mpi --func sin --samples 10000000 ...
// Opcje jak w mc_app; liczbę procesów podaje mpirun -np, opcja --threads jest ignorowana.
// Każdy proces działa jednowątkowo (1 proces = 1 rdzeń).
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include "cli.h"
#include "monte_carlo.h"

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Wszystkie procesy wczytują te same opcje; błędy wypisuje tylko proces 0
    Options options;
    if (parse_options(argc, argv, &options, rank != 0) != 0) {
        MPI_Finalize();
        return 1;
    }
    if (options.sequential) {
        if (rank == 0) {
            fprintf(stderr, "ERROR: mc_mpi nie ma trybu seq (referencja: mc_app --impl seq)\n");
        }
        MPI_Finalize();
        return 1;
    }

    const TestFunction *tf = &options.test_function;
    BatchLayout layout = make_layout(tf, options.samples, options.layer_count, options.batch);
    int layer_count = layout.layer_count;

    // Podział pracy: proces dostaje ciągły, rozłączny zakres partii [first, last).
    // Partie mają globalne numery, a próbki globalne indeksy, więc żaden proces nie losuje
    // tych samych liczb co inny, a wynik odpowiada wersji sekwencyjnej.
    long long first = layout.total_batches * rank / size;
    long long last = layout.total_batches * (rank + 1) / size;

    // Statystyki do redukcji w jednym buforze: [sumy warstw | sumy kwadratów warstw]
    double *local_stats = calloc((size_t)(2 * layer_count), sizeof(double));
    double *global_stats = calloc((size_t)(2 * layer_count), sizeof(double));
    if (!local_stats || !global_stats) {
        fprintf(stderr, "ERROR: brak pamięci (proces %d)\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Barrier(MPI_COMM_WORLD);  // wspólny start pomiaru
    double t0 = MPI_Wtime();

    // 1. Obliczenia lokalne: losowanie, f(x), sumy dla własnych partii
    sum_batch_range(tf, &layout, first, last, options.seed, options.timing,
                    local_stats, local_stats + layer_count);
    double t1 = MPI_Wtime();

    // 2. Komunikacja: suma statystyk wszystkich procesów trafia do procesu 0
    MPI_Reduce(local_stats, global_stats, 2 * layer_count, MPI_DOUBLE, MPI_SUM, 0,
               MPI_COMM_WORLD);

    // 3. Scalanie w procesie 0: estymata i błąd standardowy
    MonteCarloResult result = {0};
    if (rank == 0) {
        merge_layers(&layout, global_stats, global_stats + layer_count, &result.estimate,
                     &result.standard_error);
    }
    double t2 = MPI_Wtime();

    // Czas rdzenia = najdłuższe obliczenia lokalne (całość czeka na najwolniejszy proces)
    double local_core = t1 - t0;
    double max_core = 0.0;
    MPI_Reduce(&local_core, &max_core, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        // Czas agregacji = komunikacja (MPI_Reduce) + scalanie: reszta czasu procesu 0
        // po odjęciu najdłuższych obliczeń
        double agg = (t2 - t0) - max_core;
        result.time_core_seconds = max_core;
        result.time_agg_seconds = agg > 0.0 ? agg : 0.0;
        print_result(&options, result);
    }

    free(local_stats);
    free(global_stats);
    MPI_Finalize();
    return 0;
}
