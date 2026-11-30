#ifndef CLI_H
#define CLI_H

#include <stdint.h>
#include "functions.h"
#include "monte_carlo.h"

// Parametry uruchomienia wspólne dla mc_app (OpenMP) i mc_mpi (MPI)
typedef struct {
    TestFunction test_function;  // wybrana funkcja (--func)
    int stratified;              // 1 = --method stratified, 0 = classic
    int layer_count;             // liczba warstw; dla classic zawsze 1
    long long samples;           // --samples N
    long long batch;             // --batch B
    int thread_count;            // --threads p (tylko OpenMP)
    uint64_t seed;               // --seed
    TimingMode timing;           // --timing full|rng
    int sequential;              // --impl seq (1) albo omp (0)
} Options;

// Wczytuje i sprawdza opcje. Zwraca 0 gdy wszystko poprawne, 1 przy błędzie.
// quiet = 1: nie wypisuje komunikatów (w MPI błędy wypisuje tylko proces 0).
int parse_options(int argc, char *argv[], Options *options, int quiet);

// Wypisuje wynik jako jedną linię CSV:
// estimate,error,ci_low,ci_high,std_error,time_core_sec,time_agg_sec
void print_result(const Options *options, MonteCarloResult result);

#endif
