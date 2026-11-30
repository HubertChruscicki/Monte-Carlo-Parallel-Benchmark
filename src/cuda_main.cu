// mc_cuda: wersja CUDA programu Monte Carlo.
//
// Przykład:
//   ./src/mc_cuda --func sin --samples 10000000 --precision double --block 256
//
// Opcje jak w mc_app (--func, --method, --samples, --layers, --seed, --timing) oraz:
//   --precision double|float   precyzja losowania i f(x) na GPU (domyślnie double)
//   --block B                  wątków w bloku, potęga dwójki od 32 do 1024 (domyślnie 256)
//   --blocks G                 bloków na warstwę, 0 = dobierz automatycznie (domyślnie)
//
// Wynik (jedna linia CSV):
//   estimate,error,ci_low,ci_high,std_error,time_core_sec,time_agg_sec,time_full_sec,blocks

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>

extern "C" {
#include "cli.h"
#include "monte_carlo.h"
}
#include "rng_core.h"

// Przerywa program, jeśli wywołanie CUDA zwróciło błąd
#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t error_code = (call);                                               \
        if (error_code != cudaSuccess) {                                               \
            fprintf(stderr, "ERROR: CUDA %s: %s\n", #call, cudaGetErrorString(error_code)); \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)


// =====================================================================================
// Część GPU
// =====================================================================================

enum FunctionId { FUNC_SIN, FUNC_POLY };

// Losowa liczba z [0, 1) z tych samych bitów co na CPU (rng_core.h).
// Kompilator wybiera wersję po typie zmiennej u: double albo float.
__device__ inline void random_uniform(uint64_t seed, uint64_t index, double *u) {
    *u = rng_uniform_double(seed, index);
}

__device__ inline void random_uniform(uint64_t seed, uint64_t index, float *u) {
    *u = rng_uniform_float(seed, index);
}

// Funkcja podcałkowa, te same wzory co w functions.c
__device__ inline double evaluate(int func, double x) {
    if (func == FUNC_SIN) return sin(x);
    return 3.0 * (x - 1.0) * (x - 1.0) + 4.0;
}

__device__ inline float evaluate(int func, float x) {
    if (func == FUNC_SIN) return sinf(x);
    return 3.0f * (x - 1.0f) * (x - 1.0f) + 4.0f;
}

// Co ile próbek suma pośrednia (w typie T) trafia do sumy w double.
// We float ogranicza to błąd zaokrągleń, w double niczego nie zmienia.
#define FLUSH_EVERY 32

// Jeden kernel dla obu precyzji: T = double albo float.
//
// Siatka jest dwuwymiarowa: blockIdx.y to numer warstwy, blockIdx.x to numer bloku
// w warstwie. Każdy wątek liczy co `stride`-tą próbkę swojej warstwy i sumuje f(x) oraz
// f(x)². Na końcu blok dodaje sumy swoich wątków i zapisuje jedną parę wyników.
template <typename T>
__global__ void monte_carlo_kernel(int func, int rng_only, long long samples_per_layer,
                                   T interval_start, T width, uint64_t seed,
                                   double *block_sum, double *block_sum_sq) {
    int layer = blockIdx.y;
    T layer_start = interval_start + (T)layer * width;
    long long first_index = (long long)layer * samples_per_layer;  // globalny numer próbki
    long long stride = (long long)gridDim.x * blockDim.x;          // wątków w warstwie

    // 1. Wątek liczy swoje próbki
    double sum = 0.0;
    double sum_sq = 0.0;
    T part = 0;
    T part_sq = 0;
    int count = 0;

    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < samples_per_layer; i += stride) {
        T u;
        random_uniform(seed, first_index + i, &u);
        T value = rng_only ? u : evaluate(func, layer_start + u * width);

        part += value;
        part_sq += value * value;
        if (++count == FLUSH_EVERY) {
            sum += part;
            sum_sq += part_sq;
            part = 0;
            part_sq = 0;
            count = 0;
        }
    }
    sum += part;
    sum_sq += part_sq;

    // 2. Blok sumuje wyniki swoich wątków w pamięci współdzielonej.
    //    W każdym kroku pierwsza połowa wątków dodaje wartości drugiej połowy.
    extern __shared__ double shared[];
    double *shared_sum = shared;
    double *shared_sum_sq = shared + blockDim.x;

    shared_sum[threadIdx.x] = sum;
    shared_sum_sq[threadIdx.x] = sum_sq;
    __syncthreads();

    for (unsigned int half = blockDim.x / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + half];
            shared_sum_sq[threadIdx.x] += shared_sum_sq[threadIdx.x + half];
        }
        __syncthreads();
    }

    // 3. Wątek 0 zapisuje wynik całego bloku
    if (threadIdx.x == 0) {
        long long out = (long long)layer * gridDim.x + blockIdx.x;
        block_sum[out] = shared_sum[0];
        block_sum_sq[out] = shared_sum_sq[0];
    }
}


// =====================================================================================
// Część CPU
// =====================================================================================

struct GpuOptions {
    bool use_float = false;          // --precision float
    int block = 256;                 // --block
    long long blocks_per_layer = 0;  // --blocks (0 = automatycznie)
};

// Wyjmuje z argv opcje GPU, a resztę przepisuje do `rest` (dla parse_options z cli.c).
// Zwraca false przy błędzie.
static bool parse_gpu_options(int argc, char *argv[], GpuOptions *gpu,
                              std::vector<char *> *rest) {
    rest->push_back(argv[0]);
    for (int i = 1; i < argc; i++) {
        std::string option = argv[i];
        if (option != "--precision" && option != "--block" && option != "--blocks") {
            rest->push_back(argv[i]);
            continue;
        }
        if (i + 1 >= argc) {
            fprintf(stderr, "ERROR: brak wartości dla opcji %s\n", argv[i]);
            return false;
        }
        std::string value = argv[++i];

        if (option == "--precision") {
            if (value != "double" && value != "float") {
                fprintf(stderr, "ERROR: nieznana precyzja %s (dozwolone: double, float)\n",
                        value.c_str());
                return false;
            }
            gpu->use_float = (value == "float");
        } else if (option == "--block") {
            gpu->block = atoi(value.c_str());
        } else {
            gpu->blocks_per_layer = atoll(value.c_str());
        }
    }

    bool power_of_two = (gpu->block & (gpu->block - 1)) == 0;
    if (gpu->block < 32 || gpu->block > 1024 || !power_of_two) {
        fprintf(stderr, "ERROR: rozmiar bloku musi być potęgą dwójki od 32 do 1024\n");
        return false;
    }
    if (gpu->blocks_per_layer < 0) {
        fprintf(stderr, "ERROR: liczba bloków musi być >= 0 (0 = automatycznie)\n");
        return false;
    }
    return true;
}

// Liczba bloków na warstwę. Domyślnie tyle, żeby wszystkie warstwy razem zapełniły kartę
// jeden raz (multiprocesory × bloki mieszczące się na jednym), ale nie więcej, niż trzeba
// do pokrycia próbek warstwy.
static long long choose_blocks_per_layer(const GpuOptions &gpu, const BatchLayout &layout) {
    long long blocks = gpu.blocks_per_layer;
    if (blocks == 0) {
        cudaDeviceProp properties;
        CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
        long long blocks_per_sm = properties.maxThreadsPerMultiProcessor / gpu.block;
        blocks = properties.multiProcessorCount * blocks_per_sm / layout.layer_count;
    }
    long long needed = (layout.samples_per_layer + gpu.block - 1) / gpu.block;
    return std::max(1LL, std::min(blocks, needed));
}

// Uruchamia kernel w wybranej precyzji
static void launch_kernel(const GpuOptions &gpu, int func, int rng_only,
                          const BatchLayout &layout, const TestFunction &tf, uint64_t seed,
                          dim3 grid, double *d_sum, double *d_sum_sq) {
    size_t shared_bytes = 2 * gpu.block * sizeof(double);  // sumy i sumy kwadratów wątków

    if (gpu.use_float) {
        monte_carlo_kernel<float><<<grid, gpu.block, shared_bytes>>>(
            func, rng_only, layout.samples_per_layer, (float)tf.interval_start,
            (float)layout.width, seed, d_sum, d_sum_sq);
    } else {
        monte_carlo_kernel<double><<<grid, gpu.block, shared_bytes>>>(
            func, rng_only, layout.samples_per_layer, tf.interval_start,
            layout.width, seed, d_sum, d_sum_sq);
    }
    CUDA_CHECK(cudaGetLastError());
}

using Clock = std::chrono::steady_clock;

static double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}


int main(int argc, char *argv[]) {
    // 1. Opcje: najpierw opcje GPU, resztę sprawdza parse_options (wspólne z mc_app)
    GpuOptions gpu;
    std::vector<char *> rest;
    if (!parse_gpu_options(argc, argv, &gpu, &rest)) {
        return 1;
    }
    Options options;
    if (parse_options((int)rest.size(), rest.data(), &options, 0) != 0) {
        return 1;
    }
    if (options.sequential) {
        fprintf(stderr, "ERROR: mc_cuda nie ma trybu seq (referencja: mc_app --impl seq)\n");
        return 1;
    }
    if (options.layer_count > 65535) {
        fprintf(stderr, "ERROR: liczba warstw na GPU nie może przekraczać 65535\n");
        return 1;
    }

    const TestFunction &tf = options.test_function;
    int func = strcmp(tf.name, "sin") == 0 ? FUNC_SIN : FUNC_POLY;
    int rng_only = options.timing == TIMING_RNG_ONLY;
    BatchLayout layout = make_layout(&tf, options.samples, options.layer_count, options.batch);

    // 2. Przygotowanie (bez pomiaru): kontekst CUDA i podział na bloki
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(0));  // tworzy kontekst CUDA, co trwa długo

    long long blocks_per_layer = choose_blocks_per_layer(gpu, layout);
    dim3 grid((unsigned int)blocks_per_layer, (unsigned int)layout.layer_count);
    size_t result_count = (size_t)blocks_per_layer * layout.layer_count;
    size_t result_bytes = result_count * sizeof(double);
    double *d_sum = nullptr;
    double *d_sum_sq = nullptr;

    // 3. Rozgrzewka (bez pomiaru): pierwsze uruchomienie ładuje kod na kartę
    //    i podnosi zegary GPU
    CUDA_CHECK(cudaMalloc(&d_sum, result_bytes));
    CUDA_CHECK(cudaMalloc(&d_sum_sq, result_bytes));
    launch_kernel(gpu, func, rng_only, layout, tf, options.seed, grid, d_sum, d_sum_sq);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_sum));
    CUDA_CHECK(cudaFree(d_sum_sq));

    // 4. Właściwy przebieg. Czas pełny liczymy od przydziału do zwolnienia pamięci,
    //    czas rdzenia to sam kernel, mierzony zdarzeniami CUDA na GPU.
    auto full_start = Clock::now();
    CUDA_CHECK(cudaMalloc(&d_sum, result_bytes));
    CUDA_CHECK(cudaMalloc(&d_sum_sq, result_bytes));

    cudaEvent_t kernel_start, kernel_stop;
    CUDA_CHECK(cudaEventCreate(&kernel_start));
    CUDA_CHECK(cudaEventCreate(&kernel_stop));

    CUDA_CHECK(cudaEventRecord(kernel_start));
    launch_kernel(gpu, func, rng_only, layout, tf, options.seed, grid, d_sum, d_sum_sq);
    CUDA_CHECK(cudaEventRecord(kernel_stop));
    CUDA_CHECK(cudaEventSynchronize(kernel_stop));  // czekamy, aż GPU skończy

    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, kernel_start, kernel_stop));

    // 5. Agregacja na CPU: kopiujemy sumy bloków, dodajemy je w każdej warstwie
    //    (zawsze w tej samej kolejności) i liczymy estymatę tą samą funkcją co OpenMP i MPI
    auto agg_start = Clock::now();
    std::vector<double> block_sum(result_count);
    std::vector<double> block_sum_sq(result_count);
    CUDA_CHECK(cudaMemcpy(block_sum.data(), d_sum, result_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(block_sum_sq.data(), d_sum_sq, result_bytes, cudaMemcpyDeviceToHost));

    std::vector<double> layer_sum(layout.layer_count, 0.0);
    std::vector<double> layer_sum_sq(layout.layer_count, 0.0);
    for (size_t b = 0; b < result_count; b++) {
        size_t layer = b / blocks_per_layer;
        layer_sum[layer] += block_sum[b];
        layer_sum_sq[layer] += block_sum_sq[b];
    }

    double estimate = 0.0;
    double standard_error = 0.0;
    merge_layers(&layout, layer_sum.data(), layer_sum_sq.data(), &estimate, &standard_error);
    double agg_seconds = seconds_since(agg_start);

    CUDA_CHECK(cudaFree(d_sum));
    CUDA_CHECK(cudaFree(d_sum_sq));
    double full_seconds = seconds_since(full_start);
    CUDA_CHECK(cudaEventDestroy(kernel_start));
    CUDA_CHECK(cudaEventDestroy(kernel_stop));

    // 6. Wynik
    double error = fabs(estimate - tf.exact_value);
    printf("%.10f,%.10e,%.10f,%.10f,%.10e,%.9f,%.9f,%.9f,%lld\n", estimate, error,
           estimate - 1.96 * standard_error, estimate + 1.96 * standard_error, standard_error,
           kernel_ms / 1000.0, agg_seconds, full_seconds, blocks_per_layer);
    return 0;
}
