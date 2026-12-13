"""Uruchamia eksperymenty z mc_app, sprawdza poprawność, zapisuje dane i statystyki.

Wykresy rysuje scripts/make_plots.py (wywoływany na końcu, można też osobno).

Uruchamiać z katalogu projektu w WSL:  python3 scripts/run_experiments.py
"""
import argparse
import csv
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from itertools import product

import matplotlib

import make_plots


EXECUTABLE_PATH = "./src/mc_app"
MPI_EXECUTABLE_PATH = "./src/mc_mpi"
# --use-hwthread-cpus: Open MPI liczy wątki logiczne jako sloty, więc -np może sięgać
# liczby wątków logicznych (bez tego domyślnie tylko liczba rdzeni fizycznych).
MPIRUN_FLAGS = ["--use-hwthread-cpus"]
CUDA_EXECUTABLE_PATH = "./src/mc_cuda"
CUDA_PRECISIONS = ["double", "float"]
CUDA_DEFAULT_BLOCK = 256
DEFAULT_CUDA_BLOCKS = [32, 64, 128, 256, 512, 1024]
DEFAULT_CUDA_EXTRA_SAMPLES = [100_000_000, 1_000_000_000]
# float ma ok. 7 cyfr znaczących: wynik GPU float porównujemy z seq z tolerancją względną 1e-5
CUDA_FLOAT_TOLERANCE = 1e-5
FUNCTION_NAMES = ["sin", "poly"]
EXACT_VALUES = {"sin": 2.0, "poly": 10.0}
FUNCTION_LABELS = {"sin": "sin(x) na [0, π]", "poly": "3(x−1)²+4 na [0, 2]"}
METHOD_NAMES = ["classic", "stratified"]
METHOD_LABELS = {"classic": "klasyczne", "stratified": "warstwowe"}
LAYER_COUNT = 10
BATCH_SIZE = 10_000
EPS_LEVELS = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
TIME_TO_EPS_THREADS = 1
TOLERANCE = 1e-9
CPU_COUNT = os.cpu_count() or 1

DEFAULT_SAMPLE_COUNTS = [10_000, 100_000, 1_000_000, 10_000_000]
DEFAULT_SEED_COUNT = 20


def default_thread_counts():
    # Potęgi dwójki do 2 * liczba wątków logicznych, plus sama liczba wątków logicznych
    # (nawet gdy nie jest potęgą dwójki, np. 24).
    counts = []
    power_of_two = 1
    while power_of_two <= 2 * CPU_COUNT:
        counts.append(power_of_two)
        power_of_two *= 2
    if CPU_COUNT not in counts:
        counts.append(CPU_COUNT)
    return sorted(counts)


def physical_core_count():
    _, cores = read_cpu_info()
    try:
        return int(cores)
    except ValueError:
        return None


def default_mpi_procs():
    # Potęgi dwójki do liczby wątków logicznych, plus liczba rdzeni fizycznych i liczba wątków
    # logicznych (np. 1, 2, 4, 8, 12, 16, 24). Bez oversubscription: MPI nie ma sensu ponad sloty.
    counts = set()
    power_of_two = 1
    while power_of_two <= CPU_COUNT:
        counts.add(power_of_two)
        power_of_two *= 2
    physical = physical_core_count()
    if physical and physical <= CPU_COUNT:
        counts.add(physical)
    counts.add(CPU_COUNT)
    return sorted(counts)


# Wartości poniżej ustawia configure() na podstawie opcji wiersza poleceń (patrz --help).
SAMPLE_COUNTS = DEFAULT_SAMPLE_COUNTS
LARGEST_N = max(SAMPLE_COUNTS)
SEEDS = list(range(1, DEFAULT_SEED_COUNT + 1))
THREAD_COUNTS = default_thread_counts()
SPEEDUP_THREADS = []
COST_THREADS = []
RUN_ENV = dict(os.environ)
OMP_WAIT_POLICY = None
MPI_ENABLED = True
MPI_PROCS = []
CUDA_ENABLED = True
CUDA_SAMPLE_COUNTS = []
CUDA_LARGEST_N = 0
CUDA_BLOCK_SIZES = []

DATA_DIR = "data"
PLOTS_DIR = "plots"
RAW_RESULTS_CSV = ""
SUMMARY_CSV = ""
COST_CSV = ""
TIME_TO_EPS_CSV = ""
REFERENCE_CSV = ""
SYSTEM_INFO_TXT = ""
MPI_RAW_CSV = ""
MPI_SUMMARY_CSV = ""
CUDA_RAW_CSV = ""
CUDA_SUMMARY_CSV = ""
CUDA_COST_CSV = ""


def parse_int_list(text, name):
    try:
        values = sorted({int(item.replace("_", "")) for item in text.split(",") if item.strip()})
    except ValueError:
        raise SystemExit(f"Błąd: --{name} oczekuje listy liczb całkowitych oddzielonych "
                         f"przecinkami, np. 1,2,4,8 (podano: {text!r})")
    if not values or values[0] < 1:
        raise SystemExit(f"Błąd: --{name} musi zawierać liczby >= 1")
    return values


def configure(args):
    global SAMPLE_COUNTS, LARGEST_N, SEEDS, THREAD_COUNTS, SPEEDUP_THREADS
    global COST_THREADS, DATA_DIR, PLOTS_DIR, RAW_RESULTS_CSV, SUMMARY_CSV, COST_CSV
    global TIME_TO_EPS_CSV, REFERENCE_CSV, SYSTEM_INFO_TXT, RUN_ENV, OMP_WAIT_POLICY
    global MPI_ENABLED, MPI_PROCS, MPI_RAW_CSV, MPI_SUMMARY_CSV
    global CUDA_ENABLED, CUDA_SAMPLE_COUNTS, CUDA_LARGEST_N
    global CUDA_BLOCK_SIZES, CUDA_RAW_CSV, CUDA_SUMMARY_CSV, CUDA_COST_CSV

    if args.threads:
        THREAD_COUNTS = parse_int_list(args.threads, "threads")
    if 1 not in THREAD_COUNTS:
        raise SystemExit("Błąd: siatka wątków musi zawierać 1 (punkt odniesienia dla S(p))")
    SPEEDUP_THREADS = [count for count in THREAD_COUNTS if count <= CPU_COUNT]
    # Podział kosztu: p = 1 oraz największe p nieprzekraczające liczby wątków logicznych.
    COST_THREADS = sorted({1, max(SPEEDUP_THREADS)})

    if args.samples:
        SAMPLE_COUNTS = parse_int_list(args.samples, "samples")
    bad = [n for n in SAMPLE_COUNTS if n % LAYER_COUNT != 0 or n // LAYER_COUNT < 2]
    if bad:
        raise SystemExit(f"Błąd: N musi być podzielne przez {LAYER_COUNT} (liczba warstw) i "
                         f">= {2 * LAYER_COUNT}; zły N: {bad}")
    LARGEST_N = max(SAMPLE_COUNTS)

    if args.seeds < 2:
        raise SystemExit("Błąd: --seeds musi być >= 2 (odchylenie standardowe)")
    if args.seeds < 5:
        print("Uwaga: wymagane jest co najmniej 5 ziaren do raportu; mniej tylko do szybkich prób.")
    SEEDS = list(range(1, args.seeds + 1))

    DATA_DIR = args.data_dir
    PLOTS_DIR = args.plots_dir
    RAW_RESULTS_CSV = os.path.join(DATA_DIR, "raw_results.csv")
    SUMMARY_CSV = os.path.join(DATA_DIR, "summary.csv")
    COST_CSV = os.path.join(DATA_DIR, "cost_breakdown.csv")
    TIME_TO_EPS_CSV = os.path.join(DATA_DIR, "time_to_eps.csv")
    REFERENCE_CSV = os.path.join(DATA_DIR, "reference_check.csv")
    SYSTEM_INFO_TXT = os.path.join(DATA_DIR, "system_info.txt")
    MPI_RAW_CSV = os.path.join(DATA_DIR, "mpi_raw_results.csv")
    MPI_SUMMARY_CSV = os.path.join(DATA_DIR, "mpi_summary.csv")

    MPI_ENABLED = not args.skip_mpi
    MPI_PROCS = parse_int_list(args.mpi_procs, "mpi-procs") if args.mpi_procs \
        else default_mpi_procs()
    if 1 not in MPI_PROCS:
        raise SystemExit("Błąd: siatka procesów MPI musi zawierać 1 (punkt odniesienia dla S(p))")
    if max(MPI_PROCS) > CPU_COUNT:
        raise SystemExit(f"Błąd: liczba procesów MPI nie może przekraczać liczby wątków "
                         f"logicznych ({CPU_COUNT})")

    CUDA_RAW_CSV = os.path.join(DATA_DIR, "cuda_raw_results.csv")
    CUDA_SUMMARY_CSV = os.path.join(DATA_DIR, "cuda_summary.csv")
    CUDA_COST_CSV = os.path.join(DATA_DIR, "cuda_cost_breakdown.csv")
    CUDA_ENABLED = not args.skip_cuda
    CUDA_SAMPLE_COUNTS = parse_int_list(args.cuda_samples, "cuda-samples") if args.cuda_samples \
        else sorted(set(SAMPLE_COUNTS) | set(DEFAULT_CUDA_EXTRA_SAMPLES))
    bad = [n for n in CUDA_SAMPLE_COUNTS if n % LAYER_COUNT != 0 or n // LAYER_COUNT < 2]
    if bad:
        raise SystemExit(f"Błąd: N dla GPU musi być podzielne przez {LAYER_COUNT}; zły N: {bad}")
    CUDA_LARGEST_N = max(CUDA_SAMPLE_COUNTS)
    CUDA_BLOCK_SIZES = parse_int_list(args.cuda_blocks, "cuda-blocks") if args.cuda_blocks \
        else DEFAULT_CUDA_BLOCKS
    bad = [b for b in CUDA_BLOCK_SIZES if b < 32 or b > 1024 or b & (b - 1)]
    if bad:
        raise SystemExit(f"Błąd: rozmiar bloku musi być potęgą dwójki od 32 do 1024; zły: {bad}")

    OMP_WAIT_POLICY = args.omp_wait_policy
    RUN_ENV = dict(os.environ)
    if OMP_WAIT_POLICY:
        RUN_ENV["OMP_WAIT_POLICY"] = OMP_WAIT_POLICY


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Eksperymenty Monte Carlo (O06): pomiary, statystyki i wykresy. "
                    "Bez opcji uruchamia pełną, domyślną konfigurację.",
        epilog=f"Ten komputer: {CPU_COUNT} wątków logicznych. Domyślna siatka wątków: "
               f"{','.join(map(str, default_thread_counts()))}. Przykład szybkiej próby: "
               f"--threads 1,4,8 --seeds 5 --samples 10000,1000000 "
               f"--data-dir data_test --plots-dir plots_test")
    parser.add_argument("--threads", help="siatka liczby wątków OpenMP, np. 1,2,4,8,12; "
                        "musi zawierać 1 (domyślnie: potęgi dwójki do 2x wątków logicznych "
                        "plus liczba wątków logicznych)")
    parser.add_argument("--samples", help="siatka N, np. 10000,1000000 (domyślnie: "
                        "10000,100000,1000000,10000000); N podzielne przez 10")
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEED_COUNT,
                        help="liczba ziaren na konfigurację (domyślnie 20)")
    parser.add_argument("--data-dir", default="data",
                        help="katalog na CSV i system_info.txt (domyślnie data)")
    parser.add_argument("--plots-dir", default="plots",
                        help="katalog na wykresy i README (domyślnie plots)")
    parser.add_argument("--omp-wait-policy", choices=["active", "passive"], default=None,
                        help="ustawia OMP_WAIT_POLICY dla uruchomień mc_app; 'passive' usuwa "
                             "zapaść czasu przy p = liczbie wątków logicznych "
                             "(domyślnie: ustawienie systemu)")
    parser.add_argument("--mpi-procs", help="siatka liczby procesów MPI, np. 1,2,4,8,12; "
                        "musi zawierać 1 (domyślnie: potęgi dwójki do liczby wątków logicznych "
                        "plus liczba rdzeni fizycznych i wątków logicznych)")
    parser.add_argument("--skip-mpi", action="store_true",
                        help="pomiń wersję MPI (np. na komputerze bez Open MPI)")
    parser.add_argument("--cuda-samples", help="siatka N dla GPU (domyślnie: siatka CPU "
                        "plus 100000000 i 1000000000)")
    parser.add_argument("--cuda-blocks", help="rozmiary bloku GPU do zbadania przy największym N, "
                        "np. 64,256,1024 (domyślnie 32,64,128,256,512,1024)")
    parser.add_argument("--skip-cuda", action="store_true",
                        help="pomiń wersję CUDA (np. na komputerze bez karty NVIDIA)")
    return parser.parse_args()

RAW_FIELDS = ["func", "method", "timing", "samples", "layers", "batch", "threads", "seed",
              "oversubscribed", "estimate", "error", "ci_low", "ci_high", "std_error",
              "time_core_sec", "time_agg_sec", "time_wall_sec", "samples_per_sec"]
SUMMARY_FIELDS = ["func", "method", "samples", "layers", "batch", "threads", "oversubscribed",
                  "runs", "median_time_core_sec", "q25_time_core_sec", "q75_time_core_sec",
                  "std_time_core_sec", "median_time_agg_sec", "median_time_wall_sec",
                  "median_samples_per_sec", "median_error", "q25_error", "q75_error",
                  "median_std_error", "ci_coverage"]
COST_FIELDS = ["func", "method", "samples", "layers", "batch", "threads",
               "median_full_core_sec", "median_rng_sec", "median_func_sec", "median_agg_sec",
               "share_rng", "share_func", "share_agg"]
TIME_TO_EPS_FIELDS = ["func", "method", "eps", "reached", "samples", "threads",
                      "median_time_core_sec", "median_error"]
MPI_RAW_FIELDS = ["processes" if f == "threads" else f for f in RAW_FIELDS]
MPI_SUMMARY_FIELDS = ["processes" if f == "threads" else f for f in SUMMARY_FIELDS]
CUDA_RAW_FIELDS = ["func", "method", "precision", "timing", "samples", "layers", "block",
                   "blocks_per_layer", "seed", "estimate", "error", "ci_low", "ci_high",
                   "std_error", "time_core_sec", "time_agg_sec", "time_full_sec",
                   "time_wall_sec", "samples_per_sec"]
CUDA_SUMMARY_FIELDS = ["func", "method", "precision", "samples", "layers", "block",
                       "blocks_per_layer", "runs", "median_time_core_sec", "q25_time_core_sec",
                       "q75_time_core_sec", "std_time_core_sec", "median_time_agg_sec",
                       "median_time_full_sec", "median_time_wall_sec", "median_samples_per_sec",
                       "median_error", "q25_error", "q75_error", "median_std_error",
                       "ci_coverage"]
CUDA_COST_FIELDS = ["func", "method", "precision", "samples", "block", "median_full_core_sec",
                    "median_rng_sec", "median_func_sec", "median_agg_sec", "share_rng",
                    "share_func", "share_agg"]
REFERENCE_FIELDS = ["check", "func", "method", "samples", "threads", "batch",
                    "value_reference", "value_tested", "abs_diff", "passed"]


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def quartiles(values):
    q25, _, q75 = statistics.quantiles(values, n=4, method="inclusive")
    return q25, q75


def build_arguments(func, method, samples, threads, seed, timing, batch, impl):
    command = [EXECUTABLE_PATH, "--func", func, "--method", method, "--samples", str(samples),
               "--threads", str(threads), "--seed", str(seed), "--batch", str(batch),
               "--timing", timing, "--impl", impl]
    if method == "stratified":
        command += ["--layers", str(LAYER_COUNT)]
    return command


def parse_output(stdout):
    fields = stdout.strip().split(",")
    estimate, absolute_error, ci_low, ci_high, std_error, time_core, time_agg = map(float, fields)
    return {"estimate": estimate, "error": absolute_error, "ci_low": ci_low,
            "ci_high": ci_high, "std_error": std_error,
            "time_core_sec": time_core, "time_agg_sec": time_agg}


def run_one(func, method, samples, threads, seed, timing="full", batch=BATCH_SIZE, impl="omp"):
    command = build_arguments(func, method, samples, threads, seed, timing, batch, impl)
    start = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, env=RUN_ENV)
    wall_time = time.perf_counter() - start
    if completed.returncode != 0:
        raise RuntimeError(f"Błąd dla {command}: {completed.stderr.strip()}")
    row = parse_output(completed.stdout)
    row.update({
        "func": func, "method": method, "timing": timing, "samples": samples,
        "layers": LAYER_COUNT if method == "stratified" else 0, "batch": batch,
        "threads": threads, "seed": seed, "oversubscribed": int(threads > CPU_COUNT),
        "time_wall_sec": wall_time,
        "samples_per_sec": samples / max(row["time_core_sec"], 1e-12),
    })
    return row


def build_mpi_arguments(func, method, samples, procs, seed, timing, batch):
    command = ["mpirun"] + MPIRUN_FLAGS + ["-np", str(procs), MPI_EXECUTABLE_PATH,
               "--func", func, "--method", method, "--samples", str(samples),
               "--seed", str(seed), "--batch", str(batch), "--timing", timing]
    if method == "stratified":
        command += ["--layers", str(LAYER_COUNT)]
    return command


def run_mpi_one(func, method, samples, procs, seed, timing="full", batch=BATCH_SIZE):
    command = build_mpi_arguments(func, method, samples, procs, seed, timing, batch)
    start = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, env=RUN_ENV)
    wall_time = time.perf_counter() - start
    if completed.returncode != 0:
        raise RuntimeError(f"Błąd dla {' '.join(command)}: {completed.stderr.strip()}")
    # Wynik to ostatnia niepusta linia stdout (mpirun może dopisać własne komunikaty)
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    row = parse_output(lines[-1])
    row.update({
        "func": func, "method": method, "timing": timing, "samples": samples,
        "layers": LAYER_COUNT if method == "stratified" else 0, "batch": batch,
        "processes": procs, "seed": seed, "oversubscribed": 0,
        "time_wall_sec": wall_time,
        "samples_per_sec": samples / max(row["time_core_sec"], 1e-12),
    })
    return row


def build_cuda_arguments(func, method, samples, seed, precision, block, blocks, timing):
    command = [CUDA_EXECUTABLE_PATH, "--func", func, "--method", method, "--samples",
               str(samples), "--seed", str(seed), "--precision", precision, "--block", str(block),
               "--blocks", str(blocks), "--timing", timing]
    if method == "stratified":
        command += ["--layers", str(LAYER_COUNT)]
    return command


def run_cuda_one(func, method, samples, seed, precision, block=CUDA_DEFAULT_BLOCK, blocks=0,
                 timing="full"):
    command = build_cuda_arguments(func, method, samples, seed, precision, block, blocks, timing)
    start = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, env=RUN_ENV)
    wall_time = time.perf_counter() - start
    if completed.returncode != 0:
        raise RuntimeError(f"Błąd dla {' '.join(command)}: {completed.stderr.strip()}")
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    fields = lines[-1].strip().split(",")
    (estimate, absolute_error, ci_low, ci_high, std_error, time_core, time_agg,
     time_full) = map(float, fields[:8])
    return {
        "func": func, "method": method, "precision": precision, "timing": timing,
        "samples": samples, "layers": LAYER_COUNT if method == "stratified" else 0,
        "block": block, "blocks_per_layer": int(fields[8]), "seed": seed,
        "estimate": estimate, "error": absolute_error, "ci_low": ci_low, "ci_high": ci_high,
        "std_error": std_error, "time_core_sec": time_core, "time_agg_sec": time_agg,
        "time_full_sec": time_full, "time_wall_sec": wall_time,
        "samples_per_sec": samples / max(time_core, 1e-12),
    }


def warm_up(func, method, samples, threads, timing):
    # Rozgrzewka: jedno uruchomienie bez zapisu do CSV
    run_one(func, method, samples, threads, seed=0, timing=timing)


def check_reference():
    rows = []
    for func, method in product(FUNCTION_NAMES, METHOD_NAMES):
        for samples, seed in product([10_000, 1_000_000], [1, 2]):
            reference = run_one(func, method, samples, 1, seed, impl="seq")
            variants = [
                ("omp, p=1", 1, BATCH_SIZE),
                ("omp, p=2", 2, BATCH_SIZE),
                (f"omp, p={CPU_COUNT}", CPU_COUNT, BATCH_SIZE),
                ("omp, partia=1000", CPU_COUNT, 1000),
                ("omp, partia > N", CPU_COUNT, 10**9),
            ]
            for name, threads, batch in variants:
                tested = run_one(func, method, samples, threads, seed, batch=batch)
                diff = abs(tested["estimate"] - reference["estimate"])
                limit = TOLERANCE * max(1.0, abs(reference["estimate"]))
                rows.append({"check": f"seq vs {name}, seed={seed}", "func": func,
                             "method": method, "samples": samples, "threads": threads,
                             "batch": batch,
                             "value_reference": reference["estimate"],
                             "value_tested": tested["estimate"],
                             "abs_diff": diff, "passed": int(diff <= limit)})

    edge_cases = [
        ("N = 2 (klasyczne)", ["--func", "sin", "--method", "classic", "--samples", "2"], 0),
        ("N niepodzielne przez K", ["--func", "sin", "--method", "stratified", "--samples", "10001",
                                    "--layers", "10"], 1),
        ("partia = 0", ["--func", "sin", "--samples", "100", "--batch", "0"], 1),
        ("nieznana funkcja", ["--func", "xyz", "--samples", "100"], 1),
        ("tryb rng z --impl seq", ["--func", "sin", "--samples", "100", "--timing", "rng",
                                   "--impl", "seq"], 1),
    ]
    for name, arguments, expected_code in edge_cases:
        completed = subprocess.run([EXECUTABLE_PATH] + arguments, capture_output=True, text=True,
                                   env=RUN_ENV)
        rows.append({"check": f"przypadek brzegowy: {name}", "func": "", "method": "",
                     "samples": "", "threads": "", "batch": "", "value_reference": "",
                     "value_tested": "", "abs_diff": "",
                     "passed": int(completed.returncode == expected_code)})

    if MPI_ENABLED:
        rows += check_mpi_reference()
    if CUDA_ENABLED:
        rows += check_cuda_reference()

    write_csv(REFERENCE_CSV, REFERENCE_FIELDS, rows)
    failed = [row for row in rows if not row["passed"]]
    if failed:
        raise RuntimeError(f"Sprawdzenie poprawności nie przeszło: {len(failed)} przypadków, "
                           f"zobacz {REFERENCE_CSV}")
    print(f"Sprawdzenie poprawności: {len(rows)} przypadków, wszystkie przeszły.")


def check_mpi_reference():
    # MPI vs referencja sekwencyjna. Procesy sumują partie w innej kolejności niż seq,
    # więc wynik może różnić się o zaokrąglenia (rzędu 1e-15); tolerancja jak dla OpenMP.
    rows = []
    max_procs = max(MPI_PROCS)
    variants = [(f"mpi, np={procs}", procs, BATCH_SIZE) for procs in sorted({1, 2, 3, max_procs})]
    variants += [(f"mpi, np={max_procs}, partia=1000", max_procs, 1000),
                 (f"mpi, np={max_procs}, partia > N", max_procs, 10**9)]
    for func, method in product(FUNCTION_NAMES, METHOD_NAMES):
        for samples, seed in product([10_000, 1_000_000], [1, 2]):
            reference = run_one(func, method, samples, 1, seed, impl="seq")
            for name, procs, batch in variants:
                tested = run_mpi_one(func, method, samples, procs, seed, batch=batch)
                diff = abs(tested["estimate"] - reference["estimate"])
                limit = TOLERANCE * max(1.0, abs(reference["estimate"]))
                rows.append({"check": f"seq vs {name}, seed={seed}", "func": func,
                             "method": method, "samples": samples, "threads": procs,
                             "batch": batch,
                             "value_reference": reference["estimate"],
                             "value_tested": tested["estimate"],
                             "abs_diff": diff, "passed": int(diff <= limit)})

    edge_cases = [
        ("mpi: --impl seq niedostępne", ["--func", "sin", "--samples", "100", "--impl", "seq"]),
        ("mpi: nieznana funkcja", ["--func", "xyz", "--samples", "100"]),
        ("mpi: N niepodzielne przez K", ["--func", "sin", "--method", "stratified",
                                         "--samples", "10001", "--layers", "10"]),
    ]
    for name, arguments in edge_cases:
        command = ["mpirun"] + MPIRUN_FLAGS + ["-np", "2", MPI_EXECUTABLE_PATH] + arguments
        completed = subprocess.run(command, capture_output=True, text=True, env=RUN_ENV)
        rows.append({"check": f"przypadek brzegowy: {name}", "func": "", "method": "",
                     "samples": "", "threads": 2, "batch": "", "value_reference": "",
                     "value_tested": "", "abs_diff": "",
                     "passed": int(completed.returncode != 0)})
    return rows


def check_cuda_reference():
    # GPU vs referencja sekwencyjna. double: ta sama tolerancja co CPU (różnice tylko z kolejności
    # dodawania i funkcji sin na GPU). float: tolerancja względna 1e-5 (mniej cyfr znaczących).
    rows = []
    variants = [(precision, block, 0) for precision in CUDA_PRECISIONS for block in (32, 256, 1024)]
    variants.append(("double", 256, 1))  # jeden blok na warstwę: długa pętla grid-stride
    for func, method in product(FUNCTION_NAMES, METHOD_NAMES):
        for samples, seed in product([10_000, 1_000_000], [1, 2]):
            reference = run_one(func, method, samples, 1, seed, impl="seq")
            for precision, block, blocks in variants:
                tested = run_cuda_one(func, method, samples, seed, precision, block, blocks)
                diff = abs(tested["estimate"] - reference["estimate"])
                tolerance = TOLERANCE if precision == "double" else CUDA_FLOAT_TOLERANCE
                limit = tolerance * max(1.0, abs(reference["estimate"]))
                note = ", 1 blok na warstwę" if blocks == 1 else ""
                rows.append({"check": f"seq vs cuda {precision}, blok={block}{note}, seed={seed}",
                             "func": func, "method": method, "samples": samples,
                             "threads": block, "batch": "",
                             "value_reference": reference["estimate"],
                             "value_tested": tested["estimate"],
                             "abs_diff": diff, "passed": int(diff <= limit)})

    edge_cases = [
        ("cuda: blok 100 (nie potęga dwójki)", ["--block", "100"]),
        ("cuda: nieznana precyzja", ["--precision", "half"]),
        ("cuda: --impl seq niedostępne", ["--impl", "seq"]),
        ("cuda: N niepodzielne przez K", ["--method", "stratified", "--samples", "10001",
                                          "--layers", "10"]),
    ]
    for name, arguments in edge_cases:
        command = [CUDA_EXECUTABLE_PATH, "--func", "sin", "--samples", "1000"] + arguments
        completed = subprocess.run(command, capture_output=True, text=True, env=RUN_ENV)
        rows.append({"check": f"przypadek brzegowy: {name}", "func": "", "method": "",
                     "samples": "", "threads": "", "batch": "", "value_reference": "",
                     "value_tested": "", "abs_diff": "",
                     "passed": int(completed.returncode != 0)})
    return rows


def collect_cuda_runs():
    # Dla każdej funkcji, metody i precyzji: siatka N przy domyślnym bloku, siatka bloków
    # przy największym N oraz tryb rng (koszt generatora) przy największym N
    configs = []
    for func, method, precision in product(FUNCTION_NAMES, METHOD_NAMES, CUDA_PRECISIONS):
        for samples in CUDA_SAMPLE_COUNTS:
            configs.append((func, method, precision, samples, CUDA_DEFAULT_BLOCK, "full"))
        for block in CUDA_BLOCK_SIZES:
            if block != CUDA_DEFAULT_BLOCK:
                configs.append((func, method, precision, CUDA_LARGEST_N, block, "full"))
        configs.append((func, method, precision, CUDA_LARGEST_N, CUDA_DEFAULT_BLOCK, "rng"))
    rows = []
    for done, (func, method, precision, samples, block, timing) in enumerate(configs, 1):
        run_cuda_one(func, method, samples, 0, precision, block, timing=timing)  # rozgrzewka
        for seed in SEEDS:
            rows.append(run_cuda_one(func, method, samples, seed, precision, block,
                                     timing=timing))
        print(f"[CUDA {done}/{len(configs)}] {func} {method} {precision} N={samples} "
              f"blok={block} {timing}")
    return rows


def summarize_cuda(rows):
    groups = {}
    for row in rows:
        if row["timing"] == "full":
            key = (row["func"], row["method"], row["precision"], row["samples"], row["block"])
            groups.setdefault(key, []).append(row)
    summary = []
    for (func, method, precision, samples, block), group in groups.items():
        times = [row["time_core_sec"] for row in group]
        errors = [row["error"] for row in group]
        covered = [row["ci_low"] <= EXACT_VALUES[func] <= row["ci_high"] for row in group]
        time_q25, time_q75 = quartiles(times)
        error_q25, error_q75 = quartiles(errors)
        summary.append({
            "func": func, "method": method, "precision": precision, "samples": samples,
            "layers": group[0]["layers"], "block": block,
            "blocks_per_layer": group[0]["blocks_per_layer"], "runs": len(group),
            "median_time_core_sec": statistics.median(times),
            "q25_time_core_sec": time_q25, "q75_time_core_sec": time_q75,
            "std_time_core_sec": statistics.stdev(times),
            "median_time_agg_sec": statistics.median(row["time_agg_sec"] for row in group),
            "median_time_full_sec": statistics.median(row["time_full_sec"] for row in group),
            "median_time_wall_sec": statistics.median(row["time_wall_sec"] for row in group),
            "median_samples_per_sec": statistics.median(row["samples_per_sec"] for row in group),
            "median_error": statistics.median(errors),
            "q25_error": error_q25, "q75_error": error_q75,
            "median_std_error": statistics.median(row["std_error"] for row in group),
            "ci_coverage": sum(covered) / len(covered),
        })
    return summary


def build_cuda_cost(cuda_index, rows):
    rng_groups = {}
    for row in rows:
        if row["timing"] == "rng":
            key = (row["func"], row["method"], row["precision"], row["samples"], row["block"])
            rng_groups.setdefault(key, []).append(row["time_core_sec"])
    cost_rows = []
    for func, method, precision in product(FUNCTION_NAMES, METHOD_NAMES, CUDA_PRECISIONS):
        key = (func, method, precision, CUDA_LARGEST_N, CUDA_DEFAULT_BLOCK)
        full = cuda_index[key]
        rng_time = statistics.median(rng_groups[key])
        full_time = full["median_time_core_sec"]
        func_time = max(full_time - rng_time, 0.0)
        agg_time = full["median_time_agg_sec"]
        total = rng_time + func_time + agg_time
        cost_rows.append({
            "func": func, "method": method, "precision": precision,
            "samples": CUDA_LARGEST_N, "block": CUDA_DEFAULT_BLOCK,
            "median_full_core_sec": full_time, "median_rng_sec": rng_time,
            "median_func_sec": func_time, "median_agg_sec": agg_time,
            "share_rng": rng_time / total, "share_func": func_time / total,
            "share_agg": agg_time / total,
        })
    return cost_rows


def collect_mpi_runs():
    rows = []
    total = len(FUNCTION_NAMES) * len(METHOD_NAMES) * len(SAMPLE_COUNTS) * len(MPI_PROCS)
    done = 0
    for func, method, samples, procs in product(FUNCTION_NAMES, METHOD_NAMES,
                                                SAMPLE_COUNTS, MPI_PROCS):
        run_mpi_one(func, method, samples, procs, seed=0)  # rozgrzewka, bez zapisu
        for seed in SEEDS:
            rows.append(run_mpi_one(func, method, samples, procs, seed))
        done += 1
        print(f"[MPI {done}/{total}] {func} {method} N={samples} np={procs}")
    return rows


def collect_main_runs():
    rows = []
    total = len(FUNCTION_NAMES) * len(METHOD_NAMES) * len(SAMPLE_COUNTS) * len(THREAD_COUNTS)
    done = 0
    for func, method, samples, threads in product(FUNCTION_NAMES, METHOD_NAMES,
                                                  SAMPLE_COUNTS, THREAD_COUNTS):
        warm_up(func, method, samples, threads, "full")
        for seed in SEEDS:
            rows.append(run_one(func, method, samples, threads, seed, timing="full"))
        done += 1
        print(f"[{done}/{total}] {func} {method} N={samples} p={threads}")
    return rows


def collect_rng_runs():
    rows = []
    for func, method, samples, threads in product(FUNCTION_NAMES, METHOD_NAMES,
                                                  SAMPLE_COUNTS, COST_THREADS):
        warm_up(func, method, samples, threads, "rng")
        for seed in SEEDS:
            rows.append(run_one(func, method, samples, threads, seed, timing="rng"))
    return rows


def summarize(rows, worker_field="threads"):
    groups = {}
    for row in rows:
        key = (row["func"], row["method"], row["samples"], row[worker_field])
        groups.setdefault(key, []).append(row)

    summary = []
    for (func, method, samples, threads), group in groups.items():
        times = [row["time_core_sec"] for row in group]
        errors = [row["error"] for row in group]
        covered = [row["ci_low"] <= EXACT_VALUES[func] <= row["ci_high"] for row in group]
        time_q25, time_q75 = quartiles(times)
        error_q25, error_q75 = quartiles(errors)
        summary.append({
            "func": func, "method": method, "samples": samples,
            "layers": group[0]["layers"], "batch": group[0]["batch"], worker_field: threads,
            "oversubscribed": int(threads > CPU_COUNT), "runs": len(group),
            "median_time_core_sec": statistics.median(times),
            "q25_time_core_sec": time_q25, "q75_time_core_sec": time_q75,
            "std_time_core_sec": statistics.stdev(times),
            "median_time_agg_sec": statistics.median(row["time_agg_sec"] for row in group),
            "median_time_wall_sec": statistics.median(row["time_wall_sec"] for row in group),
            "median_samples_per_sec": statistics.median(row["samples_per_sec"] for row in group),
            "median_error": statistics.median(errors),
            "q25_error": error_q25, "q75_error": error_q75,
            "median_std_error": statistics.median(row["std_error"] for row in group),
            "ci_coverage": sum(covered) / len(covered),
        })
    return summary


def build_cost_breakdown(index, rng_rows):
    rng_groups = {}
    for row in rng_rows:
        key = (row["func"], row["method"], row["samples"], row["threads"])
        rng_groups.setdefault(key, []).append(row["time_core_sec"])

    rows = []
    for func, method, samples, threads in product(FUNCTION_NAMES, METHOD_NAMES,
                                                  SAMPLE_COUNTS, COST_THREADS):
        full = index[(func, method, samples, threads)]
        rng_time = statistics.median(rng_groups[(func, method, samples, threads)])
        full_time = full["median_time_core_sec"]
        func_time = max(full_time - rng_time, 0.0)
        agg_time = full["median_time_agg_sec"]
        total = rng_time + func_time + agg_time
        rows.append({
            "func": func, "method": method, "samples": samples, "layers": full["layers"],
            "batch": full["batch"], "threads": threads,
            "median_full_core_sec": full_time, "median_rng_sec": rng_time,
            "median_func_sec": func_time, "median_agg_sec": agg_time,
            "share_rng": rng_time / total, "share_func": func_time / total,
            "share_agg": agg_time / total,
        })
    return rows


def build_time_to_eps(index):
    rows = []
    for func, method, eps in product(FUNCTION_NAMES, METHOD_NAMES, EPS_LEVELS):
        found = None
        for samples in SAMPLE_COUNTS:
            row = index[(func, method, samples, TIME_TO_EPS_THREADS)]
            if row["median_error"] <= eps:
                found = row
                break
        rows.append({
            "func": func, "method": method, "eps": eps, "reached": int(found is not None),
            "samples": found["samples"] if found else "",
            "threads": TIME_TO_EPS_THREADS,
            "median_time_core_sec": found["median_time_core_sec"] if found else "",
            "median_error": found["median_error"] if found else "",
        })
    return rows


def read_cpu_info():
    try:
        with open("/proc/cpuinfo") as cpuinfo:
            lines = cpuinfo.read().splitlines()
    except OSError:
        return "nieznany", "nieznana"
    model = next((line.split(":", 1)[1].strip() for line in lines
                  if line.startswith("model name")), "nieznany")
    cores = next((line.split(":", 1)[1].strip() for line in lines
                  if line.startswith("cpu cores")), "nieznana")
    return model, cores


def mpi_version():
    try:
        completed = subprocess.run(["mpirun", "--version"], capture_output=True, text=True)
    except OSError:
        return "nieznana"
    # Zależnie od wersji Open MPI wersja trafia na stdout albo stderr
    lines = [line for line in (completed.stdout + completed.stderr).splitlines() if line.strip()]
    return lines[0] if lines else "nieznana"


def gpu_info():
    try:
        completed = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                    "--format=csv,noheader"], capture_output=True, text=True)
    except OSError:
        return "nieznana"
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    return lines[0] if lines else "nieznana"


def nvcc_version():
    try:
        completed = subprocess.run(["nvcc", "--version"], capture_output=True, text=True)
    except OSError:
        return "nieznana"
    lines = [line for line in completed.stdout.splitlines() if "release" in line]
    return lines[0].strip() if lines else "nieznana"


def write_system_info():
    model, physical_cores = read_cpu_info()
    compiler = subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout
    lines = [
        f"Data pomiarów: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"System: {platform.platform()}",
        f"Procesor: {model}",
        f"Rdzenie fizyczne: {physical_cores}",
        f"Wątki logiczne (os.cpu_count): {CPU_COUNT}",
        f"Kompilator: {compiler.splitlines()[0] if compiler else 'nieznany'}",
        "Flagi kompilacji: -O3 -fopenmp -Wall -Wextra",
        f"Python: {sys.version.split()[0]}",
        f"matplotlib: {matplotlib.__version__}",
        f"Rozmiar partii: {BATCH_SIZE}",
        f"Liczba ziaren: {len(SEEDS)}",
        f"Liczba warstw (stratified): {LAYER_COUNT}",
        f"Siatka N: {SAMPLE_COUNTS}",
        f"Siatka p: {THREAD_COUNTS}",
        f"OMP_WAIT_POLICY: {OMP_WAIT_POLICY or 'domyślne (nie ustawiono)'}",
        f"MPI: {mpi_version() if MPI_ENABLED else 'pominięte (--skip-mpi)'}",
        f"Siatka procesów MPI: {MPI_PROCS if MPI_ENABLED else '-'} "
        f"(mpirun {' '.join(MPIRUN_FLAGS)}, 1 wątek na proces, MPI lokalne: 1 komputer)",
        f"GPU: {gpu_info() if CUDA_ENABLED else 'pominięte (--skip-cuda)'}",
        f"CUDA (nvcc): {nvcc_version() if CUDA_ENABLED else '-'}",
        f"Siatka N dla GPU: {CUDA_SAMPLE_COUNTS if CUDA_ENABLED else '-'}",
        f"Rozmiary bloku GPU: {CUDA_BLOCK_SIZES if CUDA_ENABLED else '-'} "
        f"(domyślny {CUDA_DEFAULT_BLOCK}); precyzje: {', '.join(CUDA_PRECISIONS)}",
    ]
    with open(SYSTEM_INFO_TXT, "w", encoding="utf-8") as info_file:
        info_file.write("\n".join(lines) + "\n")


def main():
    if os.name == "nt":
        raise SystemExit("Ten skrypt trzeba uruchomić w Ubuntu (WSL), nie w PowerShellu/Windows: "
                         "potrzebuje make, gcc i mpirun. Otwórz terminal Ubuntu i wpisz:\n"
                         "  cd /mnt/c/Users/Komputer/Desktop/sem9/prir/Monte-Carlo-Parallel-Benchmark\n"
                         "  python3 scripts/run_experiments.py ...")
    configure(parse_arguments())
    print(f"Konfiguracja: p={THREAD_COUNTS}, N={SAMPLE_COUNTS}, ziarna={len(SEEDS)}, "
          f"dane -> {DATA_DIR}/, wykresy -> {PLOTS_DIR}/, "
          f"OMP_WAIT_POLICY={OMP_WAIT_POLICY or 'domyślne'}, "
          f"MPI: {MPI_PROCS if MPI_ENABLED else 'pominięte'}, "
          f"CUDA: {'N=' + str(CUDA_SAMPLE_COUNTS) if CUDA_ENABLED else 'pominięte'}")
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    subprocess.run(["make", "clean"], check=True)
    subprocess.run(["make"], check=True)
    if MPI_ENABLED:
        if not shutil.which("mpicc") or not shutil.which("mpirun"):
            raise SystemExit("Brak Open MPI (mpicc/mpirun). Zainstaluj: sudo apt install "
                             "openmpi-bin libopenmpi-dev, albo uruchom skrypt z --skip-mpi")
        subprocess.run(["make", "mpi"], check=True)
    if CUDA_ENABLED:
        if not shutil.which("nvcc"):
            raise SystemExit("Brak nvcc (CUDA Toolkit). Zainstaluj CUDA w WSL albo uruchom skrypt "
                             "z --skip-cuda")
        subprocess.run(["make", "cuda"], check=True)
    write_system_info()
    check_reference()

    main_rows = collect_main_runs()
    rng_rows = collect_rng_runs()
    write_csv(RAW_RESULTS_CSV, RAW_FIELDS, main_rows + rng_rows)

    summary = summarize(main_rows)
    write_csv(SUMMARY_CSV, SUMMARY_FIELDS, summary)
    index = {(row["func"], row["method"], row["samples"], row["threads"]): row
             for row in summary}

    mpi_rows = []
    if MPI_ENABLED:
        mpi_rows = collect_mpi_runs()
        write_csv(MPI_RAW_CSV, MPI_RAW_FIELDS, mpi_rows)
        mpi_summary = summarize(mpi_rows, worker_field="processes")
        write_csv(MPI_SUMMARY_CSV, MPI_SUMMARY_FIELDS, mpi_summary)

    cuda_rows, cuda_index, cuda_cost_rows = [], None, []
    if CUDA_ENABLED:
        cuda_rows = collect_cuda_runs()
        write_csv(CUDA_RAW_CSV, CUDA_RAW_FIELDS, cuda_rows)
        cuda_summary = summarize_cuda(cuda_rows)
        write_csv(CUDA_SUMMARY_CSV, CUDA_SUMMARY_FIELDS, cuda_summary)
        cuda_index = {(row["func"], row["method"], row["precision"], row["samples"],
                       row["block"]): row for row in cuda_summary}
        cuda_cost_rows = build_cuda_cost(cuda_index, cuda_rows)
        write_csv(CUDA_COST_CSV, CUDA_COST_FIELDS, cuda_cost_rows)

    cost_rows = build_cost_breakdown(index, rng_rows)
    write_csv(COST_CSV, COST_FIELDS, cost_rows)
    eps_rows = build_time_to_eps(index)
    write_csv(TIME_TO_EPS_CSV, TIME_TO_EPS_FIELDS, eps_rows)

    # Wykresy i ich opis (plots/README.md, plots/wykresy.html) rysuje osobny skrypt z CSV
    make_plots.draw_all(DATA_DIR, PLOTS_DIR)

    print(f"Zapisano {len(main_rows)} przebiegów głównych i {len(rng_rows)} przebiegów RNG "
          f"do {RAW_RESULTS_CSV}, statystyki do {SUMMARY_CSV}, wykresy do {PLOTS_DIR}/.")
    if MPI_ENABLED:
        print(f"MPI: {len(mpi_rows)} przebiegów do {MPI_RAW_CSV}, statystyki do {MPI_SUMMARY_CSV}.")
    if CUDA_ENABLED:
        print(f"CUDA: {len(cuda_rows)} przebiegów do {CUDA_RAW_CSV}, statystyki do "
              f"{CUDA_SUMMARY_CSV}, podział kosztu do {CUDA_COST_CSV}.")


if __name__ == "__main__":
    main()
