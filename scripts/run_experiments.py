"""Uruchamia eksperymenty z mc_app, sprawdza poprawność, zapisuje dane, statystyki i wykresy.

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
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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
LARGEST_N_LABEL = "10⁷"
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
CUDA_LARGEST_N_LABEL = ""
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


def power_label(n):
    # 10000000 -> "10⁷", inne wartości -> "12 345"
    exponent = len(str(n)) - 1
    if n == 10 ** exponent and exponent > 1:
        return "10" + "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(digit)] for digit in str(exponent))
    return format(n, ",").replace(",", " ")


def configure(args):
    global SAMPLE_COUNTS, LARGEST_N, LARGEST_N_LABEL, SEEDS, THREAD_COUNTS, SPEEDUP_THREADS
    global COST_THREADS, DATA_DIR, PLOTS_DIR, RAW_RESULTS_CSV, SUMMARY_CSV, COST_CSV
    global TIME_TO_EPS_CSV, REFERENCE_CSV, SYSTEM_INFO_TXT, RUN_ENV, OMP_WAIT_POLICY
    global MPI_ENABLED, MPI_PROCS, MPI_RAW_CSV, MPI_SUMMARY_CSV
    global CUDA_ENABLED, CUDA_SAMPLE_COUNTS, CUDA_LARGEST_N, CUDA_LARGEST_N_LABEL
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
    LARGEST_N_LABEL = power_label(LARGEST_N)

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
    CUDA_LARGEST_N_LABEL = power_label(CUDA_LARGEST_N)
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


def remove_old_plots():
    for name in os.listdir(PLOTS_DIR):
        if name.endswith(".png"):
            os.remove(os.path.join(PLOTS_DIR, name))


def save_figure(figure, name):
    figure.tight_layout()
    figure.savefig(os.path.join(PLOTS_DIR, name), dpi=120)
    plt.close(figure)


def scaling_series(index, func, method, workers, divide_by_p):
    # Mediana S(p) (albo E(p) = S(p)/p) i słupki Q1-Q3 względem T(1) tej samej metody
    # i tej samej implementacji, dla największego N z siatki
    base = index[(func, method, LARGEST_N, 1)]["median_time_core_sec"]
    medians, lows, highs = [], [], []
    for p in workers:
        row = index[(func, method, LARGEST_N, p)]
        scale = p if divide_by_p else 1
        value = base / row["median_time_core_sec"] / scale
        medians.append(value)
        lows.append(value - base / row["q75_time_core_sec"] / scale)
        highs.append(base / row["q25_time_core_sec"] / scale - value)
    return medians, lows, highs


def scaling_lines(index, mpi_index):
    # (nazwa implementacji, indeks statystyk, siatka p, styl linii)
    lines = [("OpenMP", index, SPEEDUP_THREADS, "o-")]
    if mpi_index is not None:
        lines.append(("MPI lokalne", mpi_index, MPI_PROCS, "s--"))
    return lines


def plot_scaling(index, mpi_index, func, efficiency):
    figure, axis = plt.subplots(figsize=(7.5, 5.5))
    all_workers = set()
    for implementation, stats, workers, style in scaling_lines(index, mpi_index):
        all_workers.update(workers)
        for color, method in enumerate(METHOD_NAMES):
            medians, lows, highs = scaling_series(stats, func, method, workers, efficiency)
            axis.errorbar(workers, medians, yerr=[lows, highs], fmt=style, color=f"C{color}",
                          capsize=3, label=f"{implementation}, {METHOD_LABELS[method]}")
    ticks = sorted(all_workers)
    if efficiency:
        axis.axhline(1.0, color="gray", linestyle=":", label="idealnie: E(p) = 1")
        axis.set_ylim(0, 1.1)
        axis.set_ylabel("efektywność E(p) = S(p) / p")
        title = "Efektywność"
    else:
        axis.plot(ticks, ticks, ":", color="gray", label="idealnie: S(p) = p")
        axis.set_ylabel("przyspieszenie S(p) = T(1) / T(p)")
        title = "Przyspieszenie"
    axis.set_xticks(ticks)
    if mpi_index is not None:
        axis.set_xlabel("liczba wątków OpenMP / procesów MPI (p)")
        subtitle = "\nMPI na jednym komputerze (lokalne), nie pomiar klastra"
    else:
        axis.set_xlabel("liczba wątków p")
        subtitle = ""
    axis.set_title(f"{title}: {FUNCTION_LABELS[func]}, N = {LARGEST_N_LABEL}{subtitle}")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="lower right" if efficiency else "upper left", fontsize=9)
    save_figure(figure, f"{'efficiency' if efficiency else 'speedup'}_{func}.png")


def plot_time_to_eps(eps_rows, func):
    figure, axis = plt.subplots(figsize=(7, 5))
    for method in METHOD_NAMES:
        points = sorted([row for row in eps_rows if row["func"] == func
                         and row["method"] == method and row["reached"]],
                        key=lambda row: row["eps"])
        axis.plot([row["eps"] for row in points],
                  [row["median_time_core_sec"] for row in points], "o-",
                  label=f"{METHOD_LABELS[method]}: czas do osiągnięcia ε (p = 1)")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("docelowy błąd ε (błąd bezwzględny), skala logarytmiczna")
    axis.set_ylabel("czas rdzenia [s], skala logarytmiczna")
    axis.set_title(f"Czas do zadanej dokładności: {FUNCTION_LABELS[func]}")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(loc="best")
    save_figure(figure, f"time_to_eps_{func}.png")


def plot_error_vs_n(index, func):
    figure, axis = plt.subplots(figsize=(7, 5))
    for method in METHOD_NAMES:
        rows = [index[(func, method, samples, 1)] for samples in SAMPLE_COUNTS]
        medians = [row["median_error"] for row in rows]
        lows = [row["median_error"] - row["q25_error"] for row in rows]
        highs = [row["q75_error"] - row["median_error"] for row in rows]
        axis.errorbar(SAMPLE_COUNTS, medians, yerr=[lows, highs], fmt="o-", capsize=3,
                      label=f"{METHOD_LABELS[method]}: mediana |estymata − dokładna|")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("liczba próbek N, skala logarytmiczna")
    axis.set_ylabel("błąd bezwzględny, skala logarytmiczna")
    axis.set_title(f"Błąd estymacji vs N: {FUNCTION_LABELS[func]}")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(loc="best")
    save_figure(figure, f"error_vs_n_{func}.png")


def plot_ci_coverage(index, func):
    figure, axis = plt.subplots(figsize=(7, 5))
    for method in METHOD_NAMES:
        coverage = [index[(func, method, samples, 1)]["ci_coverage"] for samples in SAMPLE_COUNTS]
        axis.plot(SAMPLE_COUNTS, coverage, "o-",
                  label=f"{METHOD_LABELS[method]}: udział przedziałów 95% z wynikiem dokładnym")
    axis.axhline(0.95, color="gray", linestyle="--", label="oczekiwane pokrycie: 0,95")
    axis.set_xscale("log")
    axis.set_ylim(0, 1.05)
    axis.set_xlabel("liczba próbek N, skala logarytmiczna")
    axis.set_ylabel("pokrycie przedziałów ufności (0–1)")
    axis.set_title(f"Pokrycie przedziałów ufności: {FUNCTION_LABELS[func]}")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(loc="lower right")
    save_figure(figure, f"ci_coverage_{func}.png")


def plot_cost_breakdown(cost_rows, func):
    cases = [(method, threads) for method in METHOD_NAMES for threads in COST_THREADS]
    selected = [next(row for row in cost_rows if row["func"] == func
                     and row["method"] == method and row["threads"] == threads
                     and row["samples"] == LARGEST_N) for method, threads in cases]
    labels = [f"{METHOD_LABELS[row['method']]}\np = {row['threads']}\n"
              f"T = {row['median_full_core_sec'] + row['median_agg_sec']:.3f} s"
              for row in selected]
    rng = [100 * row["share_rng"] for row in selected]
    func_part = [100 * row["share_func"] for row in selected]
    agg = [100 * row["share_agg"] for row in selected]
    positions = range(len(selected))

    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.bar(positions, rng, label="generowanie liczb losowych (RNG)")
    axis.bar(positions, func_part, bottom=rng, label="funkcja podcałkowa f(x)")
    axis.bar(positions, agg, bottom=[a + b for a, b in zip(rng, func_part)],
             label="agregacja partii")
    axis.set_xticks(list(positions))
    axis.set_xticklabels(labels)
    axis.set_ylim(0, 100)
    axis.set_ylabel("udział w całkowitym czasie [%]")
    axis.set_title(f"Podział kosztu: {FUNCTION_LABELS[func]}, N = {LARGEST_N_LABEL}")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    save_figure(figure, f"cost_breakdown_{func}.png")


def plot_cuda_throughput(cuda_index, index, func):
    figure, axis = plt.subplots(figsize=(7.5, 5.5))
    for color, method in enumerate(METHOD_NAMES):
        for precision, style in zip(CUDA_PRECISIONS, ["o-", "s--"]):
            values = [cuda_index[(func, method, precision, samples, CUDA_DEFAULT_BLOCK)]
                      ["median_samples_per_sec"] for samples in CUDA_SAMPLE_COUNTS]
            axis.plot(CUDA_SAMPLE_COUNTS, values, style, color=f"C{color}",
                      label=f"GPU {precision}, {METHOD_LABELS[method]}")
    best_threads = max(SPEEDUP_THREADS)
    cpu_values = [index[(func, "classic", samples, best_threads)]["median_samples_per_sec"]
                  for samples in SAMPLE_COUNTS]
    axis.plot(SAMPLE_COUNTS, cpu_values, "^:", color="gray",
              label=f"CPU OpenMP p = {best_threads}, klasyczne")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("liczba próbek N, skala logarytmiczna")
    axis.set_ylabel("próbki na sekundę (czas rdzenia), skala logarytmiczna")
    axis.set_title(f"Przepustowość GPU: {FUNCTION_LABELS[func]}\n"
                   f"blok {CUDA_DEFAULT_BLOCK} wątków, mediana z {len(SEEDS)} ziaren")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(loc="lower right", fontsize=9)
    save_figure(figure, f"gpu_throughput_{func}.png")


def plot_cuda_block_size(cuda_index, func):
    figure, axis = plt.subplots(figsize=(7.5, 5.5))
    for color, method in enumerate(METHOD_NAMES):
        for precision, style in zip(CUDA_PRECISIONS, ["o-", "s--"]):
            rows = [cuda_index[(func, method, precision, CUDA_LARGEST_N, block)]
                    for block in CUDA_BLOCK_SIZES]
            medians = [1e3 * row["median_time_core_sec"] for row in rows]
            lows = [1e3 * (row["median_time_core_sec"] - row["q25_time_core_sec"]) for row in rows]
            highs = [1e3 * (row["q75_time_core_sec"] - row["median_time_core_sec"]) for row in rows]
            axis.errorbar(CUDA_BLOCK_SIZES, medians, yerr=[lows, highs], fmt=style,
                          color=f"C{color}", capsize=3,
                          label=f"GPU {precision}, {METHOD_LABELS[method]}")
    axis.set_xscale("log", base=2)
    axis.set_xticks(CUDA_BLOCK_SIZES)
    axis.set_xticklabels([str(block) for block in CUDA_BLOCK_SIZES])
    axis.set_yscale("log")
    axis.set_xlabel("rozmiar bloku (wątków w bloku), skala logarytmiczna")
    axis.set_ylabel("czas kernela [ms], skala logarytmiczna")
    axis.set_title(f"Wpływ rozmiaru bloku: {FUNCTION_LABELS[func]}, N = {CUDA_LARGEST_N_LABEL}")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(loc="best", fontsize=9)
    save_figure(figure, f"gpu_block_size_{func}.png")


def plot_cuda_cost(cuda_cost_rows, func):
    selected = [row for row in cuda_cost_rows if row["func"] == func]
    labels = [f"{row['precision']}\n{METHOD_LABELS[row['method']]}\n"
              f"T = {1e3 * (row['median_full_core_sec'] + row['median_agg_sec']):.2f} ms"
              for row in selected]
    rng = [100 * row["share_rng"] for row in selected]
    func_part = [100 * row["share_func"] for row in selected]
    agg = [100 * row["share_agg"] for row in selected]
    positions = range(len(selected))
    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.bar(positions, rng, label="generowanie liczb losowych (RNG)")
    axis.bar(positions, func_part, bottom=rng, label="funkcja podcałkowa f(x)")
    axis.bar(positions, agg, bottom=[a + b for a, b in zip(rng, func_part)],
             label="kopiowanie wyników i scalanie")
    axis.set_xticks(list(positions))
    axis.set_xticklabels(labels)
    axis.set_ylim(0, 100)
    axis.set_ylabel("udział w czasie [%]")
    axis.set_title(f"Podział kosztu na GPU: {FUNCTION_LABELS[func]}, N = {CUDA_LARGEST_N_LABEL}, "
                   f"blok {CUDA_DEFAULT_BLOCK}")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=9)
    save_figure(figure, f"gpu_cost_breakdown_{func}.png")


def plot_gpu_vs_cpu(index, mpi_index, cuda_index, func):
    # Porównanie przy największym N wspólnym dla CPU i GPU. Referencja: CPU, 1 wątek
    # (OpenMP p = 1), ta sama metoda. Wszędzie czas rdzenia: losowanie, f(x), sumy.
    if LARGEST_N not in CUDA_SAMPLE_COUNTS:
        return
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.8), sharey=True)
    for axis, method in zip(axes, METHOD_NAMES):
        reference = index[(func, method, LARGEST_N, 1)]["median_time_core_sec"]
        entries = [("CPU 1 wątek\n(referencja)", reference, "gray", "")]
        best_threads = min(SPEEDUP_THREADS, key=lambda p: index[(func, method, LARGEST_N, p)]
                           ["median_time_core_sec"])
        entries.append((f"OpenMP\np = {best_threads}",
                        index[(func, method, LARGEST_N, best_threads)]["median_time_core_sec"],
                        "C2", ""))
        if mpi_index is not None:
            best_procs = min(MPI_PROCS, key=lambda p: mpi_index[(func, method, LARGEST_N, p)]
                             ["median_time_core_sec"])
            entries.append((f"MPI lokalne\nnp = {best_procs}",
                            mpi_index[(func, method, LARGEST_N, best_procs)]
                            ["median_time_core_sec"], "C3", ""))
        for precision, hatch in zip(CUDA_PRECISIONS, ["", "//"]):
            entries.append((f"GPU {precision}\nblok {CUDA_DEFAULT_BLOCK}",
                            cuda_index[(func, method, precision, LARGEST_N, CUDA_DEFAULT_BLOCK)]
                            ["median_time_core_sec"], "C4", hatch))
        times_ms = [1e3 * entry[1] for entry in entries]
        for position, (label, seconds, color, hatch) in enumerate(entries):
            axis.bar(position, times_ms[position], color=color, hatch=hatch, edgecolor="black",
                     linewidth=0.5)
            axis.text(position, times_ms[position] * 1.12, f"S = {reference / seconds:.1f}",
                      ha="center", fontsize=9)
        axis.set_yscale("log")
        axis.set_xticks(range(len(entries)))
        axis.set_xticklabels([entry[0] for entry in entries], fontsize=8)
        axis.set_title(METHOD_LABELS[method])
        axis.grid(True, axis="y", which="both", alpha=0.3)
    axes[0].set_ylabel("czas rdzenia [ms], skala logarytmiczna")
    figure.suptitle(f"CPU vs GPU: {FUNCTION_LABELS[func]}, N = {LARGEST_N_LABEL}\n"
                    "S = T(CPU 1 wątek, ta sama metoda) / T; GPU float (kreskowany) "
                    "ma niższą precyzję niż pozostałe")
    figure.tight_layout()
    figure.subplots_adjust(top=0.84)
    figure.savefig(os.path.join(PLOTS_DIR, f"gpu_vs_cpu_{func}.png"), dpi=120)
    plt.close(figure)


GPU_PLOTS_README = """
### `gpu_throughput_<funkcja>.png`: przepustowość GPU

- Pytanie: ile próbek na sekundę liczy GPU i jak to zależy od N.
- Oś pozioma: N, skala logarytmiczna. Oś pionowa: próbki/s liczone z czasu kernela, skala logarytmiczna.
- Linie: GPU double (ciągła, kółka) i float (przerywana, kwadraty), kolor oznacza metodę. Szara linia kropkowana: CPU OpenMP przy największym p, dla porównania.
- Jak czytać: przy małym N GPU nie ma dość pracy i przepustowość rośnie z N; płaski przebieg oznacza, że karta jest w pełni wykorzystana.

### `gpu_block_size_<funkcja>.png`: wpływ rozmiaru bloku

- Pytanie: jak liczba wątków w bloku wpływa na czas kernela.
- Oś pozioma: rozmiar bloku (32 do 1024), skala logarytmiczna. Oś pionowa: czas kernela w ms, skala logarytmiczna. Słupki: Q1-Q3.
- Jak czytać: niżej oznacza szybciej. Zbyt małe bloki źle wykorzystują multiprocesory, zbyt duże wydłużają redukcję w bloku.

### `gpu_cost_breakdown_<funkcja>.png`: podział kosztu na GPU

- Pytanie: ile czasu GPU zajmuje generator liczb losowych, a ile funkcja podcałkowa.
- RNG: czas kernela w trybie `--timing rng` (tylko losowanie). f(x): różnica czasu pełnego i RNG. Kopiowanie i scalanie: przeniesienie sum bloków na CPU i estymata.
- Jak czytać: porównanie double i float pokazuje, ile kosztuje arytmetyka 64-bitowa na karcie do gier.

### `gpu_vs_cpu_<funkcja>.png`: CPU vs GPU

- Pytanie: jak najlepsze wersje wypadają względem jednego wątku CPU.
- Słupki: czas rdzenia (skala logarytmiczna) dla CPU 1 wątek, najlepszego OpenMP, najlepszego MPI i GPU w obu precyzjach, przy tym samym N i tej samej metodzie.
- Nad słupkiem: S = T(CPU 1 wątek) / T. Referencją jest zawsze CPU, 1 wątek, ta sama metoda.
- Zakres mierzonych operacji jest ten sam (losowanie, f(x), sumy). GPU float ma niższą precyzję, więc nie jest porównaniem tej samej jakości; porównanie tej samej jakości to GPU double.
- Czas pełny (z uruchomieniem programu i kontekstem CUDA) jest w `cuda_summary.csv` (`median_time_wall_sec`) i dla tak krótkich obliczeń jest wielokrotnie dłuższy niż czas rdzenia.
"""


def write_readme():
    sample_list = ", ".join(format(n, ",").replace(",", " ") for n in SAMPLE_COUNTS)
    thread_list = ", ".join(str(p) for p in THREAD_COUNTS)
    batch_text = format(BATCH_SIZE, ",").replace(",", " ")
    seed_count = len(SEEDS)
    if MPI_ENABLED:
        mpi_list = ", ".join(str(p) for p in MPI_PROCS)
        mpi_data_text = ("Dane MPI: `data/mpi_raw_results.csv` i `data/mpi_summary.csv` "
                         "(kolumna `processes` to liczba procesów MPI).\n")
        mpi_param_text = (f"- Procesy MPI: {mpi_list}. Jeden wątek na proces, uruchomienie "
                          f"`mpirun {' '.join(MPIRUN_FLAGS)} -np p`. Wszystkie procesy działają "
                          "na jednym komputerze, więc jest to MPI lokalne, a nie pomiar "
                          "skalowalności klastra.\n"
                          "- W MPI czas rdzenia to najdłuższe obliczenia lokalne spośród "
                          "procesów, a czas agregacji to `MPI_Reduce` i scalanie. Czas pełny MPI "
                          "zawiera też start `mpirun`.\n")
    else:
        mpi_data_text = ""
        mpi_param_text = ""
    if CUDA_ENABLED:
        cuda_sample_list = ", ".join(format(n, ",").replace(",", " ") for n in CUDA_SAMPLE_COUNTS)
        cuda_block_list = ", ".join(str(block) for block in CUDA_BLOCK_SIZES)
        mpi_data_text += ("Dane GPU: `data/cuda_raw_results.csv`, `data/cuda_summary.csv`, "
                          "`data/cuda_cost_breakdown.csv`.\n")
        mpi_param_text += (f"- GPU (CUDA): precyzje double i float (sumy zawsze w double), "
                           f"N: {cuda_sample_list}, domyślny blok {CUDA_DEFAULT_BLOCK} wątków, "
                           f"rozmiary bloku badane przy N = {CUDA_LARGEST_N_LABEL}: "
                           f"{cuda_block_list}. Liczba bloków dobierana automatycznie (jedna "
                           "pełna fala na karcie).\n"
                           "- Na GPU czas rdzenia to czas kernela (zdarzenia CUDA, po "
                           "synchronizacji), czas agregacji to kopiowanie sum bloków na CPU i "
                           "scalanie, a `time_full_sec` obejmuje też przydział i zwolnienie "
                           "pamięci. Przed pomiarem: utworzenie kontekstu CUDA i jedno "
                           "uruchomienie rozgrzewkowe kernela.\n")
    gpu_plots_text = GPU_PLOTS_README if CUDA_ENABLED else ""
    text = f"""# Wykresy: jak je czytać

Wszystkie wykresy i tabele generuje `scripts/run_experiments.py` z plików w `data/`.
Konfiguracja sprzętu: `data/system_info.txt`.
{mpi_data_text}
## Parametry eksperymentu

- Funkcje: sin(x) na [0, π] (wynik dokładny 2), 3(x-1)²+4 na [0, 2] (wynik dokładny 10).
- Metody: klasyczna (jedna warstwa) i warstwowa (K = {LAYER_COUNT} warstw).
- Liczba próbek N: {sample_list}. Te same N dla obu metod.
- Liczba wątków p: {thread_list}. Wątków logicznych jest {CPU_COUNT}; wartości powyżej są oversubscription i nie są na wykresach przyspieszenia.
- Rozmiar partii: {batch_text} próbek. Partie są rozdzielane między wątki, więc przy N mniejszym niż p × rozmiar partii nie wszystkie wątki mają pracę. Dane dla małych N i dużych p nie pokazują wtedy prawdziwego skalowania; wykresy przyspieszenia używają największego N z siatki (N = {LARGEST_N_LABEL}).
- Ziarna: {seed_count} na konfigurację. Przed każdą konfiguracją jedno uruchomienie rozgrzewkowe, którego wynik nie trafia do danych.
- Czas rdzenia: pętla próbkowania w C (losowanie, f(x), sumy partii). Pula wątków OpenMP jest tworzona przed startem pomiaru (pusta sekcja równoległa), więc czas rdzenia nie zawiera tworzenia wątków. Czas pełny: całe uruchomienie programu mierzone w Pythonie.
{mpi_param_text}- Punkt na wykresie to mediana z {seed_count} ziaren. Słupki błędów to rozstęp międzykwartylowy: od kwartyla 1 (Q1) do kwartyla 3 (Q3).

## Wykresy

### `speedup_<funkcja>.png`: przyspieszenie

- Pytanie: ile razy szybciej działa program przy p wątkach (OpenMP) albo p procesach (MPI) niż przy jednym.
- Oś pozioma: liczba wątków albo procesów p (skala liniowa).
- Oś pionowa: przyspieszenie S(p) = T(1) / T(p), skala liniowa. T to mediana czasu rdzenia dla N = {LARGEST_N_LABEL}.
- Linie: OpenMP (linia ciągła, kółka) i MPI (linia przerywana, kwadraty), osobno dla każdej metody; kolor oznacza metodę. Każda linia liczona względem własnego T(1), czyli czasu tej samej metody i tej samej implementacji przy p = 1.
- Linia kropkowana: wynik idealny S(p) = p.
- Słupki: zakres Q1-Q3 czasu przeliczony na S.
- Jak czytać: im bliżej linii przerywanej, tym lepsze skalowanie. Płaski przebieg oznacza, że kolejne wątki nie dają zysku.

### `efficiency_<funkcja>.png`: efektywność

- Pytanie: jaka część idealnego przyspieszenia jest wykorzystywana.
- Oś pozioma: liczba wątków p. Oś pionowa: efektywność E(p) = S(p) / p, od 0 do 1.
- Linie jak na wykresie przyspieszenia. Linia kropkowana: E(p) = 1, czyli wykorzystanie idealne.
- Uwaga: powyżej liczby rdzeni fizycznych wątki/procesy dzielą rdzenie (SMT), więc spadek E(p) jest tam oczekiwany.
- Jak czytać: spadek krzywej oznacza narzut, np. synchronizację, dzielenie rdzeni fizycznych przez wątki logiczne albo koszt przydziału pracy.

### `time_to_eps_<funkcja>.png`: czas do zadanej dokładności

- Pytanie: ile czasu potrzeba, żeby osiągnąć zadany błąd ε.
- Oś pozioma: docelowy błąd ε, skala logarytmiczna. W prawo rośnie dopuszczalny błąd, w lewo rośnie wymagana dokładność.
- Oś pionowa: czas rdzenia w sekundach, skala logarytmiczna.
- Każdy punkt: najmniejsze N z siatki, dla którego mediana błędu jest nie większa niż ε. Czas to mediana czasu dla tego N.
- Brak punktu oznacza, że na siatce N nie osiągnięto ε.
- Wykres dla p = 1, żeby porównywać metody bez wpływu równoległości.
- Jak czytać: niżej oznacza szybciej przy tej samej dokładności.

### `error_vs_n_<funkcja>.png`: błąd vs liczba próbek

- Pytanie: jak błąd maleje wraz z liczbą próbek.
- Oś pozioma: N, skala logarytmiczna. Oś pionowa: mediana błędu bezwzględnego |estymata - dokładna|, skala logarytmiczna.
- Słupki: Q1-Q3 błędu z ziaren.
- Jak czytać: dla metody klasycznej błąd maleje około √10 ≈ 3,2 razy na każdą dekadę N. Niższa linia oznacza dokładniejszą metodę przy tym samym N.

### `ci_coverage_<funkcja>.png`: pokrycie przedziałów ufności

- Pytanie: czy przedziały ufności 95% rzeczywiście zawierają wynik dokładny.
- Oś pozioma: N, skala logarytmiczna. Oś pionowa: udział przedziałów zawierających wynik dokładny, od 0 do 1.
- Linia przerywana: oczekiwane pokrycie 0,95.
- Przy {len(SEEDS)} ziarnach udział zmienia się skokowo co 1/{len(SEEDS)} ≈ 0,05.
- Jak czytać: wartości blisko 0,95 oznaczają, że przedziały zachowują się zgodnie z teorią.

### `cost_breakdown_<funkcja>.png`: podział kosztu

- Pytanie: z czego składa się czas działania.
- Słupki: cztery konfiguracje (metoda i p) dla N = {LARGEST_N_LABEL}. Pod etykietą podano całkowity czas T.
- Części słupka:
  - RNG: czas samego losowania (tryb `--timing rng`).
  - f(x): różnica czasu pełnego i czasu RNG.
  - agregacja: czas scalania partii, estymaty i wariancji.
- Jak czytać: duży udział RNG oznacza, że generator jest wąskim gardłem. Duży udział f(x) oznacza, że koszt leży w funkcji podcałkowej.
- Uwaga: część „RNG” zawiera też narzut pętli i partii, bo tryb RNG przechodzi tę samą strukturę.
- Agregacja trwa rzędu mikrosekund, czyli poniżej 0,01 % całego czasu. Na wykresie jest więc niewidoczna; jest w legendzie dla kompletności.
{gpu_plots_text}"""
    with open(os.path.join(PLOTS_DIR, "README.md"), "w", encoding="utf-8") as readme:
        readme.write(text)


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

    mpi_rows, mpi_index = [], None
    if MPI_ENABLED:
        mpi_rows = collect_mpi_runs()
        write_csv(MPI_RAW_CSV, MPI_RAW_FIELDS, mpi_rows)
        mpi_summary = summarize(mpi_rows, worker_field="processes")
        write_csv(MPI_SUMMARY_CSV, MPI_SUMMARY_FIELDS, mpi_summary)
        mpi_index = {(row["func"], row["method"], row["samples"], row["processes"]): row
                     for row in mpi_summary}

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

    remove_old_plots()
    for func in FUNCTION_NAMES:
        plot_scaling(index, mpi_index, func, efficiency=False)
        plot_scaling(index, mpi_index, func, efficiency=True)
        plot_time_to_eps(eps_rows, func)
        plot_error_vs_n(index, func)
        plot_ci_coverage(index, func)
        plot_cost_breakdown(cost_rows, func)
        if cuda_index is not None:
            plot_cuda_throughput(cuda_index, index, func)
            plot_cuda_block_size(cuda_index, func)
            plot_cuda_cost(cuda_cost_rows, func)
            plot_gpu_vs_cpu(index, mpi_index, cuda_index, func)
    write_readme()

    print(f"Zapisano {len(main_rows)} przebiegów głównych i {len(rng_rows)} przebiegów RNG "
          f"do {RAW_RESULTS_CSV}, statystyki do {SUMMARY_CSV}, wykresy do {PLOTS_DIR}/.")
    if MPI_ENABLED:
        print(f"MPI: {len(mpi_rows)} przebiegów do {MPI_RAW_CSV}, statystyki do {MPI_SUMMARY_CSV}.")
    if CUDA_ENABLED:
        print(f"CUDA: {len(cuda_rows)} przebiegów do {CUDA_RAW_CSV}, statystyki do "
              f"{CUDA_SUMMARY_CSV}, podział kosztu do {CUDA_COST_CSV}.")


if __name__ == "__main__":
    main()
