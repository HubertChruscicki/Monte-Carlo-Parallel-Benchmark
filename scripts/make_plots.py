"""Rysuje wykresy oraz ich opis (plots/README.md i jeden plik plots/wykresy.html) z CSV w data/.

Wywoływany na końcu run_experiments.py. Można go też uruchomić osobno, także w Windows,
żeby przerysować wykresy bez ponownych pomiarów:
    python scripts/make_plots.py [--data-dir data] [--plots-dir plots]

Wykresy są pomyślane dla osoby, która zna tylko ideę Monte Carlo: tytuł to pytanie,
podtytuł mówi, jak czytać, a liczby we wnioskach są liczone z danych.
"""
import argparse
import base64
import csv
import html
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator


FUNCTIONS = {
    "sin": {"label": "sin(x) na przedziale [0, π]", "exact": 2.0},
    "poly": {"label": "3(x−1)² + 4 na przedziale [0, 2]", "exact": 10.0},
}
METHODS = ["classic", "stratified"]
METHOD_LABELS = {"classic": "klasyczne", "stratified": "warstwowe"}
METHOD_NOUNS = {"classic": "metoda klasyczna", "stratified": "metoda warstwowa"}
METHOD_COLORS = {"classic": "#1f77b4", "stratified": "#ff7f0e"}
COLORS = {"cpu1": "#7f7f7f", "omp": "#2ca02c", "mpi": "#d62728", "gpu": "#9467bd"}
MISS_COLOR = "#d62728"
RNG_COLOR = "#2a9d8f"
FUNC_COLOR = "#e9c46a"
DPI = 130


# ---------------------------------------------------------------- dane

def to_number(text):
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def read_rows(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="", encoding="utf-8") as csv_file:
        return [{key: to_number(value) for key, value in row.items()}
                for row in csv.DictReader(csv_file)]


def read_system_info(path):
    info = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as info_file:
            for line in info_file:
                if ":" in line:
                    key, value = line.split(":", 1)
                    info[key.strip()] = value.strip()
    return info


class Data:
    """Wszystkie wyniki z data/ w postaci słowników indeksowanych konfiguracją."""

    def __init__(self, data_dir):
        def path(name):
            return os.path.join(data_dir, name)

        raw = read_rows(path("raw_results.csv"))
        summary = read_rows(path("summary.csv"))
        if not raw or not summary:
            raise SystemExit(f"Brak {path('raw_results.csv')} lub {path('summary.csv')}. "
                             "Najpierw uruchom scripts/run_experiments.py.")
        # Przebiegi pełne na 1 wątku: wynik nie zależy od liczby wątków, więc to komplet estymat
        self.runs = [row for row in raw if row["timing"] == "full" and row["threads"] == 1]
        self.omp = {(r["func"], r["method"], r["samples"], r["threads"]): r for r in summary}
        self.samples = sorted({r["samples"] for r in summary})
        self.largest_n = max(self.samples)
        self.threads = sorted({r["threads"] for r in summary if not r["oversubscribed"]})
        self.seed_count = summary[0]["runs"]
        self.cost = read_rows(path("cost_breakdown.csv")) or []

        mpi = read_rows(path("mpi_summary.csv"))
        self.mpi = {(r["func"], r["method"], r["samples"], r["processes"]): r
                    for r in mpi} if mpi else None
        self.procs = sorted({r["processes"] for r in mpi}) if mpi else []

        cuda = read_rows(path("cuda_summary.csv"))
        self.cuda = None
        if cuda:
            self.cuda = {(r["func"], r["method"], r["precision"], r["samples"], r["block"]): r
                         for r in cuda}
            # Domyślny blok to ten, dla którego zmierzono całą siatkę N
            blocks = {r["block"] for r in cuda}
            self.gpu_block = max(blocks, key=lambda b: len({r["samples"] for r in cuda
                                                            if r["block"] == b}))
            self.cuda_samples = sorted({r["samples"] for r in cuda
                                        if r["block"] == self.gpu_block})
            self.cuda_largest = max(self.cuda_samples)
            self.cuda_blocks = sorted({r["block"] for r in cuda
                                       if r["samples"] == self.cuda_largest})
        self.cuda_cost = read_rows(path("cuda_cost_breakdown.csv")) or []

        self.info = read_system_info(path("system_info.txt"))
        try:
            self.physical_cores = int(self.info.get("Rdzenie fizyczne", ""))
        except ValueError:
            self.physical_cores = None

    def cpu_name(self):
        return self.info.get("Procesor", "nieznany procesor")

    def gpu_name(self):
        return self.info.get("GPU", "nieznana karta").split(",")[0]

    def omp_time(self, func, method, samples, threads):
        return self.omp[(func, method, samples, threads)]["median_time_core_sec"]

    def best_omp_threads(self, func, method, samples):
        return min(self.threads, key=lambda p: self.omp_time(func, method, samples, p))

    def best_mpi_procs(self, func, method, samples):
        return min(self.procs, key=lambda p: self.mpi[(func, method, samples, p)]
                   ["median_time_core_sec"])


# ---------------------------------------------------------------- formatowanie

def num(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


def times_label(value):
    # 6.62 -> "6,6×", 147.9 -> "148×"
    return f"{num(value, 1) if value < 10 else num(value, 0)}×"


def count_label(n):
    for size, unit in ((1e9, "mld"), (1e6, "mln"), (1e3, "tys.")):
        if n >= size:
            return f"{n / size:.3g}".replace(".", ",") + f" {unit}"
    return f"{n:g}"


def time_label(seconds):
    if seconds >= 1:
        text = f"{seconds:.3g} s"
    elif seconds >= 1e-3:
        text = f"{seconds * 1e3:.3g} ms"
    else:
        text = f"{seconds * 1e6:.3g} µs"
    return text.replace(".", ",")


def plain_label(value):
    # potęgi dziesięciu bez notacji wykładniczej: 0.001 -> "0,001"
    if value >= 1:
        return f"{value:g}"
    decimals = max(0, -math.floor(math.log10(value) + 1e-9))
    return f"{value:.{decimals}f}".replace(".", ",")


def log_axis(axis, which, formatter):
    scale = axis.set_xscale if which == "x" else axis.set_yscale
    scale("log")
    target = axis.xaxis if which == "x" else axis.yaxis
    target.set_major_locator(LogLocator(base=10))
    target.set_major_formatter(FuncFormatter(lambda value, _: formatter(value)))
    target.set_minor_formatter(NullFormatter())


def count_ticks(axis, values):
    axis.set_xscale("log")
    axis.set_xticks(values, labels=[count_label(v) for v in values])
    axis.xaxis.set_minor_locator(NullLocator())


def log_slope(xs, ys):
    lx = [math.log10(x) for x in xs]
    ly = [math.log10(y) for y in ys]
    mean_x, mean_y = statistics.mean(lx), statistics.mean(ly)
    return (sum((a - mean_x) * (b - mean_y) for a, b in zip(lx, ly))
            / sum((a - mean_x) ** 2 for a in lx))


# ---------------------------------------------------------------- rama wykresu

def figure_with_header(title, subtitle, footer, size=(10, 6), ncols=1, left=0.95,
                       panel_titles=False, **kwargs):
    # Tytuł (pytanie), podtytuł (jak czytać) i stopka (ustawienia) w calach od krawędzi,
    # żeby układ nie zależał od rozmiaru rysunku.
    width, height = size
    figure, axes = plt.subplots(1, ncols, figsize=size, **kwargs)
    figure.text(0.012, 1 - 0.14 / height, title, fontsize=14.5, fontweight="bold", va="top")
    figure.text(0.012, 1 - 0.52 / height, subtitle, fontsize=10, color="#444444", va="top",
                linespacing=1.45)
    figure.text(0.012, 0.1 / height, footer, fontsize=8.5, color="#777777", va="bottom",
                linespacing=1.4)
    header = 0.62 + 0.21 * (subtitle.count("\n") + 1) + (0.32 if panel_titles else 0.1)
    bottom = 0.72 + 0.17 * (footer.count("\n") + 1)
    figure.subplots_adjust(top=1 - header / height, bottom=bottom / height,
                           left=left / width, right=1 - 0.25 / width, wspace=0.12)
    return figure, axes


def footer_text(data, func, extra="", unit="punkt"):
    spec = FUNCTIONS[func]
    text = f"Funkcja: {spec['label']}, dokładna wartość całki = {spec['exact']:g}."
    if unit:
        text += (f"  Każdy {unit}: mediana z {data.seed_count} przebiegów z różnymi ziarnami "
                 "losowania.")
    if extra:
        text += "\n" + extra
    return text


def save(figure, plots_dir, name):
    figure.savefig(os.path.join(plots_dir, name), dpi=DPI)
    plt.close(figure)
    return name


def style_axis(axis):
    axis.grid(True, which="major", alpha=0.3)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


# ---------------------------------------------------------------- 1. błąd a N

def plot_error_vs_n(data, func, plots_dir):
    figure, axis = figure_with_header(
        "Im więcej losowych punktów, tym dokładniejszy wynik",
        "Kropka = jeden przebieg programu (inne ziarno losowania). Linia = typowy (medianowy) błąd.\n"
        "Szara przerywana: jak błąd powinien maleć według teorii (10× więcej punktów → ok. 3,2× "
        "mniejszy błąd).",
        footer_text(data, func, "Obliczenia na 1 rdzeniu CPU (liczba wątków nie zmienia wyniku, "
                                "tylko czas)."))
    offsets = {"classic": 0.94, "stratified": 1.06}
    medians = {}
    for method in METHODS:
        runs = [r for r in data.runs if r["func"] == func and r["method"] == method
                and r["error"] > 0]
        axis.scatter([r["samples"] * offsets[method] for r in runs], [r["error"] for r in runs],
                     s=16, alpha=0.3, color=METHOD_COLORS[method], edgecolors="none")
        medians[method] = [data.omp[(func, method, n, 1)]["median_error"] for n in data.samples]
        axis.plot([n * offsets[method] for n in data.samples], medians[method], "o-", lw=2.4,
                  ms=7, color=METHOD_COLORS[method], label=METHOD_NOUNS[method])
    first_n = data.samples[0]
    scale = medians["classic"][0] * math.sqrt(first_n)
    axis.plot(data.samples, [scale / math.sqrt(n) for n in data.samples], "--", color="#999999",
              lw=1.5, label="teoria: błąd maleje jak 1/√N")
    count_ticks(axis, data.samples)
    log_axis(axis, "y", plain_label)
    axis.set_xlabel("liczba losowych punktów N")
    axis.set_ylabel("błąd = |wynik − dokładna wartość|")
    style_axis(axis)
    axis.legend(loc="upper right", fontsize=10)
    name = save(figure, plots_dir, f"01_blad_a_liczba_punktow_{func}.png")

    findings = []
    for method in METHODS:
        slope = log_slope(data.samples, medians[method])
        findings.append(f"{METHOD_NOUNS[method].capitalize()}: błąd maleje mniej więcej jak N^{num(slope, 2).replace('-', '−')} "
                        f"(teoria: N^−0,5); od {plain_label_value(medians[method][0])} przy "
                        f"{count_label(first_n)} do {plain_label_value(medians[method][-1])} przy "
                        f"{count_label(data.largest_n)} punktów.")
    se_ratio = statistics.median(
        data.omp[(func, "classic", n, 1)]["median_std_error"]
        / data.omp[(func, "stratified", n, 1)]["median_std_error"] for n in data.samples)
    findings.append(f"Metoda warstwowa ma ok. {num(se_ratio, 1)}× mniejszy błąd standardowy przy tym "
                    f"samym N, czyli tę samą dokładność osiąga przy ok. {num(se_ratio ** 2, 0)}× mniejszej "
                    f"liczbie punktów (błąd ~ 1/√N).")
    return name, findings


def plain_label_value(value):
    # błąd w zwykłym zapisie dziesiętnym z 2 cyframi znaczącymi: 0.000201 -> "0,0002"
    decimals = max(0, -math.floor(math.log10(value)) + 1)
    return f"{value:.{decimals}f}".replace(".", ",")


# ---------------------------------------------------------------- 2. przedział ufności

def plot_confidence(data, func, plots_dir):
    exact = FUNCTIONS[func]["exact"]
    n_show = 1_000_000 if 1_000_000 in data.samples else data.samples[len(data.samples) // 2]
    figure, axes = figure_with_header(
        "Czy program sam wie, jak bardzo może się mylić?",
        "Program zwraca wynik i przedział 95% (wynik ± 1,96 × błąd standardowy), liczony tylko z "
        "wylosowanych punktów.\n"
        f"Dobry przedział obejmuje dokładną wartość (czarna przerywana) w ok. 19 na 20 przebiegów. "
        f"Czerwone = chybienie. N = {count_label(n_show)}.",
        footer_text(data, func, coverage_text(data, func), unit=None),
        size=(10, 6.2), ncols=2, sharex=True, sharey=True, panel_titles=True, left=0.45)
    for axis, method in zip(axes, METHODS):
        runs = sorted((r for r in data.runs if r["func"] == func and r["method"] == method
                       and r["samples"] == n_show), key=lambda r: r["seed"])
        hits = 0
        for position, run in enumerate(runs):
            hit = run["ci_low"] <= exact <= run["ci_high"]
            hits += hit
            color = METHOD_COLORS[method] if hit else MISS_COLOR
            axis.plot([run["ci_low"], run["ci_high"]], [position, position], color=color, lw=2.6,
                      solid_capstyle="butt")
            axis.plot(run["estimate"], position, "o", color="white", mec=color, ms=5, mew=1.5)
        axis.axvline(exact, color="black", lw=1.2, ls="--")
        axis.set_title(f"{METHOD_NOUNS[method]}: {hits} z {len(runs)} przedziałów "
                       f"obejmuje wynik", fontsize=11)
        axis.set_yticks([])
        axis.set_ylim(-1, len(runs))
        axis.set_xlabel("wynik programu i jego przedział 95%")
        axis.grid(True, axis="x", alpha=0.3)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
    axes[0].set_ylabel("kolejne przebiegi (ziarna)")
    low, high = axes[0].get_xlim()
    decimals = max(0, -math.floor(math.log10((high - low) / 4)))
    axes[0].xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value:.{decimals}f}".replace(".", ",")))
    axes[0].xaxis.set_major_locator(plt.MaxNLocator(5))
    name = save(figure, plots_dir, f"02_przedzial_ufnosci_{func}.png")
    findings = [coverage_text(data, func) + " Oczekiwane: ok. 95%. Przy 20 przebiegach na N "
                "pojedyncza wartość skacze co 5 punktów procentowych, dlatego liczymy łącznie."]
    widths = {m: statistics.median(r["ci_high"] - r["ci_low"] for r in data.runs
                                   if r["func"] == func and r["method"] == m
                                   and r["samples"] == n_show) for m in METHODS}
    findings.append(f"Przy N = {count_label(n_show)} przedział warstwowy jest ok. "
                    f"{num(widths['classic'] / widths['stratified'], 1)}× węższy niż klasyczny: "
                    "program słusznie „wie”, że jest dokładniejszy.")
    return name, findings


def coverage_text(data, func):
    exact = FUNCTIONS[func]["exact"]
    parts = []
    for method in METHODS:
        runs = [r for r in data.runs if r["func"] == func and r["method"] == method]
        hits = sum(r["ci_low"] <= exact <= r["ci_high"] for r in runs)
        parts.append(f"{METHOD_LABELS[method]} {hits}/{len(runs)} ({num(100 * hits / len(runs), 0)}%)")
    return (f"Łącznie dla wszystkich N ({count_label(data.samples[0])}–{count_label(data.largest_n)}) "
            f"przedział obejmuje dokładną wartość: " + ", ".join(parts) + ".")


# ---------------------------------------------------------------- 3. przyspieszenie

def speedup_series(data, func, method):
    n = data.largest_n
    series = [("OpenMP (wątki, wspólna pamięć)", "OpenMP", data.omp, data.threads,
               COLORS["omp"], "o")]
    if data.mpi is not None:
        series.append(("MPI (osobne procesy)", "MPI", data.mpi, data.procs, COLORS["mpi"], "s"))
    result = []
    for label, short, index, workers, color, marker in series:
        base = index[(func, method, n, 1)]["median_time_core_sec"]
        speed = [base / index[(func, method, n, p)]["median_time_core_sec"] for p in workers]
        result.append((label, short, workers, speed, color, marker))
    return result


def plot_speedup(data, func, plots_dir):
    smt_line = ""
    if data.physical_cores:
        smt_line = (f"\nSzare tło: więcej wątków niż rdzeni fizycznych ({data.physical_cores}): "
                    "dwa wątki dzielą jeden rdzeń, więc zysk jest mały.")
    figure, axes = figure_with_header(
        "Ile razy szybciej, gdy liczy więcej rdzeni?",
        f"Przyspieszenie = czas na 1 rdzeniu / czas na p rdzeniach, przy N = "
        f"{count_label(data.largest_n)} punktów. W nawiasie: jaki to procent ideału." + smt_line,
        footer_text(data, func, f"Procesor: {data.cpu_name()}. MPI działa na tym samym "
                                "komputerze (nie na klastrze)."),
        size=(11, 6.2), ncols=2, sharey=True, panel_titles=True, left=0.75)
    findings = []
    for axis, method in zip(axes, METHODS):
        series = speedup_series(data, func, method)
        p_max = max(max(s[2]) for s in series)
        if data.physical_cores and data.physical_cores < p_max:
            axis.axvspan(data.physical_cores, p_max * 1.2, color="#f0f0f0", zorder=0)
        axis.plot([1, p_max], [1, p_max], ":", color="#999999", lw=1.5,
                  label="ideał: p rdzeni = p razy szybciej")
        # Podpis końcowy: wyższa linia nad punktem, niższa pod, żeby się nie nakładały
        ranking = sorted(range(len(series)), key=lambda i: series[i][3][-1], reverse=True)
        offsets = {index: 10 - 22 * rank for rank, index in enumerate(ranking)}
        for index, (label, short, workers, speed, color, marker) in enumerate(series):
            axis.plot(workers, speed, f"{marker}-", color=color, lw=2.2, ms=6, label=label)
            efficiency = speed[-1] / workers[-1]
            axis.annotate(f"{times_label(speed[-1])} ({num(100 * efficiency, 0)}%)",
                          xy=(workers[-1], speed[-1]), xytext=(6, offsets[index]),
                          textcoords="offset points", color=color, fontsize=9.5,
                          fontweight="bold", va="center")
            text = (f"{short}, {METHOD_NOUNS[method]}: {times_label(speed[-1])} szybciej "
                    f"przy p = {workers[-1]} (efektywność {num(100 * efficiency, 0)}%)")
            if data.physical_cores in workers:
                k = workers.index(data.physical_cores)
                text += (f"; przy p = {data.physical_cores} (rdzenie fizyczne) "
                         f"{times_label(speed[k])} ({num(100 * speed[k] / workers[k], 0)}%)")
            findings.append(text + ".")
        ticks = sorted({p for s in series for p in s[2]})
        axis.set_xticks(ticks)
        axis.set_xlim(0.5, p_max * 1.2)
        axis.set_ylim(0, p_max * 1.05)
        axis.set_title(METHOD_NOUNS[method], fontsize=11)
        axis.set_xlabel("liczba wątków OpenMP / procesów MPI (p)")
        style_axis(axis)
    axes[0].set_ylabel("przyspieszenie (ile razy szybciej niż 1 rdzeń)")
    axes[0].legend(loc="upper left", fontsize=9.5)
    return save(figure, plots_dir, f"03_przyspieszenie_{func}.png"), findings


# ---------------------------------------------------------------- 4. dokładność a czas

def accuracy_lines(data, func):
    best = max(data.threads)
    lines = []
    for method, style in (("classic", "--"), ("stratified", "-")):
        points = [(n, data.omp_time(func, method, n, 1), data.omp[(func, method, n, 1)]
                   ["median_error"]) for n in data.samples]
        lines.append((f"{METHOD_LABELS[method]}, 1 rdzeń CPU", points, COLORS["cpu1"], style, "o"))
    points = [(n, data.omp_time(func, "stratified", n, best),
               data.omp[(func, "stratified", n, best)]["median_error"]) for n in data.samples]
    lines.append((f"warstwowe, OpenMP {best} wątków", points, COLORS["omp"], "-", "s"))
    if data.mpi is not None:
        procs = max(data.procs)
        points = [(n, data.mpi[(func, "stratified", n, procs)]["median_time_core_sec"],
                   data.mpi[(func, "stratified", n, procs)]["median_error"]) for n in data.samples]
        lines.append((f"warstwowe, MPI {procs} procesów", points, COLORS["mpi"], "-", "^"))
    if data.cuda is not None:
        points = [(n, data.cuda[(func, "stratified", "double", n, data.gpu_block)]
                   ["median_time_core_sec"],
                   data.cuda[(func, "stratified", "double", n, data.gpu_block)]["median_error"])
                  for n in data.cuda_samples]
        lines.append(("warstwowe, GPU (double)", points, COLORS["gpu"], "-", "D"))
    return lines


def plot_accuracy_vs_time(data, func, plots_dir):
    figure, axis = figure_with_header(
        "Która wersja najszybciej daje dokładny wynik?",
        "Każdy punkt na linii to inna liczba losowych punktów N (podpisana przy linii warstwowej, "
        "1 rdzeń).\nIm niżej i bardziej w lewo, tym lepiej: mały błąd w krótkim czasie.",
        footer_text(data, func, "Czas = czas samych obliczeń (bez uruchamiania programu; start "
                                "procesów MPI trwa dodatkowo ok. 0,2–0,4 s). "
                                "Na GPU zmierzono też większe N."),
        size=(10, 6.4))
    lines = accuracy_lines(data, func)
    for label, points, color, style, marker in lines:
        axis.plot([p[1] for p in points], [p[2] for p in points], style, marker=marker,
                  color=color, lw=2.2, ms=6, label=label)
    labelled = lines[1]
    for n, seconds, error in labelled[1]:
        axis.annotate(count_label(n), xy=(seconds, error), xytext=(7, 4),
                      textcoords="offset points", fontsize=8.5, color="#555555")
    if data.cuda is not None:
        extra = [p for p in lines[-1][1] if p[0] > data.largest_n]
        for n, seconds, error in extra:
            axis.annotate(count_label(n), xy=(seconds, error), xytext=(7, 4),
                          textcoords="offset points", fontsize=8.5, color=COLORS["gpu"])
    axis.text(0.98, 0.97, "↙ lepiej: szybciej i dokładniej", transform=axis.transAxes,
              ha="right", va="top", fontsize=10, color="#555555")
    log_axis(axis, "x", time_label)
    log_axis(axis, "y", plain_label)
    axis.set_xlabel("czas obliczeń")
    axis.set_ylabel("błąd = |wynik − dokładna wartość|")
    style_axis(axis)
    axis.legend(loc="lower left", fontsize=9.5)
    name = save(figure, plots_dir, f"04_dokladnosc_a_czas_{func}.png")

    target = data.omp[(func, "classic", data.largest_n, 1)]["median_error"]
    parts = []
    for label, points, *_ in lines:
        reached = next((p for p in points if p[2] <= target), None)
        if reached:
            parts.append(f"{label}: {time_label(reached[1])} (N = {count_label(reached[0])})")
    findings = [f"Błąd ≤ {plain_label_value(target)} (tyle osiąga metoda klasyczna na 1 rdzeniu "
                f"przy {count_label(data.largest_n)} punktów) – najkrótszy czas na siatce N: "
                + "; ".join(parts) + ".",
                "Lepsza metoda (warstwowa) i równoległość sumują się: pierwsza zmniejsza potrzebne N, "
                "druga skraca czas dla danego N."]
    omp_line = next((l for l in lines if "OpenMP" in l[0]), None)
    mpi_line = next((l for l in lines if "MPI" in l[0]), None)
    if omp_line and mpi_line:
        n0 = omp_line[1][0]
        findings.append(
            f"Przy małym N MPI jest dużo szybsze od OpenMP (N = {count_label(n0[0])}: "
            f"{time_label(mpi_line[1][0][1])} wobec {time_label(n0[1])}), bo nie ma stałego "
            "narzutu budzenia wątków. Czas MPI nie obejmuje jednak startu procesów (mpirun), "
            "który trwa ok. 0,2–0,4 s, więc przy jednorazowym małym zadaniu MPI i tak byłoby wolniejsze.")
    return name, findings


# ---------------------------------------------------------------- 5. porównanie wersji

def plot_all_versions(data, func, plots_dir):
    n = data.largest_n
    if data.cuda is None or n not in data.cuda_samples:
        return None, []
    figure, axes = figure_with_header(
        f"Porównanie wszystkich wersji (N = {count_label(n)} punktów)",
        "Długość paska = czas samych obliczeń (skala logarytmiczna). Z prawej: ile razy szybciej "
        "niż 1 rdzeń CPU.\nGPU float liczy na liczbach o mniejszej precyzji (ok. 7 cyfr), więc "
        "nie jest to w pełni uczciwe porównanie.",
        footer_text(data, func, f"CPU: {data.cpu_name()}; GPU: {data.gpu_name()}. Dla OpenMP i MPI "
                                "pokazano najszybszą liczbę wątków/procesów.", unit="pasek"),
        size=(11.5, 5.6), ncols=2, sharey=True, panel_titles=True, left=1.9)
    findings = []
    for axis, method in zip(axes, METHODS):
        reference = data.omp_time(func, method, n, 1)
        best_p = data.best_omp_threads(func, method, n)
        entries = [("1 rdzeń CPU", reference, COLORS["cpu1"]),
                   (f"OpenMP, {best_p} wątków", data.omp_time(func, method, n, best_p),
                    COLORS["omp"])]
        if data.mpi is not None:
            best_np = data.best_mpi_procs(func, method, n)
            entries.append((f"MPI, {best_np} procesów",
                            data.mpi[(func, method, n, best_np)]["median_time_core_sec"],
                            COLORS["mpi"]))
        for precision, label in (("double", "GPU (double)"), ("float", "GPU (float, mniej cyfr)")):
            entries.append((label, data.cuda[(func, method, precision, n, data.gpu_block)]
                            ["median_time_core_sec"], COLORS["gpu"]))
        positions = list(range(len(entries)))[::-1]
        for position, (label, seconds, color) in zip(positions, entries):
            hatch = "//" if "float" in label else ""
            axis.barh(position, seconds, color=color, hatch=hatch, edgecolor="white", height=0.65)
            speed = reference / seconds
            note = "odniesienie" if seconds == reference else f"{times_label(speed)} szybciej"
            axis.text(seconds * 1.15, position, f"{time_label(seconds)}  ·  {note}",
                      va="center", fontsize=9.5)
        axis.set_yticks(positions, labels=[e[0] for e in entries])
        log_axis(axis, "x", time_label)
        axis.set_xlim(min(e[1] for e in entries) * 0.5, reference * 60)
        axis.set_title(METHOD_NOUNS[method], fontsize=11)
        axis.set_xlabel("czas obliczeń (krócej = lepiej)")
        axis.grid(True, axis="x", alpha=0.3)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        findings.append(f"{METHOD_NOUNS[method].capitalize()} – " + "; ".join(
            f"{label}: {time_label(seconds)}" + ("" if seconds == reference
                                                 else f" ({times_label(reference / seconds)})")
            for label, seconds, _ in entries) + ".")
    return save(figure, plots_dir, f"05_porownanie_wersji_{func}.png"), findings


# ---------------------------------------------------------------- 6. na co idzie czas

def cost_entries(data, func):
    entries = []
    for row in data.cost:
        if row["func"] == func and row["threads"] == 1 and row["samples"] == data.largest_n:
            entries.append((f"CPU 1 rdzeń, {METHOD_LABELS[row['method']]}\n"
                            f"(N = {count_label(row['samples'])})", row))
    for row in data.cuda_cost:
        if row["func"] == func and row["method"] == "classic":
            entries.append((f"GPU {row['precision']}, klasyczne\n"
                            f"(N = {count_label(row['samples'])})", row))
    return entries


def plot_cost(data, func, plots_dir):
    entries = cost_entries(data, func)
    if not entries:
        return None, []
    agg_max = max(row["share_agg"] for _, row in entries)
    figure, axis = figure_with_header(
        "Na co idzie czas obliczeń?",
        "Każdy pasek to 100% czasu obliczeń jednej wersji: losowanie punktów albo liczenie "
        "wartości f(x).\nCzas f(x) = czas pełny − czas przebiegu, który tylko losuje "
        "(to przybliżenie, może wyjść bliskie zera).",
        footer_text(data, func, f"Sumowanie i scalanie wyników zajmuje najwyżej "
                                f"{num(100 * agg_max, 2)}% czasu, więc go nie pokazano.",
                                unit="pasek"),
        size=(10, 5.6), left=2.0, panel_titles=True)
    positions = list(range(len(entries)))[::-1]
    findings = []
    for position, (label, row) in zip(positions, entries):
        work = row["median_rng_sec"] + row["median_func_sec"]
        rng_part = 100 * row["median_rng_sec"] / work
        func_part = max(0.0, 100 - rng_part)
        axis.barh(position, rng_part, color=RNG_COLOR, height=0.6,
                  label="losowanie punktu (generator liczb losowych)" if position == positions[0]
                  else None)
        axis.barh(position, func_part, left=rng_part, color=FUNC_COLOR, height=0.6,
                  label="liczenie wartości f(x)" if position == positions[0] else None)
        for start, share in ((0, rng_part), (rng_part, func_part)):
            if share >= 7:
                axis.text(start + share / 2, position, f"{num(share, 0)}%", ha="center",
                          va="center", fontsize=10, fontweight="bold")
        total = row["median_full_core_sec"] + row["median_agg_sec"]
        axis.text(101.5, position, time_label(total), va="center", fontsize=9.5, color="#555555")
        note = " – czas f(x) mieści się w niedokładności pomiaru" if func_part < 2 else ""
        findings.append(f"{label.replace(chr(10), ' ')}: losowanie {num(rng_part, 0)}%, f(x) "
                        f"{num(func_part, 0)}% (łącznie {time_label(total)}){note}.")
    axis.set_yticks(positions, labels=[e[0] for e in entries])
    axis.set_xlim(0, 112)
    axis.set_xticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
    axis.set_xlabel("udział w czasie obliczeń (z prawej: czas łączny)")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=9.5,
                frameon=False)
    return save(figure, plots_dir, f"06_na_co_idzie_czas_{func}.png"), findings


# ---------------------------------------------------------------- 7. GPU a wielkość zadania

def plot_gpu_throughput(data, func, plots_dir):
    if data.cuda is None:
        return None, []
    best = max(data.threads)
    figure, axis = figure_with_header(
        "GPU potrzebuje dużo pracy, żeby się rozpędzić",
        "Przepustowość = ile losowych punktów na sekundę (wyżej = lepiej), metoda klasyczna.\n"
        "Przy małym N karta ma za mało pracy, żeby zająć wszystkie swoje rdzenie.",
        footer_text(data, func, f"GPU: {data.gpu_name()}, blok {data.gpu_block} wątków. "
                                "CPU zmierzono do mniejszego N niż GPU. Czas MPI bez startu procesów."),
        size=(10, 6))
    series = [
        ("GPU (float)", [(n, data.cuda[(func, "classic", "float", n, data.gpu_block)]
                          ["median_samples_per_sec"]) for n in data.cuda_samples],
         COLORS["gpu"], "--", "D"),
        ("GPU (double)", [(n, data.cuda[(func, "classic", "double", n, data.gpu_block)]
                           ["median_samples_per_sec"]) for n in data.cuda_samples],
         COLORS["gpu"], "-", "D"),
        (f"CPU, OpenMP {best} wątków", [(n, data.omp[(func, "classic", n, best)]
                                         ["median_samples_per_sec"]) for n in data.samples],
         COLORS["omp"], "-", "s"),
        ("CPU, 1 rdzeń", [(n, data.omp[(func, "classic", n, 1)]["median_samples_per_sec"])
                          for n in data.samples], COLORS["cpu1"], "-", "o"),
    ]
    if data.mpi is not None:
        procs = max(data.procs)
        series.insert(3, (f"CPU, MPI {procs} procesów",
                          [(n, data.mpi[(func, "classic", n, procs)]["median_samples_per_sec"])
                           for n in data.samples], COLORS["mpi"], "-", "^"))
    findings = []
    for label, points, color, style, marker in series:
        axis.plot([p[0] for p in points], [p[1] for p in points], style, marker=marker,
                  color=color, lw=2.2, ms=6, label=label)
        top = max(p[1] for p in points)
        reach = next(p[0] for p in points if p[1] >= 0.8 * top)
        findings.append(f"{label}: 80% swojego maksimum osiąga przy N = {count_label(reach)}, "
                        f"maksimum to ok. {count_label(top)} punktów/s.")
    count_ticks(axis, data.cuda_samples)
    log_axis(axis, "y", lambda value: count_label(value) + "/s")
    axis.set_xlabel("liczba losowych punktów N (wielkość zadania)")
    axis.set_ylabel("punktów na sekundę")
    style_axis(axis)
    axis.legend(loc="lower right", fontsize=9.5)
    return save(figure, plots_dir, f"07_gpu_a_wielkosc_zadania_{func}.png"), findings


# ---------------------------------------------------------------- 8. rozmiar bloku GPU

def plot_gpu_block(data, func, plots_dir):
    if data.cuda is None or len(data.cuda_blocks) < 2:
        return None, []
    n = data.cuda_largest
    figure, axis = figure_with_header(
        "Czy ustawienie GPU (rozmiar bloku) ma znaczenie?",
        "Blok = grupa wątków GPU, które liczą razem i na końcu sumują swoje wyniki. "
        f"N = {count_label(n)} punktów.\n"
        "Oś pionowa: ile razy wolniej niż najlepszy rozmiar bloku dla tej samej wersji "
        "(1,0 = najlepszy).",
        footer_text(data, func, f"GPU: {data.gpu_name()}."), size=(10, 6))
    findings = []
    for method in METHODS:
        for precision, style in (("double", "-"), ("float", "--")):
            times = [data.cuda[(func, method, precision, n, b)]["median_time_core_sec"]
                     for b in data.cuda_blocks]
            best = min(times)
            axis.plot(data.cuda_blocks, [t / best for t in times], style, marker="o", lw=2.2,
                      color=METHOD_COLORS[method],
                      label=f"{METHOD_LABELS[method]}, {precision} (najlepiej {time_label(best)})")
            worst = max(times)
            prefix = f"{METHOD_LABELS[method].capitalize()}, {precision}: "
            if worst / best < 1.05:
                findings.append(prefix + "rozmiar bloku praktycznie bez znaczenia (różnica "
                                f"poniżej 5%, czas ok. {time_label(best)}).")
            else:
                findings.append(prefix + f"najlepszy blok {data.cuda_blocks[times.index(best)]} "
                                f"({time_label(best)}), najgorszy "
                                f"{data.cuda_blocks[times.index(worst)]} "
                                f"({times_label(worst / best)} wolniej).")
    axis.axhline(1.0, color="#999999", lw=1, ls=":")
    axis.set_xscale("log", base=2)
    axis.set_xticks(data.cuda_blocks, labels=[str(b) for b in data.cuda_blocks])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_ylim(0.95, None)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: num(value, 2)))
    axis.set_xlabel("rozmiar bloku (wątków w bloku)")
    axis.set_ylabel("czas względem najlepszego bloku")
    style_axis(axis)
    axis.legend(loc="upper left", fontsize=9.5)
    return save(figure, plots_dir, f"08_gpu_rozmiar_bloku_{func}.png"), findings


# ---------------------------------------------------------------- opis (README i HTML)

SECTIONS = [
    {
        "plot": plot_error_vs_n,
        "title": "Im więcej losowych punktów, tym dokładniejszy wynik",
        "question": "Jak błąd wyniku zależy od liczby losowych punktów N i czy metoda warstwowa "
                    "jest dokładniejsza od klasycznej?",
        "how": ["Obie osie są logarytmiczne: każda kreska to 10× więcej (lub mniej).",
                "Kropki to pojedyncze przebiegi – widać, że wynik Monte Carlo jest losowy. "
                "Linia to wartość typowa (mediana).",
                "Szara przerywana linia to teoria: błąd maleje jak 1/√N. Jeśli linie danych "
                "biegną do niej równolegle, metoda działa zgodnie z teorią.",
                "Niższa linia = dokładniejsza metoda przy tej samej liczbie punktów."],
    },
    {
        "plot": plot_confidence,
        "title": "Czy program sam wie, jak bardzo może się mylić?",
        "question": "Czy przedział ufności 95%, który program liczy bez znajomości dokładnej "
                    "wartości, naprawdę ją obejmuje w ok. 95% przypadków?",
        "how": ["Każdy poziomy odcinek to jeden przebieg: kółko = wynik, odcinek = przedział 95%.",
                "Czarna przerywana linia to dokładna wartość całki (znamy ją: 2 dla sin, 10 dla "
                "wielomianu).",
                "Odcinek przecinający linię = przedział trafił. Czerwony = chybił. Przy 95% "
                "powinien chybiać mniej więcej 1 na 20.",
                "Szerokość odcinków pokazuje niepewność: węższe = dokładniejsza metoda."],
    },
    {
        "plot": plot_speedup,
        "title": "Ile razy szybciej, gdy liczy więcej rdzeni?",
        "question": "Jak dobrze obliczenia skalują się na wiele rdzeni CPU w OpenMP (wątki) "
                    "i MPI (procesy)?",
        "how": ["Przyspieszenie = czas na 1 rdzeniu / czas na p rdzeniach. Kropkowana linia to "
                "ideał (2 rdzenie = 2× szybciej).",
                "Procent przy ostatnim punkcie to efektywność: jaka część ideału została osiągnięta.",
                "Szare tło: wątków jest więcej niż rdzeni fizycznych, dwa wątki dzielą jeden "
                "rdzeń (SMT), więc dalszy zysk jest mały.",
                "OpenMP i MPI liczą to samo; różnią się tym, czy pracownicy mają wspólną pamięć "
                "(OpenMP), czy wymieniają wyniki komunikatami (MPI)."],
    },
    {
        "plot": plot_accuracy_vs_time,
        "title": "Która wersja najszybciej daje dokładny wynik?",
        "question": "Ile czasu trzeba, żeby osiągnąć zadany błąd – czyli główne pytanie tematu "
                    "„Monte Carlo z kontrolą dokładności”.",
        "how": ["Oś pozioma to czas, pionowa to błąd. Lewy dolny róg = szybko i dokładnie.",
                "Kolejne punkty na linii to coraz większe N: błąd spada, czas rośnie.",
                "Żeby porównać wersje przy tej samej dokładności, poprowadź w myślach poziomą "
                "linię i sprawdź, która linia przetnie ją najbardziej z lewej.",
                "Przerywana szara = metoda klasyczna na 1 rdzeniu, czyli punkt wyjścia."],
    },
    {
        "plot": plot_all_versions,
        "title": "Porównanie wszystkich wersji",
        "question": "Ile dają poszczególne wersje (OpenMP, MPI, GPU) w porównaniu z jednym "
                    "rdzeniem CPU przy tej samej liczbie punktów?",
        "how": ["Pasek = czas obliczeń; skala jest logarytmiczna, bo różnice sięgają ponad 100×.",
                "Liczba z prawej: ile razy szybciej niż 1 rdzeń CPU tej samej metody.",
                "GPU double liczy z tą samą precyzją co CPU. GPU float jest szybszy, ale liczy "
                "na liczbach o mniejszej precyzji."],
    },
    {
        "plot": plot_cost,
        "title": "Na co idzie czas obliczeń?",
        "question": "Co jest droższe: losowanie punktów czy liczenie wartości funkcji?",
        "how": ["Każdy pasek to 100% czasu jednej wersji.",
                "Turkusowe = generator liczb losowych, piaskowe = liczenie f(x).",
                "Czas f(x) jest różnicą dwóch pomiarów (pełny przebieg minus przebieg, który "
                "tylko losuje), więc to przybliżenie."],
    },
    {
        "plot": plot_gpu_throughput,
        "title": "GPU potrzebuje dużo pracy, żeby się rozpędzić",
        "question": "Od jakiej wielkości zadania opłaca się karta graficzna?",
        "how": ["Przepustowość = ile punktów na sekundę; wyżej = lepiej.",
                "Rosnąca linia: sprzęt ma jeszcze wolne zasoby. Płaska: sprzęt jest w pełni zajęty.",
                "GPU ma tysiące prostych rdzeni, więc potrzebuje dużo większego N niż CPU, "
                "żeby wszystkie miały pracę."],
    },
    {
        "plot": plot_gpu_block,
        "title": "Czy ustawienie GPU (rozmiar bloku) ma znaczenie?",
        "question": "Jak liczba wątków w bloku GPU wpływa na czas obliczeń?",
        "how": ["Wartość 1,0 = najlepszy rozmiar bloku dla danej wersji; 1,5 = o połowę wolniej.",
                "Płaska linia oznacza, że rozmiar bloku nie ma znaczenia.",
                "W metodzie warstwowej każda warstwa ma osobne bloki, więc przy dużych blokach "
                "może być ich mniej niż multiprocesorów karty i część karty stoi."],
    },
]

INTRO_MD = """\
## Projekt w skrócie

Liczymy całkę metodą Monte Carlo: losujemy N punktów x z przedziału, liczymy dla nich f(x),
a średnią mnożymy przez długość przedziału. Im więcej punktów, tym dokładniejszy wynik, ale
tym dłużej to trwa. Dlatego to samo zadanie liczymy w kilku wersjach równoległych i mierzymy,
jak szybko i jak dokładnie liczy każda z nich.

**Pojęcia używane na wykresach**

- **N** – liczba losowych punktów (próbek).
- **Metoda klasyczna** – punkty losowane z całego przedziału.
  **Metoda warstwowa** – przedział dzielony na {layers} równych części (warstw), w każdej tyle
  samo punktów; punkty rozkładają się równomierniej, więc błąd jest mniejszy.
- **Błąd** – |wynik − dokładna wartość|. Dokładne wartości znamy (2 i 10), więc możemy
  sprawdzić, o ile Monte Carlo się myli.
- **Przedział ufności 95%** – zakres, który program podaje razem z wynikiem, licząc go tylko
  z wylosowanych punktów (wynik ± 1,96 × błąd standardowy).
- **Przebieg / ziarno** – jedno uruchomienie z innym ziarnem losowania. Każdą konfigurację
  uruchamiamy {seeds} razy i pokazujemy medianę (wartość typową).
- **Wersje**: 1 rdzeń CPU (punkt odniesienia), OpenMP (wątki ze wspólną pamięcią),
  MPI (osobne procesy, które na końcu sumują wyniki), GPU (CUDA, karta graficzna;
  double = pełna precyzja, float = mniejsza).
- **Czas obliczeń** – czas samej pętli losowania i liczenia, bez uruchamiania programu.

**Sprzęt i ustawienia tego pomiaru**

- Procesor: {cpu} ({physical} rdzeni fizycznych, {logical} wątków logicznych).
- Karta graficzna: {gpu}.
- N: {samples}; wątki OpenMP: {threads}; procesy MPI: {procs}.
- Data pomiarów: {date}. Szczegółowe liczby: pliki CSV w `data/`.
"""


def build_intro(data):
    return INTRO_MD.format(
        layers=data.info.get("Liczba warstw (stratified)", "10"),
        seeds=data.seed_count,
        cpu=data.cpu_name(),
        physical=data.physical_cores or "?",
        logical=data.info.get("Wątki logiczne (os.cpu_count)", "?"),
        gpu=data.gpu_name() if data.cuda is not None else "nie mierzono",
        samples=", ".join(count_label(n) for n in data.samples),
        threads=", ".join(map(str, data.threads)),
        procs=", ".join(map(str, data.procs)) if data.procs else "nie mierzono",
        date=data.info.get("Data pomiarów", "nieznana"),
    )


def build_markdown(intro, sections, hardware):
    lines = [f"# Wykresy z opisami: {hardware}", "",
             "Plik generuje `scripts/make_plots.py` z danych w `data/` (uruchamiany na końcu "
             "`run_experiments.py`). To samo w jednym pliku do otwarcia w przeglądarce: "
             "`wykresy.html`.", "", intro, "## Wykresy", ""]
    for number, section in enumerate(sections, 1):
        lines += [f"### {number}. {section['title']}", "",
                  f"**Pytanie:** {section['question']}", "", "**Jak czytać:**", ""]
        lines += [f"- {item}" for item in section["how"]]
        lines.append("")
        for func, (image, findings) in section["results"].items():
            lines += [f"#### {FUNCTIONS[func]['label']}", "", f"![{section['title']}]({image})", "",
                      "**Co widać:**", ""]
            lines += [f"- {item}" for item in findings]
            lines.append("")
    return "\n".join(lines)


def markdown_inline(text):
    # **pogrubienie** i `kod` z opisu zamienione na HTML
    escaped = html.escape(text)
    parts = escaped.split("**")
    escaped = "".join(f"<strong>{p}</strong>" if i % 2 else p for i, p in enumerate(parts))
    parts = escaped.split("`")
    return "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts))


def intro_html(intro):
    out, in_list, paragraph = [], False, []

    def flush():
        if paragraph:
            out.append(f"<p>{markdown_inline(' '.join(paragraph))}</p>")
            paragraph.clear()

    for raw in intro.splitlines():
        line = raw.strip()
        if line.startswith("## "):
            flush()
            out.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("- "):
            flush()
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{markdown_inline(line[2:])}</li>")
        elif not line:
            flush()
            if in_list:
                out.append("</ul>")
                in_list = False
        elif in_list:
            out[-1] = out[-1][:-len("</li>")] + " " + markdown_inline(line) + "</li>"
        else:
            paragraph.append(line)
    flush()
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def build_html(intro, sections, plots_dir, hardware):
    body = [intro_html(intro), "<h2>Wykresy</h2>"]
    toc = []
    for number, section in enumerate(sections, 1):
        anchor = f"w{number}"
        toc.append(f'<li><a href="#{anchor}">{html.escape(section["title"])}</a></li>')
        body.append(f'<section id="{anchor}"><h3>{number}. {html.escape(section["title"])}</h3>')
        body.append(f"<p><strong>Pytanie:</strong> {html.escape(section['question'])}</p>")
        body.append("<p><strong>Jak czytać:</strong></p><ul>"
                    + "".join(f"<li>{html.escape(item)}</li>" for item in section["how"])
                    + "</ul>")
        for func, (image, findings) in section["results"].items():
            with open(os.path.join(plots_dir, image), "rb") as image_file:
                encoded = base64.b64encode(image_file.read()).decode("ascii")
            body.append(f"<h4>{html.escape(FUNCTIONS[func]['label'])}</h4>")
            body.append(f'<img src="data:image/png;base64,{encoded}" '
                        f'alt="{html.escape(section["title"])}">')
            body.append("<p><strong>Co widać:</strong></p><ul>"
                        + "".join(f"<li>{html.escape(item)}</li>" for item in findings) + "</ul>")
        body.append("</section>")
    return f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<title>Monte Carlo: wykresy z opisami ({html.escape(hardware)})</title>
<style>
  body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; max-width: 980px;
         margin: 2rem auto; padding: 0 1.2rem; line-height: 1.55; color: #222; }}
  h1 {{ margin-bottom: 0.2rem; }}
  .hw {{ font-size: 1.15rem; margin-top: 0; }}
  h2 {{ margin-top: 2.4rem; border-bottom: 2px solid #ddd; padding-bottom: 0.2rem; }}
  h3 {{ margin-top: 2.6rem; }}
  h4 {{ margin: 1.6rem 0 0.4rem; color: #555; }}
  img {{ max-width: 100%; border: 1px solid #e3e3e3; border-radius: 4px; }}
  code {{ background: #f3f3f3; padding: 0 0.25rem; border-radius: 3px; }}
  .toc {{ background: #f7f7f7; padding: 0.8rem 1.4rem; border-radius: 6px; }}
  section {{ break-inside: avoid-page; }}
  @media print {{ body {{ max-width: none; }} h3 {{ break-before: page; }} }}
</style>
</head>
<body>
<h1>Monte Carlo: wykresy z opisami</h1>
<p class="hw">Sprzęt: <strong>{html.escape(hardware)}</strong></p>
<p>Wygenerowane przez <code>scripts/make_plots.py</code> z danych w <code>data/</code>.
Liczby w punktach „Co widać” są liczone z danych przy każdym generowaniu.</p>
<div class="toc"><strong>Spis wykresów</strong><ol>{''.join(toc)}</ol></div>
{chr(10).join(body)}
</body>
</html>
"""


# ---------------------------------------------------------------- całość

def draw_all(data_dir="data", plots_dir="plots"):
    data = Data(data_dir)
    os.makedirs(plots_dir, exist_ok=True)
    for name in os.listdir(plots_dir):
        if name.endswith(".png"):
            os.remove(os.path.join(plots_dir, name))

    sections = []
    for spec in SECTIONS:
        results = {}
        for func in FUNCTIONS:
            image, findings = spec["plot"](data, func, plots_dir)
            if image:
                results[func] = (image, findings)
        if results:
            sections.append({**spec, "results": results})

    intro = build_intro(data)
    hardware = data.cpu_name() + (f" + {data.gpu_name()}" if data.cuda is not None else "")
    outputs = (("README.md", build_markdown(intro, sections, hardware)),
               ("wykresy.html", build_html(intro, sections, plots_dir, hardware)))
    for name, text in outputs:
        with open(os.path.join(plots_dir, name), "w", encoding="utf-8", newline="\n") as out:
            out.write(text)
    count = sum(len(s["results"]) for s in sections)
    print(f"Wykresy: {count} plików PNG, opis w {plots_dir}/README.md i {plots_dir}/wykresy.html.")


def main():
    parser = argparse.ArgumentParser(description="Rysuje wykresy i ich opis z CSV w data/ "
                                                 "(bez ponownych pomiarów).")
    parser.add_argument("--data-dir", default="data", help="katalog z CSV (domyślnie data)")
    parser.add_argument("--plots-dir", default="plots", help="katalog na wykresy (domyślnie plots)")
    args = parser.parse_args()
    draw_all(args.data_dir, args.plots_dir)


if __name__ == "__main__":
    main()
