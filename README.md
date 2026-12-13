# Monte Carlo (O06), Etap 1

Założenia i zakres: [ZALOZENIA_PROJEKTU.md](ZALOZENIA_PROJEKTU.md). Co zostało do zrobienia: [TODO.md](TODO.md).

## Szybki start

W WSL, z katalogu projektu uruchom jedno polecenie:

```bash
cd /mnt/c/Users/Komputer/Desktop/sem9/prir/Monte-Carlo-Parallel-Benchmark
python3 scripts/run_experiments.py
```

Skrypt sam kompiluje programy (`make`, `make mpi`, `make cuda`), sprawdza poprawność, wykonuje wszystkie przebiegi OpenMP, MPI i CUDA, zapisuje wyniki do `data/` i wykresy do `plots/`. Nie trzeba nic kompilować ręcznie.

Same wykresy można przerysować z gotowych danych, bez ponownych pomiarów (działa też w Windows):

```bash
python3 scripts/make_plots.py                       # data/ -> plots/
python3 scripts/make_plots.py --data-dir data_test --plots-dir plots_test
```

## Opcje skryptu (siatka wątków, N, ziarna)

Bez opcji skrypt robi pełną domyślną konfigurację. Siatkę można zmienić z wiersza poleceń, bez edycji kodu:

```bash
python3 scripts/run_experiments.py --help

# szybka próba, wyniki do osobnych katalogów (nie nadpisują data/ i plots/)
python3 scripts/run_experiments.py --threads 1,4,8 --seeds 5 --samples 10000,1000000 \
    --data-dir data_test --plots-dir plots_test

# pełny pomiar z własną siatką wątków
python3 scripts/run_experiments.py --threads 1,2,4,6,8,12,16,24,32 --omp-wait-policy passive
```

- `--threads`: siatka p, np. `1,2,4,8,12` (musi zawierać `1`). Domyślnie: potęgi dwójki do 2× liczby wątków logicznych plus sama liczba wątków logicznych komputera.
- `--samples`: siatka N (podzielne przez 10). `--seeds`: liczba ziaren (do raportu co najmniej 5).
- `--data-dir`, `--plots-dir`: dokąd zapisać wyniki. Dobrze dać każdemu komputerowi osobny katalog (np. `data_ryzen`), bo pomiary z różnych maszyn nie są porównywalne.
- `--mpi-procs`: siatka liczby procesów MPI, np. `1,2,4,8,12` (musi zawierać `1`, najwyżej liczba wątków logicznych). Domyślnie: potęgi dwójki do liczby wątków logicznych plus liczba rdzeni fizycznych i wątków logicznych (na Ryzenie 9 9900X: 1, 2, 4, 8, 12, 16, 24).
- `--skip-mpi`: pomija wersję MPI (np. na komputerze bez Open MPI).
- `--cuda-samples`: siatka N dla GPU (domyślnie siatka CPU plus 10⁸ i 10⁹). `--cuda-blocks`: rozmiary bloku badane przy największym N (domyślnie 32, 64, 128, 256, 512, 1024). `--skip-cuda`: pomija wersję CUDA.
- `--omp-wait-policy passive`: ustawia `OMP_WAIT_POLICY` dla uruchomień. Przy p równym liczbie wątków logicznych domyślne oczekiwanie aktywne potrafi wydłużyć czas kilkukrotnie (zapaść S(p)); `passive` to usuwa. Zapisywane w `system_info.txt`.
- Wykresy przyspieszenia i podziału kosztu używają największego N z siatki i p nieprzekraczających liczby wątków logicznych; większe p to oversubscription.

## Wymagania (jednorazowo)

```bash
sudo apt update
sudo apt install build-essential python3 python3-pip openmpi-bin libopenmpi-dev
python3 -m pip install --user --break-system-packages -r requirements.txt
```

## Pojedyncze uruchomienie programu C

Opcjonalnie, np. do sprawdzenia wyniku dla jednego ustawienia:

```bash
make
./src/mc_app --func sin --method classic --samples 1000000 --threads 4 --seed 1
./src/mc_app --func poly --method stratified --samples 1000000 --layers 10 --threads 4 --seed 1
```

Wynik (jedna linia CSV): `estimate,error,ci_low,ci_high,std_error,time_core_sec,time_agg_sec`

## Wersja MPI

Instalacja (jednorazowo, w WSL):

```bash
sudo apt install openmpi-bin libopenmpi-dev
```

Skrypt `run_experiments.py` robi pomiary MPI automatycznie. Szybki test samego MPI (porównanie z wersją sekwencyjną dla kilku liczb procesów): `bash scripts/test_mpi.sh`.

Ręczne budowanie i uruchomienie (opcje jak w `mc_app`; liczbę procesów podaje `-np`, `--threads` jest ignorowane, każdy proces jest jednowątkowy):

```bash
make mpi
mpirun -np 4 ./src/mc_mpi --func sin --method classic --samples 10000000 --seed 1
mpirun -np 4 ./src/mc_mpi --func poly --method stratified --samples 10000000 --layers 10 --seed 1
```

- Każdy proces liczy ciągły, rozłączny zakres partii (te same globalne indeksy próbek co w wersji sekwencyjnej), potem `MPI_Reduce` sumuje sumy i sumy kwadratów warstw w procesie 0.
- `time_core_sec`: najdłuższe obliczenia lokalne spośród procesów; `time_agg_sec`: komunikacja (`MPI_Reduce`) i scalanie.
- Wynik zgadza się z `./src/mc_app --impl seq` z dokładnością do zaokrągleń (inna kolejność dodawania, różnica rzędu 1e-15).
- Pomiar na jednym komputerze to MPI lokalne, nie skalowalność klastra.
- Dla `-np` większego niż liczba rdzeni fizycznych Open MPI wymaga `--use-hwthread-cpus` (wątki logiczne) albo `--oversubscribe`.

## Wersja CUDA

Wymaga CUDA Toolkit w WSL (`nvcc`) i karty NVIDIA. Szybki test (porównanie z wersją sekwencyjną dla obu precyzji i kilku bloków, potem czasy dla 10⁹ próbek): `bash scripts/test_cuda.sh`.

Ręczne budowanie i uruchomienie (opcje jak w `mc_app`, `--threads` i `--batch` są ignorowane):

```bash
make cuda
./src/mc_cuda --func sin --method classic --samples 100000000 --seed 1 --precision double --block 256
./src/mc_cuda --func poly --method stratified --samples 100000000 --layers 10 --seed 1 --precision float
```

- `--precision double|float`: precyzja losowania i f(x) na GPU; sumy zawsze w `double`. Karty do gier liczą `double` wielokrotnie wolniej niż `float`, dlatego mierzymy obie: porównanie tej samej jakości co CPU to `double`.
- `--block B`: wątków w bloku (potęga dwójki 32–1024, domyślnie 256). `--blocks G`: bloków na warstwę (domyślnie 0 = automatycznie, jedna pełna fala na karcie).
- Siatka 2D: oś y to warstwy, oś x to bloki w warstwie. Każdy wątek liczy wiele próbek w pętli grid-stride (te same globalne indeksy i ten sam generator co CPU, `src/rng_core.h`), blok sumuje swoje wątki w pamięci współdzielonej, CPU dodaje sumy bloków w stałej kolejności i liczy estymatę (`merge_layers`). Bez atomików, więc wynik jest powtarzalny.
- Wyjście: 7 kolumn jak w `mc_app` plus `time_full_sec` (przydział pamięci, kernel, kopiowanie, scalanie, zwolnienie) i liczba bloków na warstwę. `time_core_sec` to czas kernela ze zdarzeń CUDA; przed pomiarem tworzony jest kontekst CUDA i wykonywane jedno uruchomienie rozgrzewkowe.
- RTX 5070 jest nowsza niż CUDA 12.4, więc `Makefile` kompiluje z `-arch=sm_90`, a sterownik tłumaczy kod PTX na kartę. Z CUDA 12.8+: `make cuda NVCC_ARCH=-arch=sm_120`.
- Gdy `nvcc` zgłasza nieobsługiwaną wersję gcc: `NVCC_EXTRA=-allow-unsupported-compiler make cuda` (to samo działa przed `python3 scripts/run_experiments.py`).

## Wyniki

- `data/raw_results.csv`: każdy przebieg osobno
- `data/summary.csv`: mediana i rozrzut czasu, mediana błędu, pokrycie przedziałów ufności
- `data/cost_breakdown.csv`, `data/time_to_eps.csv`, `data/reference_check.csv`, `data/system_info.txt`
- `data/mpi_raw_results.csv`, `data/mpi_summary.csv`: to samo dla MPI (kolumna `processes` = liczba procesów); testy MPI są w `reference_check.csv` (tam kolumna `threads` oznacza liczbę procesów)
- `data/cuda_raw_results.csv`, `data/cuda_summary.csv`, `data/cuda_cost_breakdown.csv`: wyniki GPU; testy GPU w `reference_check.csv` (kolumna `threads` = rozmiar bloku)
- `plots/`: 8 wykresów (osobno dla sin i wielomianu), ponumerowanych w kolejności czytania, oraz ich opis: `plots/README.md` i ten sam opis w jednym pliku `plots/wykresy.html` (z wbudowanymi obrazkami, do otwarcia w przeglądarce). Opisy zawierają wnioski z liczbami policzonymi z danych. Rysuje je `scripts/make_plots.py`.

## Uwagi

- Pliki tekstowe w repozytorium powinny mieć zakończenia LF, inaczej `make` w WSL może nie działać.
- Przed sprawozdaniem zapisać konfigurację komputera (model CPU, liczba rdzeni, wersja WSL, wersja gcc).
