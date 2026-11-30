# Monte Carlo (O06), Etap 1

Założenia i zakres: [ZALOZENIA_PROJEKTU.md](ZALOZENIA_PROJEKTU.md).

## Szybki start

W WSL, z katalogu projektu uruchom jedno polecenie:

```bash
cd /mnt/c/Users/Komputer/Desktop/sem9/prir/Monte-Carlo-Parallel-Benchmark
python3 scripts/run_experiments.py
```

Skrypt sam kompiluje programy (`make` i `make mpi`), sprawdza poprawność, wykonuje wszystkie przebiegi OpenMP i MPI, zapisuje wyniki do `data/` i wykresy do `plots/`. Nie trzeba nic kompilować ręcznie.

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
- `--omp-wait-policy passive`: ustawia `OMP_WAIT_POLICY` dla uruchomień. Przy p równym liczbie wątków logicznych domyślne oczekiwanie aktywne potrafi wydłużyć czas kilkukrotnie (zapaść S(p)); `passive` to usuwa. Zapisywane w `system_info.txt`.
- Wykresy przyspieszenia, efektywności i podziału kosztu używają największego N z siatki i p nieprzekraczających liczby wątków logicznych; większe p to oversubscription.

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

## Wyniki

- `data/raw_results.csv`: każdy przebieg osobno
- `data/summary.csv`: mediana i rozrzut czasu, mediana błędu, pokrycie przedziałów ufności
- `data/cost_breakdown.csv`, `data/time_to_eps.csv`, `data/reference_check.csv`, `data/system_info.txt`
- `data/mpi_raw_results.csv`, `data/mpi_summary.csv`: to samo dla MPI (kolumna `processes` = liczba procesów); testy MPI są w `reference_check.csv` (tam kolumna `threads` oznacza liczbę procesów)
- wykresy `speedup_*` i `efficiency_*` pokazują OpenMP i MPI razem
- `plots/`: wykresy oraz `plots/README.md` z opisem, jak je czytać

## Uwagi

- Pliki tekstowe w repozytorium powinny mieć zakończenia LF, inaczej `make` w WSL może nie działać.
- Przed sprawozdaniem zapisać konfigurację komputera (model CPU, liczba rdzeni, wersja WSL, wersja gcc).
