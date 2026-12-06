# Wykresy: jak je czytać

Wszystkie wykresy i tabele generuje `scripts/run_experiments.py` z plików w `data/`.
Konfiguracja sprzętu: `data/system_info.txt`.
Dane MPI: `data/mpi_raw_results.csv` i `data/mpi_summary.csv` (kolumna `processes` to liczba procesów MPI).
Dane GPU: `data/cuda_raw_results.csv`, `data/cuda_summary.csv`, `data/cuda_cost_breakdown.csv`.

## Parametry eksperymentu

- Funkcje: sin(x) na [0, π] (wynik dokładny 2), 3(x-1)²+4 na [0, 2] (wynik dokładny 10).
- Metody: klasyczna (jedna warstwa) i warstwowa (K = 10 warstw).
- Liczba próbek N: 10 000, 100 000, 1 000 000, 10 000 000. Te same N dla obu metod.
- Liczba wątków p: 1, 2, 4, 8, 16, 32. Wątków logicznych jest 16; wartości powyżej są oversubscription i nie są na wykresach przyspieszenia.
- Rozmiar partii: 10 000 próbek. Partie są rozdzielane między wątki, więc przy N mniejszym niż p × rozmiar partii nie wszystkie wątki mają pracę. Dane dla małych N i dużych p nie pokazują wtedy prawdziwego skalowania; wykresy przyspieszenia używają największego N z siatki (N = 10⁷).
- Ziarna: 20 na konfigurację. Przed każdą konfiguracją jedno uruchomienie rozgrzewkowe, którego wynik nie trafia do danych.
- Czas rdzenia: pętla próbkowania w C (losowanie, f(x), sumy partii). Pula wątków OpenMP jest tworzona przed startem pomiaru (pusta sekcja równoległa), więc czas rdzenia nie zawiera tworzenia wątków. Czas pełny: całe uruchomienie programu mierzone w Pythonie.
- Procesy MPI: 1, 2, 4, 8, 16. Jeden wątek na proces, uruchomienie `mpirun --use-hwthread-cpus -np p`. Wszystkie procesy działają na jednym komputerze, więc jest to MPI lokalne, a nie pomiar skalowalności klastra.
- W MPI czas rdzenia to najdłuższe obliczenia lokalne spośród procesów, a czas agregacji to `MPI_Reduce` i scalanie. Czas pełny MPI zawiera też start `mpirun`.
- GPU (CUDA): precyzje double i float (sumy zawsze w double), N: 10 000, 100 000, 1 000 000, 10 000 000, 100 000 000, 1 000 000 000, domyślny blok 256 wątków, rozmiary bloku badane przy N = 10⁹: 32, 64, 128, 256, 512, 1024. Liczba bloków dobierana automatycznie (jedna pełna fala na karcie).
- Na GPU czas rdzenia to czas kernela (zdarzenia CUDA, po synchronizacji), czas agregacji to kopiowanie sum bloków na CPU i scalanie, a `time_full_sec` obejmuje też przydział i zwolnienie pamięci. Przed pomiarem: utworzenie kontekstu CUDA i jedno uruchomienie rozgrzewkowe kernela.
- Punkt na wykresie to mediana z 20 ziaren. Słupki błędów to rozstęp międzykwartylowy: od kwartyla 1 (Q1) do kwartyla 3 (Q3).

## Wykresy

### `speedup_<funkcja>.png`: przyspieszenie

- Pytanie: ile razy szybciej działa program przy p wątkach (OpenMP) albo p procesach (MPI) niż przy jednym.
- Oś pozioma: liczba wątków albo procesów p (skala liniowa).
- Oś pionowa: przyspieszenie S(p) = T(1) / T(p), skala liniowa. T to mediana czasu rdzenia dla N = 10⁷.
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
- Przy 20 ziarnach udział zmienia się skokowo co 1/20 ≈ 0,05.
- Jak czytać: wartości blisko 0,95 oznaczają, że przedziały zachowują się zgodnie z teorią.

### `cost_breakdown_<funkcja>.png`: podział kosztu

- Pytanie: z czego składa się czas działania.
- Słupki: cztery konfiguracje (metoda i p) dla N = 10⁷. Pod etykietą podano całkowity czas T.
- Części słupka:
  - RNG: czas samego losowania (tryb `--timing rng`).
  - f(x): różnica czasu pełnego i czasu RNG.
  - agregacja: czas scalania partii, estymaty i wariancji.
- Jak czytać: duży udział RNG oznacza, że generator jest wąskim gardłem. Duży udział f(x) oznacza, że koszt leży w funkcji podcałkowej.
- Uwaga: część „RNG” zawiera też narzut pętli i partii, bo tryb RNG przechodzi tę samą strukturę.
- Agregacja trwa rzędu mikrosekund, czyli poniżej 0,01 % całego czasu. Na wykresie jest więc niewidoczna; jest w legendzie dla kompletności.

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
