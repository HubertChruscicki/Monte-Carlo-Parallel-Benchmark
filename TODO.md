# Do zrobienia

Stan na 30.11.2026: gotowe są wszystkie wymagane wersje (referencja sekwencyjna, OpenMP, MPI,
CUDA), metoda klasyczna i warstwowa (dodatek dla 2 osób), testy poprawności, pomiary i wykresy
w `scripts/run_experiments.py`. Zostało domknięcie eksperymentów, pomiar końcowy i sprawozdanie.

## 1. Przed pomiarem końcowym (zmieniają to, co mierzy skrypt)

- [ ] **Czas do zadanej dokładności dla wszystkich wersji.** To główny cel tematu (PDF). Obecny
  wykres `time_to_eps_*` pokazuje tylko CPU na 1 wątku i zgrubną siatkę 4 wartości N. Dodać GPU
  (double, float) i najlepsze CPU (OpenMP, MPI). Do wyboru sposób liczenia: gęstsza siatka N
  z medianą błędu (rozszerzenie obecnego) albo reguła kończenia oparta na dokładności
  (losowanie partiami, aż 1,96·SE < ε).
- [ ] **Wykres próbek/s dla CPU** (OpenMP, MPI). PDF wymaga próbek/s; dla GPU wykres już jest
  (`gpu_throughput_*`), dla CPU liczby są tylko w CSV.
- [ ] **Pokrycie przedziałów ufności z dużą liczbą ziaren.** Przy 20 ziarnach udział skacze co
  5 %. Osobny, szybki eksperyment (np. 500 ziaren, 1 wątek, kilka N) i wykres.
- [ ] *(opcjonalnie)* **Dobór liczby bloków GPU.** Przy metodzie warstwowej i bloku 1024 powstaje
  40 bloków na 48 multiprocesorów (RTX 5070), więc część karty stoi (ok. 20 % wolniej). Poprawić
  albo zostawić jako wniosek do raportu.

## 2. Pomiar końcowy

- [ ] Jedno pełne uruchomienie na tym samym komputerze (Ryzen 9 9900X + RTX 5070, WSL):
  `python3 scripts/run_experiments.py --omp-wait-policy passive` (ok. 30–45 min).
- [ ] Zacommitować nowe `data/` i `plots/` (obecne pliki w repo są nieaktualne: z 8.11
  z innego komputera, lokalnie z 15.11 z zapaścią OpenMP przy 24 wątkach).

## 3. Sprawozdanie

Wymagania z PDF (sekcje „Dokumentacja projektu” i „Pomiary”):

- [ ] podział pracy w zespole (obie osoby rozumieją całość),
- [ ] opis danych i funkcji testowych, instrukcja budowania i uruchomienia (jest w README),
- [ ] konfiguracja komputera i oprogramowania (`data/system_info.txt`),
- [ ] testy poprawności (`data/reference_check.csv`) i przypadki brzegowe, tolerancje,
- [ ] dla każdej wersji: podział obliczeń, synchronizacja, komunikacja, decyzje implementacyjne,
- [ ] wyniki: S(p), E(p) dla OpenMP i MPI (MPI lokalne), GPU: czas, przepustowość, wpływ N
  i rozmiaru bloku, koszt generatora i funkcji, porównanie z jawną referencją CPU,
- [ ] błąd, czas do dokładności, próbki/s, przedziały ufności; porównanie klasycznej
  i warstwowej przy tym samym budżecie losowań,
- [ ] wnioski wynikające z pomiarów (także tam, gdzie coś nie przyspiesza).

## Obserwacje z dotychczasowych pomiarów (do wniosków)

- Metoda warstwowa (K = 10): przy tym samym N błąd ok. 4–5× mniejszy (sin), czyli ok. 20× mniej
  próbek do tej samej dokładności; czas do ε = 3·10⁻⁴: 133 ms → 8 ms (CPU, 1 wątek).
- OpenMP i MPI skalują się prawie idealnie do 12 (liczba rdzeni fizycznych), powyżej zysk z SMT
  jest mały. Komunikacja MPI (`MPI_Reduce` 2K liczb) jest pomijalna (dziesiątki µs).
- Bez rozgrzewki puli wątków OpenMP był „karany” za tworzenie wątków w pomiarze; po rozgrzewce
  OpenMP ≈ MPI dla sin. Przy domyślnym `OMP_WAIT_POLICY` i p = 24 występuje zapaść czasu.
- Start MPI (`mpirun`) i kontekstu CUDA trwa ok. 0,2–0,4 s, czyli dużo dłużej niż obliczenia
  dla N = 10⁷; stąd osobno czas rdzenia i czas pełny.
- GPU (N = 10⁷, sin): double ok. 130×, float ok. 600× względem 1 wątku CPU. Przepustowość
  ok. 10¹⁰ próbek/s (double) i 5·10¹⁰ (float), nasycenie od N ≈ 10⁷.
- GPU float jest ograniczony przez generator (ok. 99 % czasu: 64-bitowa arytmetyka całkowita
  SplitMix64), GPU double dla sin przez samą funkcję (ok. 75 %, wolne FP64 na karcie do gier),
  dlatego float jest tylko ok. 5× szybszy, a nie 64×.
