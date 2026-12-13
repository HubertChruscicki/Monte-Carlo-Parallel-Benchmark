# Wykresy z opisami: AMD Ryzen 9 9900X 12-Core Processor + NVIDIA GeForce RTX 5070

Plik generuje `scripts/make_plots.py` z danych w `data/` (uruchamiany na końcu `run_experiments.py`). To samo w jednym pliku do otwarcia w przeglądarce: `wykresy.html`.

## Projekt w skrócie

Liczymy całkę metodą Monte Carlo: losujemy N punktów x z przedziału, liczymy dla nich f(x),
a średnią mnożymy przez długość przedziału. Im więcej punktów, tym dokładniejszy wynik, ale
tym dłużej to trwa. Dlatego to samo zadanie liczymy w kilku wersjach równoległych i mierzymy,
jak szybko i jak dokładnie liczy każda z nich.

**Pojęcia używane na wykresach**

- **N** – liczba losowych punktów (próbek).
- **Metoda klasyczna** – punkty losowane z całego przedziału.
  **Metoda warstwowa** – przedział dzielony na 10 równych części (warstw), w każdej tyle
  samo punktów; punkty rozkładają się równomierniej, więc błąd jest mniejszy.
- **Błąd** – |wynik − dokładna wartość|. Dokładne wartości znamy (2 i 10), więc możemy
  sprawdzić, o ile Monte Carlo się myli.
- **Przedział ufności 95%** – zakres, który program podaje razem z wynikiem, licząc go tylko
  z wylosowanych punktów (wynik ± 1,96 × błąd standardowy).
- **Przebieg / ziarno** – jedno uruchomienie z innym ziarnem losowania. Każdą konfigurację
  uruchamiamy 20 razy i pokazujemy medianę (wartość typową).
- **Wersje**: 1 rdzeń CPU (punkt odniesienia), OpenMP (wątki ze wspólną pamięcią),
  MPI (osobne procesy, które na końcu sumują wyniki), GPU (CUDA, karta graficzna;
  double = pełna precyzja, float = mniejsza).
- **Czas obliczeń** – czas samej pętli losowania i liczenia, bez uruchamiania programu.

**Sprzęt i ustawienia tego pomiaru**

- Procesor: AMD Ryzen 9 9900X 12-Core Processor (12 rdzeni fizycznych, 24 wątków logicznych).
- Karta graficzna: NVIDIA GeForce RTX 5070.
- N: 10 tys., 100 tys., 1 mln, 10 mln; wątki OpenMP: 1, 2, 4, 8, 16, 24; procesy MPI: 1, 2, 4, 8, 12, 16, 24.
- Data pomiarów: 2026-12-12 16:23:52. Szczegółowe liczby: pliki CSV w `data/`.

## Wykresy

### 1. Im więcej losowych punktów, tym dokładniejszy wynik

**Pytanie:** Jak błąd wyniku zależy od liczby losowych punktów N i czy metoda warstwowa jest dokładniejsza od klasycznej?

**Jak czytać:**

- Obie osie są logarytmiczne: każda kreska to 10× więcej (lub mniej).
- Kropki to pojedyncze przebiegi – widać, że wynik Monte Carlo jest losowy. Linia to wartość typowa (mediana).
- Szara przerywana linia to teoria: błąd maleje jak 1/√N. Jeśli linie danych biegną do niej równolegle, metoda działa zgodnie z teorią.
- Niższa linia = dokładniejsza metoda przy tej samej liczbie punktów.

#### sin(x) na przedziale [0, π]

![Im więcej losowych punktów, tym dokładniejszy wynik](01_blad_a_liczba_punktow_sin.png)

**Co widać:**

- Metoda klasyczna: błąd maleje mniej więcej jak N^−0,55 (teoria: N^−0,5); od 0,0092 przy 10 tys. do 0,00020 przy 10 mln punktów.
- Metoda warstwowa: błąd maleje mniej więcej jak N^−0,49 (teoria: N^−0,5); od 0,0011 przy 10 tys. do 0,000044 przy 10 mln punktów.
- Metoda warstwowa ma ok. 4,8× mniejszy błąd standardowy przy tym samym N, czyli tę samą dokładność osiąga przy ok. 23× mniejszej liczbie punktów (błąd ~ 1/√N).

#### 3(x−1)² + 4 na przedziale [0, 2]

![Im więcej losowych punktów, tym dokładniejszy wynik](01_blad_a_liczba_punktow_poly.png)

**Co widać:**

- Metoda klasyczna: błąd maleje mniej więcej jak N^−0,57 (teoria: N^−0,5); od 0,018 przy 10 tys. do 0,00034 przy 10 mln punktów.
- Metoda warstwowa: błąd maleje mniej więcej jak N^−0,47 (teoria: N^−0,5); od 0,0022 przy 10 tys. do 0,000097 przy 10 mln punktów.
- Metoda warstwowa ma ok. 4,5× mniejszy błąd standardowy przy tym samym N, czyli tę samą dokładność osiąga przy ok. 20× mniejszej liczbie punktów (błąd ~ 1/√N).

### 2. Czy program sam wie, jak bardzo może się mylić?

**Pytanie:** Czy przedział ufności 95%, który program liczy bez znajomości dokładnej wartości, naprawdę ją obejmuje w ok. 95% przypadków?

**Jak czytać:**

- Każdy poziomy odcinek to jeden przebieg: kółko = wynik, odcinek = przedział 95%.
- Czarna przerywana linia to dokładna wartość całki (znamy ją: 2 dla sin, 10 dla wielomianu).
- Odcinek przecinający linię = przedział trafił. Czerwony = chybił. Przy 95% powinien chybiać mniej więcej 1 na 20.
- Szerokość odcinków pokazuje niepewność: węższe = dokładniejsza metoda.

#### sin(x) na przedziale [0, π]

![Czy program sam wie, jak bardzo może się mylić?](02_przedzial_ufnosci_sin.png)

**Co widać:**

- Łącznie dla wszystkich N (10 tys.–10 mln) przedział obejmuje dokładną wartość: klasyczne 79/80 (99%), warstwowe 75/80 (94%). Oczekiwane: ok. 95%. Przy 20 przebiegach na N pojedyncza wartość skacze co 5 punktów procentowych, dlatego liczymy łącznie.
- Przy N = 1 mln przedział warstwowy jest ok. 4,8× węższy niż klasyczny: program słusznie „wie”, że jest dokładniejszy.

#### 3(x−1)² + 4 na przedziale [0, 2]

![Czy program sam wie, jak bardzo może się mylić?](02_przedzial_ufnosci_poly.png)

**Co widać:**

- Łącznie dla wszystkich N (10 tys.–10 mln) przedział obejmuje dokładną wartość: klasyczne 78/80 (98%), warstwowe 75/80 (94%). Oczekiwane: ok. 95%. Przy 20 przebiegach na N pojedyncza wartość skacze co 5 punktów procentowych, dlatego liczymy łącznie.
- Przy N = 1 mln przedział warstwowy jest ok. 4,5× węższy niż klasyczny: program słusznie „wie”, że jest dokładniejszy.

### 3. Ile razy szybciej, gdy liczy więcej rdzeni?

**Pytanie:** Jak dobrze obliczenia skalują się na wiele rdzeni CPU w OpenMP (wątki) i MPI (procesy)?

**Jak czytać:**

- Przyspieszenie = czas na 1 rdzeniu / czas na p rdzeniach. Kropkowana linia to ideał (2 rdzenie = 2× szybciej).
- Procent przy ostatnim punkcie to efektywność: jaka część ideału została osiągnięta.
- Szare tło: wątków jest więcej niż rdzeni fizycznych, dwa wątki dzielą jeden rdzeń (SMT), więc dalszy zysk jest mały.
- OpenMP i MPI liczą to samo; różnią się tym, czy pracownicy mają wspólną pamięć (OpenMP), czy wymieniają wyniki komunikatami (MPI).

#### sin(x) na przedziale [0, π]

![Ile razy szybciej, gdy liczy więcej rdzeni?](03_przyspieszenie_sin.png)

**Co widać:**

- OpenMP, metoda klasyczna: 13× szybciej przy p = 24 (efektywność 55%).
- MPI, metoda klasyczna: 15× szybciej przy p = 24 (efektywność 64%); przy p = 12 (rdzenie fizyczne) 9,1× (76%).
- OpenMP, metoda warstwowa: 9,2× szybciej przy p = 24 (efektywność 38%).
- MPI, metoda warstwowa: 11× szybciej przy p = 24 (efektywność 47%); przy p = 12 (rdzenie fizyczne) 7,7× (64%).

#### 3(x−1)² + 4 na przedziale [0, 2]

![Ile razy szybciej, gdy liczy więcej rdzeni?](03_przyspieszenie_poly.png)

**Co widać:**

- OpenMP, metoda klasyczna: 5,2× szybciej przy p = 24 (efektywność 22%).
- MPI, metoda klasyczna: 10× szybciej przy p = 24 (efektywność 44%); przy p = 12 (rdzenie fizyczne) 6,5× (54%).
- OpenMP, metoda warstwowa: 5,8× szybciej przy p = 24 (efektywność 24%).
- MPI, metoda warstwowa: 11× szybciej przy p = 24 (efektywność 46%); przy p = 12 (rdzenie fizyczne) 9,0× (75%).

### 4. Która wersja najszybciej daje dokładny wynik?

**Pytanie:** Ile czasu trzeba, żeby osiągnąć zadany błąd – czyli główne pytanie tematu „Monte Carlo z kontrolą dokładności”.

**Jak czytać:**

- Oś pozioma to czas, pionowa to błąd. Lewy dolny róg = szybko i dokładnie.
- Kolejne punkty na linii to coraz większe N: błąd spada, czas rośnie.
- Żeby porównać wersje przy tej samej dokładności, poprowadź w myślach poziomą linię i sprawdź, która linia przetnie ją najbardziej z lewej.
- Przerywana szara = metoda klasyczna na 1 rdzeniu, czyli punkt wyjścia.

#### sin(x) na przedziale [0, π]

![Która wersja najszybciej daje dokładny wynik?](04_dokladnosc_a_czas_sin.png)

**Co widać:**

- Błąd ≤ 0,00020 (tyle osiąga metoda klasyczna na 1 rdzeniu przy 10 mln punktów) – najkrótszy czas na siatce N: klasyczne, 1 rdzeń CPU: 132 ms (N = 10 mln); warstwowe, 1 rdzeń CPU: 7,9 ms (N = 1 mln); warstwowe, OpenMP 24 wątków: 2,79 ms (N = 1 mln); warstwowe, MPI 24 procesów: 778 µs (N = 1 mln); warstwowe, GPU (double): 125 µs (N = 1 mln).
- Lepsza metoda (warstwowa) i równoległość sumują się: pierwsza zmniejsza potrzebne N, druga skraca czas dla danego N.
- Przy małym N MPI jest dużo szybsze od OpenMP (N = 10 tys.: 23,9 µs wobec 1,88 ms), bo nie ma stałego narzutu budzenia wątków. Czas MPI nie obejmuje jednak startu procesów (mpirun), który trwa ok. 0,2–0,4 s, więc przy jednorazowym małym zadaniu MPI i tak byłoby wolniejsze.

#### 3(x−1)² + 4 na przedziale [0, 2]

![Która wersja najszybciej daje dokładny wynik?](04_dokladnosc_a_czas_poly.png)

**Co widać:**

- Błąd ≤ 0,00034 (tyle osiąga metoda klasyczna na 1 rdzeniu przy 10 mln punktów) – najkrótszy czas na siatce N: klasyczne, 1 rdzeń CPU: 23,2 ms (N = 10 mln); warstwowe, 1 rdzeń CPU: 2,3 ms (N = 1 mln); warstwowe, OpenMP 24 wątków: 2,27 ms (N = 1 mln); warstwowe, MPI 24 procesów: 243 µs (N = 1 mln); warstwowe, GPU (double): 55,3 µs (N = 1 mln).
- Lepsza metoda (warstwowa) i równoległość sumują się: pierwsza zmniejsza potrzebne N, druga skraca czas dla danego N.
- Przy małym N MPI jest dużo szybsze od OpenMP (N = 10 tys.: 4,17 µs wobec 1,89 ms), bo nie ma stałego narzutu budzenia wątków. Czas MPI nie obejmuje jednak startu procesów (mpirun), który trwa ok. 0,2–0,4 s, więc przy jednorazowym małym zadaniu MPI i tak byłoby wolniejsze.

### 5. Porównanie wszystkich wersji

**Pytanie:** Ile dają poszczególne wersje (OpenMP, MPI, GPU) w porównaniu z jednym rdzeniem CPU przy tej samej liczbie punktów?

**Jak czytać:**

- Pasek = czas obliczeń; skala jest logarytmiczna, bo różnice sięgają ponad 100×.
- Liczba z prawej: ile razy szybciej niż 1 rdzeń CPU tej samej metody.
- GPU double liczy z tą samą precyzją co CPU. GPU float jest szybszy, ale liczy na liczbach o mniejszej precyzji.

#### sin(x) na przedziale [0, π]

![Porównanie wszystkich wersji](05_porownanie_wersji_sin.png)

**Co widać:**

- Metoda klasyczna – 1 rdzeń CPU: 132 ms; OpenMP, 24 wątków: 10,1 ms (13×); MPI, 24 procesów: 8,28 ms (16×); GPU (double): 1,11 ms (119×); GPU (float, mniej cyfr): 209 µs (631×).
- Metoda warstwowa – 1 rdzeń CPU: 79,2 ms; OpenMP, 24 wątków: 8,59 ms (9,2×); MPI, 24 procesów: 7,05 ms (11×); GPU (double): 1,15 ms (69×); GPU (float, mniej cyfr): 215 µs (367×).

#### 3(x−1)² + 4 na przedziale [0, 2]

![Porównanie wszystkich wersji](05_porownanie_wersji_poly.png)

**Co widać:**

- Metoda klasyczna – 1 rdzeń CPU: 23,2 ms; OpenMP, 8 wątków: 3,86 ms (6,0×); MPI, 24 procesów: 2,14 ms (11×); GPU (double): 426 µs (54×); GPU (float, mniej cyfr): 210 µs (110×).
- Metoda warstwowa – 1 rdzeń CPU: 23,1 ms; OpenMP, 8 wątków: 3,89 ms (5,9×); MPI, 24 procesów: 2,1 ms (11×); GPU (double): 436 µs (53×); GPU (float, mniej cyfr): 215 µs (107×).

### 6. Na co idzie czas obliczeń?

**Pytanie:** Co jest droższe: losowanie punktów czy liczenie wartości funkcji?

**Jak czytać:**

- Każdy pasek to 100% czasu jednej wersji.
- Turkusowe = generator liczb losowych, piaskowe = liczenie f(x).
- Czas f(x) jest różnicą dwóch pomiarów (pełny przebieg minus przebieg, który tylko losuje), więc to przybliżenie.

#### sin(x) na przedziale [0, π]

![Na co idzie czas obliczeń?](06_na_co_idzie_czas_sin.png)

**Co widać:**

- CPU 1 rdzeń, klasyczne (N = 10 mln): losowanie 18%, f(x) 82% (łącznie 132 ms).
- CPU 1 rdzeń, warstwowe (N = 10 mln): losowanie 28%, f(x) 72% (łącznie 79,2 ms).
- GPU double, klasyczne (N = 1 mld): losowanie 22%, f(x) 78% (łącznie 111 ms).
- GPU float, klasyczne (N = 1 mld): losowanie 100%, f(x) 0% (łącznie 20 ms) – czas f(x) mieści się w niedokładności pomiaru.

#### 3(x−1)² + 4 na przedziale [0, 2]

![Na co idzie czas obliczeń?](06_na_co_idzie_czas_poly.png)

**Co widać:**

- CPU 1 rdzeń, klasyczne (N = 10 mln): losowanie 95%, f(x) 5% (łącznie 23,2 ms).
- CPU 1 rdzeń, warstwowe (N = 10 mln): losowanie 97%, f(x) 3% (łącznie 23,1 ms).
- GPU double, klasyczne (N = 1 mld): losowanie 60%, f(x) 40% (łącznie 41,5 ms).
- GPU float, klasyczne (N = 1 mld): losowanie 100%, f(x) 0% (łącznie 20 ms) – czas f(x) mieści się w niedokładności pomiaru.

### 7. GPU potrzebuje dużo pracy, żeby się rozpędzić

**Pytanie:** Od jakiej wielkości zadania opłaca się karta graficzna?

**Jak czytać:**

- Przepustowość = ile punktów na sekundę; wyżej = lepiej.
- Rosnąca linia: sprzęt ma jeszcze wolne zasoby. Płaska: sprzęt jest w pełni zajęty.
- GPU ma tysiące prostych rdzeni, więc potrzebuje dużo większego N niż CPU, żeby wszystkie miały pracę.

#### sin(x) na przedziale [0, π]

![GPU potrzebuje dużo pracy, żeby się rozpędzić](07_gpu_a_wielkosc_zadania_sin.png)

**Co widać:**

- GPU (float): 80% swojego maksimum osiąga przy N = 10 mln, maksimum to ok. 50,3 mld punktów/s.
- GPU (double): 80% swojego maksimum osiąga przy N = 1 mln, maksimum to ok. 9,03 mld punktów/s.
- CPU, OpenMP 24 wątków: 80% swojego maksimum osiąga przy N = 10 mln, maksimum to ok. 995 mln punktów/s.
- CPU, MPI 24 procesów: 80% swojego maksimum osiąga przy N = 1 mln, maksimum to ok. 1,21 mld punktów/s.
- CPU, 1 rdzeń: 80% swojego maksimum osiąga przy N = 10 tys., maksimum to ok. 76,6 mln punktów/s.

#### 3(x−1)² + 4 na przedziale [0, 2]

![GPU potrzebuje dużo pracy, żeby się rozpędzić](07_gpu_a_wielkosc_zadania_poly.png)

**Co widać:**

- GPU (float): 80% swojego maksimum osiąga przy N = 10 mln, maksimum to ok. 50,4 mld punktów/s.
- GPU (double): 80% swojego maksimum osiąga przy N = 10 mln, maksimum to ok. 24,2 mld punktów/s.
- CPU, OpenMP 24 wątków: 80% swojego maksimum osiąga przy N = 10 mln, maksimum to ok. 2,25 mld punktów/s.
- CPU, MPI 24 procesów: 80% swojego maksimum osiąga przy N = 1 mln, maksimum to ok. 4,68 mld punktów/s.
- CPU, 1 rdzeń: 80% swojego maksimum osiąga przy N = 10 tys., maksimum to ok. 447 mln punktów/s.

### 8. Czy ustawienie GPU (rozmiar bloku) ma znaczenie?

**Pytanie:** Jak liczba wątków w bloku GPU wpływa na czas obliczeń?

**Jak czytać:**

- Wartość 1,0 = najlepszy rozmiar bloku dla danej wersji; 1,5 = o połowę wolniej.
- Płaska linia oznacza, że rozmiar bloku nie ma znaczenia.
- W metodzie warstwowej każda warstwa ma osobne bloki, więc przy dużych blokach może być ich mniej niż multiprocesorów karty i część karty stoi.

#### sin(x) na przedziale [0, π]

![Czy ustawienie GPU (rozmiar bloku) ma znaczenie?](08_gpu_rozmiar_bloku_sin.png)

**Co widać:**

- Klasyczne, double: rozmiar bloku praktycznie bez znaczenia (różnica poniżej 5%, czas ok. 110 ms).
- Klasyczne, float: rozmiar bloku praktycznie bez znaczenia (różnica poniżej 5%, czas ok. 19,9 ms).
- Warstwowe, double: najlepszy blok 32 (111 ms), najgorszy 1024 (1,2× wolniej).
- Warstwowe, float: najlepszy blok 64 (20,1 ms), najgorszy 1024 (1,2× wolniej).

#### 3(x−1)² + 4 na przedziale [0, 2]

![Czy ustawienie GPU (rozmiar bloku) ma znaczenie?](08_gpu_rozmiar_bloku_poly.png)

**Co widać:**

- Klasyczne, double: rozmiar bloku praktycznie bez znaczenia (różnica poniżej 5%, czas ok. 41,3 ms).
- Klasyczne, float: rozmiar bloku praktycznie bez znaczenia (różnica poniżej 5%, czas ok. 19,9 ms).
- Warstwowe, double: najlepszy blok 32 (41,6 ms), najgorszy 1024 (1,2× wolniej).
- Warstwowe, float: najlepszy blok 64 (20,1 ms), najgorszy 1024 (1,2× wolniej).
