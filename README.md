# Adaptacyjne sterowanie sygnalizacją świetlną – Plac Grunwaldzki (Wrocław)

Projekt z przedmiotu Systemy Inteligentne (PWr). Agent Uczenia ze Wzmocnieniem **Double DQN**, napisany
od zera w PyTorch, steruje w czasie rzeczywistym główną sygnalizacją świetlną na Placu Grunwaldzkim
(promień 750 m wokół `51.1116, 17.0602`) w symulatorze **Eclipse SUMO** przez interfejs **TraCI**.

Projekt ma dwie części: **jeden agent** na głównym skrzyżowaniu oraz **zespół 11 agentów**, z których każdy steruje
innym skrzyżowaniem w wycinku mapy (rozdział „Wiele agentów”).

> **In English:** a Double DQN agent written from scratch in PyTorch controls traffic lights at Plac Grunwaldzki in
> Wrocław, Poland, in the Eclipse SUMO simulator. It covers one controlled junction and a team of 11 agents controlling
> the whole area, compared with fixed-time programs, a Webster-tuned program and a hand-written heuristic. The full
> report (in Polish) is in `raport/raport.pdf`.

## Ograniczenia projektu
- Mapa przetwarzana wyłącznie lokalnie z `data/dolnoslaskie-261115.osm.pbf` (bez Overpass API i internetu).
- Brak bibliotek RL wysokiego poziomu (SB3, Ray, Tianshou) – Double DQN, sieć docelowa i bufor doświadczeń w czystym PyTorch.
- Dokumentacja, komentarze i logi w języku polskim.

## Architektura plików
| Plik | Rola |
|---|---|
| `config.py` | ścieżki, parametry SUMO, scenariusze ruchu, `Params` (wagi nagrody i hiperparametry DQN) |
| `prepare_map.py` | wycięcie 750 m z `.osm.pbf` (pyosmium), `netconvert`, wybór głównego `tls_id` |
| `plot_map.py` | podgląd wyciętej mapy (`results/map_preview.png`) |
| `traffic_generator.py` | pliki tras przez `randomTrips.py` z wagami ulic, pula scenariuszy, program dostrojony do ruchu |
| `environment.py` | `gymnasium.Env` (`TrafficLightEnv`): stan, akcje, nagroda, metryki; `libsumo` bez GUI, TraCI z GUI |
| `agent.py` | `QNetwork`, `ReplayBuffer`, `DQNAgent` (Double DQN z uśrednianiem wag), `NetworkAgents` (zespół) |
| `train.py` | jeden trening, wybór najlepszego modelu na scenariuszach walidacyjnych |
| `tune.py` | automatyczne szukanie wag nagrody i hiperparametrów (wiele agentów, trzy rundy) |
| `evaluate.py` | porównanie polityk na nowych scenariuszach, tabela, wykresy, podgląd w GUI |
| `network_env.py` | środowisko wieloagentowe: 11 sterowanych skrzyżowań, stan, koszty, heurystyka |
| `train_network.py` | trening zespołów agentów (niezależni i widzący sąsiadów, kilka ziaren) |
| `evaluate_network.py` | porównanie metod dla całej sieci, wykres, podgląd w GUI |
| `progress.py` | postęp długich obliczeń: co 10% godzina, procent i szacowany czas do końca |
| `raport/` | raport z dotychczasowych prac (`raport.tex`, `raport.pdf`), jego dane i skrypt `przygotuj.py` budujący tabele i wykresy |
| `archiwum/v1_nagroda_liniowa/` | pierwsza wersja: kod, model i wyniki (punkt odniesienia „Stary RL”) |
| `archiwum/v2_jeden_agent/` | stan projektu sprzed poprawki mapy i wersji wieloagentowej |
| `archiwum/v3_rowny_ruch/` | modele i wyniki na starym ruchu (tyle samo aut z każdej ulicy) |

## Ruch
`randomTrips.py` losuje wjazd i wyjazd każdego auta wśród ulic na brzegu mapy. Szansa wylosowania ulicy to waga jej klasy
razy liczba pasów (`STREET_WEIGHTS`, `SIDE_STREET_WEIGHT` w `config.py`):

| Klasa ulicy | Waga klasy | Wjazd przy `period=1.0` |
|---|---|---|
| główna (`secondary`) | 1 | 420–630 aut/h (dwa pasy) |
| zbiorcza (`tertiary`) | 0,4 | 220–315 aut/h |
| osiedlowa i pozostałe | 0,05 | ok. 15 aut/h |

Wagi są założeniem, a nie pomiarem: miasto nie publikuje liczby aut na godzinę dla tych ulic. Wcześniej prawie każda ulica dawała
ok. 110 aut/h, a co dziesiąte auto startowało w środku mapy. Parametr `period` mówi, co ile sekund pojawia się nowe auto. Przy 1.0
jednopasmowa ulica z zachodu dostaje ponad 1000 aut/h, a przepuszcza ok. 650, więc korkuje się przy każdym sterowaniu.
Dlatego najtrudniejszym poziomem w testach jest 1.2.

## Opis formalny (MDP)

Niech $W$ oznacza zbiór ulic wlotowych głównego skrzyżowania, $L$ ich pasy, $O$ odcinki wylotowe, a $P$ zbiór faz
zielonych (unikalne stany z programu SUMO zawierające `G/g` i niezawierające `y`).

**Strefa.** Agent widzi auta do 150 m przed linią zatrzymania, także na odcinkach poprzedzających krótkie wloty
(dwa z nich mają tylko 9 i 14 m). Wlot, do którego jedzie auto, wynika z jego trasy, co odpowiada kamerom z
rozpoznawaniem kierunku albo łączności pojazd–infrastruktura.

**Stan** (79 liczb w $[0,1]$): dla każdego pasa $l\in L$ zapełnienie autami stojącymi i wszystkimi; dla każdego wlotu
$w\in W$ liczba aut stojących i jadących, najdłuższy czas czekania i łączny koszt aut; zapełnienie każdego odcinka
wylotowego $o\in O$; aktualna faza (one-hot) i czas jej trwania.

**Akcja** $a_t\in\{0,\dots,|P|-1\}$ – wybór fazy zielonej. Utrzymanie fazy trwa 5 s. Zmiana trwa 13 s: 3 s żółtego i
10 s minimalnego zielonego, więc agent nigdy nie jest pytany o decyzję, której nie wolno wykonać.

**Reguła bezpieczeństwa** (poza uczeniem, jak w prawdziwych sterownikach): jeśli na wlocie auta stoją bez zielonego
ponad 90 s (`MAX_RED_S`), następną fazą jest ta, która obsługuje ten wlot. Tę samą regułę ma heurystyka.

**Nagroda.** Auto $i$ stojące dotąd łącznie $w_i$ sekund kosztuje w każdej sekundzie
$$c_i = 1+\Big(\tfrac{\min(w_i,\,150)}{T}\Big)^{p}$$
a nagroda za krok trwający $\Delta t$ sekund to
$$r_t=-\frac{\kappa}{5}\sum_{\tau=t+1}^{t+\Delta t}\;\sum_{i\in\text{strefa}(\tau)}c_i(\tau)\;-\;w_s\cdot\mathbb{1}[\text{zmiana fazy}]$$
Składnik $1$ liczy auta (korek), a drugi rośnie szybciej niż liniowo, więc jedno auto czekające bardzo długo waży
więcej niż wiele aut czekających krótko. Dla znalezionych wag ($T=10$, $p=2$) jedno auto czekające 120 s kosztuje
145, czyli tyle co 116 aut czekających po 5 s. Samymi wagami nagrody liniowej nie da się tego uzyskać. Skala $\kappa$
jest wyznaczana automatycznie tak, żeby program stałoczasowy SUMO miał średnio koszt ok. $1$ na 5 s.

**Double DQN.** Cel uczenia $y=r+\gamma^{\Delta t/5}\,Q_{\theta^-}\big(s',\arg\max_{a'}Q_\theta(s',a')\big)$ (dyskonto
zależy od długości kroku), strata Hubera, Adam, sieć docelowa kopiowana co `TARGET_UPDATE_FREQ` kroków,
polityka $\varepsilon$-greedy. W walidacji i ewaluacji steruje sieć o wagach uśrednionych z ostatnich ok. 5 epizodów.

Sygnalizacje peryferyjne (11 pozostałych w wycinku) pracują na domyślnych programach SUMO.

## Jak wybierane są wagi i model

**Ocena J** to średni stosunek czterech metryk do programu stałoczasowego SUMO na tym samym ruchu: średniego czasu
czekania, 95. percentyla, najdłuższego czekania i straty czasu w całej sieci. 1 = tak samo jak SUMO, mniej = lepiej.
Agentów z różnymi wagami nie wolno porównywać nagrodą, bo jej skala zależy od wag.

1. **Runda 1:** 48 konfiguracji, po 60 epizodów na tym samym ruchu.
2. **Runda 2:** 8 najlepszych uczy się dalej, do 150 epizodów.
3. **Runda 3:** 3 najlepsze trenują od zera po 200 epizodów na 5 ziarnach. Wygrywa najlepsza średnia z ziaren.

Trening, walidacja i test używają rozłącznych ziaren ruchu. Walidacja (6 scenariuszy) pomija najgorszy z nich, bo
pojedynczy zator zdarza się każdej polityce. W teście końcowym nic nie jest pomijane.

Obliczenia idą na procesorze: ok. 90% czasu zajmowała symulacja SUMO, której nie da się przenieść na GPU. Przyspieszenie
dają `libsumo` (ok. 4 razy szybsze od TraCI, identyczne wyniki) i równoległe treningi.

## Instalacja i uruchomienie (PowerShell)
```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```
Potrzebny jest tylko Python 3.12 (64-bit). SUMO instaluje się razem z resztą przez pip (`eclipse-sumo`), bez Dockera
i bez osobnego instalatora. W poleceniach poniżej `python` to `.\venv\Scripts\python.exe`.

```powershell
python prepare_map.py                      # 1. wycięcie mapy, net.xml, wybór głównego tls_id
python tune.py                             # 2. szukanie wag (ok. 2 h, po przerwaniu wznawia się tym samym poleceniem)
python train.py --episodes 200             # opcjonalnie: pojedynczy trening na znalezionych wagach
python evaluate.py                         # 3. porównanie wszystkich polityk: tabela i wykres
python evaluate.py --compare-gui           # 4. losowy i nowy RL obok siebie w sumo-gui
python evaluate.py --compare-gui rl_v1 rl  #    dowolna para: random, baseline, heuristic, rl_v1, rl
python evaluate.py --gui --policy rl       #    jedna polityka

python train_network.py                    # 5. trening zespołów agentów (ok. 2 h)
python evaluate_network.py                 # 6. porównanie metod dla całej sieci: tabela i wykres
python evaluate_network.py --compare-gui baseline independent --period 1.5   # 7. dwa okna obok siebie
```
W `evaluate_network.py` dostępne są polityki: random, baseline, tuned, single, heuristic,
independent, cooperative.
Długie obliczenia co 10% wypisują godzinę, procent i szacowany czas do końca. Trening sieci pomija zespoły, które mają
już wynik w `results/strojenie_sieci/`, więc trening od zera wymaga usunięcia tego katalogu.
Po zmianie wag ulic ruch i treningi zespołów powstają od nowa automatycznie.

`train.py` nadpisuje `models/best_model.pt`. Nowe szukanie od zera wymaga usunięcia `results/strojenie/`.

## Instrukcja odpalania wizualizacji
Polecenia uruchamia się w PowerShellu, w katalogu projektu. Każde otwiera okno `sumo-gui`. Wszystkie modele jeżdżą na
tym samym ruchu z wagami ulic (etap 4).

**Jedno sterowane skrzyżowanie** (widok ustawiony na główne skrzyżowanie):
```powershell
# etap 1: jeden agent, kara liniowa
.\venv\Scripts\python.exe evaluate.py --gui --policy rl_v1
# etap 2: jeden agent, nowa kara
.\venv\Scripts\python.exe evaluate.py --gui --policy rl --model archiwum/v2_jeden_agent/models/best_model.pt
# etap 4: jeden agent uczony na ruchu z wagami ulic
.\venv\Scripts\python.exe evaluate.py --gui --policy rl
```

**11 sterowanych skrzyżowań** (widok całej mapy):
```powershell
# etap 3: agenci niezależni
.\venv\Scripts\python.exe evaluate_network.py --gui --policy independent --model archiwum/v3_rowny_ruch/models/siec_niezalezni.pt
# etap 3: agenci widzący sąsiadów
.\venv\Scripts\python.exe evaluate_network.py --gui --policy cooperative --model archiwum/v3_rowny_ruch/models/siec_wspolpraca.pt
# etap 4: agenci niezależni
.\venv\Scripts\python.exe evaluate_network.py --gui --policy independent
# etap 4: agenci widzący sąsiadów
.\venv\Scripts\python.exe evaluate_network.py --gui --policy cooperative
```

**Bez sieci neuronowej** (cała mapa):
```powershell
.\venv\Scripts\python.exe evaluate_network.py --gui --policy baseline    # domyślny program SUMO
.\venv\Scripts\python.exe evaluate_network.py --gui --policy tuned       # program dostrojony metodą Webstera
.\venv\Scripts\python.exe evaluate_network.py --gui --policy heuristic   # heurystyka
.\venv\Scripts\python.exe evaluate_network.py --gui --policy random      # losowe fazy
```

**Dwa okna obok siebie na tym samym ruchu** (pierwsza nazwa po lewej):
```powershell
.\venv\Scripts\python.exe evaluate.py --compare-gui rl_v1 rl                      # etap 1 i etap 4, jedno skrzyżowanie
.\venv\Scripts\python.exe evaluate_network.py --compare-gui baseline independent  # program SUMO i 11 agentów
```

Do każdego polecenia można dodać:
- `--period 2.5` (lekki ruch), `--period 1.5` (normalny, domyślny) albo `--period 1.2` (przeciążenie),
- `--delay 20` (szybciej) albo `--delay 200` (wolniej), domyślnie 50 ms na sekundę symulacji.

Średnie i najdłuższe czekanie wypisuje się w PowerShellu po końcu symulacji. Zamknięcie okna wcześniej przerywa ją
z komunikatem błędu i bez wyniku. `evaluate.py` liczy czekanie przed głównym skrzyżowaniem, a `evaluate_network.py` w czasie
całej podróży, więc tych liczb nie należy porównywać ze sobą.

## Pliki wynikowe
- `models/best_model.pt`, `models/best_params.json` – najlepszy agent i jego wagi nagrody,
- `results/training_log.csv`, `results/training_curve.png` – przebieg jego uczenia,
- `results/tuning.png`, `results/strojenie/wyniki.csv` – wynik szukania: wpływ każdego parametru na ocenę J,
- `results/evaluation.csv`, `results/evaluation_comparison.png` – porównanie polityk na scenariuszach testowych,
- `models/siec_niezalezni.pt`, `models/siec_wspolpraca.pt` – najlepsze zespoły agentów,
- `results/siec_porownanie.csv`, `results/siec_porownanie.png`, `results/siec_uczenie.png` – wyniki dla całej sieci.

## Wyniki: jeden agent na głównym skrzyżowaniu
Test: 10 scenariuszy na każdy poziom ruchu, na ziarnach nieużywanych w treningu, w szukaniu wag ani przy doborze
reguły bezpieczeństwa. Czasy dotyczą aut przed głównym skrzyżowaniem i są średnimi ze scenariuszy.

| Polityka | Śr. czekanie | Najdłuższe czekanie | Średnia kolejka | Strata czasu w całej sieci | J |
|---|---|---|---|---|---|
| **Normalny ruch (auto co 1,5 s)** | | | | | |
| Losowy | 145 s | 859 s | 49,9 | 393 s | 1,55 |
| Program SUMO | 98 s | 480 s | 35,1 | 290 s | 1,00 |
| Stary RL (v1, trenowany na starym ruchu) | 70 s | 551 s | 23,9 | 315 s | 1,06 |
| Heurystyka | 61 s | 250 s | 26,1 | 145 s | 0,53 |
| **Nowy RL** | 41 s | 193 s | 17,9 | 126 s | 0,41 |
| **Lekki ruch (auto co 2,5 s)** | | | | | |
| Losowy | 108 s | 575 s | 26,6 | 211 s | 1,77 |
| Program SUMO | 67 s | 322 s | 17,4 | 124 s | 1,00 |
| Stary RL (v1, trenowany na starym ruchu) | 32 s | 188 s | 8,3 | 96 s | 0,60 |
| Heurystyka | 25 s | 100 s | 6,6 | 90 s | 0,45 |
| **Nowy RL** | 24 s | 115 s | 6,3 | 87 s | 0,46 |
| **Przeciążenie (auto co 1,2 s)** | | | | | |
| Losowy | 199 s | 1115 s | 74,7 | 515 s | 1,38 |
| Program SUMO | 145 s | 875 s | 58,2 | 421 s | 1,00 |
| Stary RL (v1, trenowany na starym ruchu) | 84 s | 663 s | 32,5 | 388 s | 0,86 |
| Heurystyka | 98 s | 371 s | 45,9 | 305 s | 0,60 |
| **Nowy RL** | 77 s | 417 s | 36,1 | 298 s | 0,57 |

![Porównanie polityk](results/evaluation_comparison.png)

Kolejne uruchomienie może dać minimalnie inne liczby (w jednej z wcześniejszych powtórek zmieniło się 8 ze 150
przebiegów, w tym jeden z programem SUMO), bo sama symulacja nie jest w pełni powtarzalna.

**Wnioski**
- **Normalny ruch:** średnie czekanie krótsze niż przy programie SUMO o 58%, a najdłuższe o 60%. Wobec heurystyki o 32% i 23%.
- **Lekki ruch:** RL i heurystyka praktycznie remisują.
- **Przeciążenie:** średnie czekanie o 21% krótsze niż w heurystyce, ale najdłuższe o 12% dłuższe.
- **Cała sieć:** strata czasu na auto przy normalnym ruchu spada z 290 s do 126 s, choć agent steruje jedną z 12 sygnalizacji.
  Główne ulice spotykają się na tym skrzyżowaniu.

**Skąd reguła bezpieczeństwa.** W pierwszym teście (ziarna 9001–9005) przy przeciążeniu sam agent utknął raz na jednej
fazie na 38 minut i wypadł gorzej niż sterowanie losowe (J 2,04 wobec 1,70). Regułę i limit 90 s dobrano na ziarnach
7101–7108. Wszystkie te liczby dotyczą starego ruchu, a tabela powyżej pochodzi z nowego ruchu i nowych ziaren.

**Znalezione wagi** (dobrane na starym ruchu, na nowym agent był tylko trenowany od zera): $T=10$ s, $p=2$, $w_s=0{,}3$, LR $=0{,}001$, $\gamma=0{,}95$, sieć 256×256. Pięć treningów tej
konfiguracji od zera dało prawie identyczną ocenę walidacyjną (0,655–0,657), ale różnice między trzema finalistami
też są małe (0,656–0,661). Najwyraźniejszy jest wpływ wykładnika kary: kara liniowa ($p=1$) dała medianę J 0,751, a
$p=2$ i $p=3$ odpowiednio 0,713 i 0,703.

![Szukanie wag](results/tuning.png)

## Wiele agentów: sterowanie całą siecią

**Diagnoza (stary ruch).** Przy dużym ruchu korek zaczynał się zawsze w tym samym miejscu: w ciągu ulic na północy, prowadzącym do
skrzyżowania w północno-zachodnim rogu mapy. Dojeżdża tam ok. 500 aut/h, a program SUMO daje temu wlotowi 12 s zielonego na 90 s,
co przepuszcza ok. 480 aut/h. Kolejka rośnie i cofa się przez kolejne skrzyżowania, także te bez świateł.

**Poprawka mapy.** Na dwóch odcinkach krótszych od auta (jeden miał 20 cm) każdy pas prowadził gdzie indziej, więc auta
na złych pasach blokowały się nawzajem na stałe. Działo się to w ok. 3% przebiegów, przy każdym sterowaniu. Naprawia to
`prepare_map.fix_lane_traps`. Wszystkie treningi i tabele końcowe w tym pliku pochodzą z poprawionej mapy.

**Model.** Steruje 11 z 12 sygnalizacji (ostatnia ma tylko jedną fazę). Każde skrzyżowanie ma własną sieć Double DQN
(2×128 neuronów) i własną pamięć. Nagroda ma tę samą postać co dla jednego agenta ($T=10$, $p=2$, $w_s=0{,}1$) i dotyczy
tylko jego skrzyżowania. Decyzje zapadają w różnych chwilach, a dyskonto zależy od długości kroku. Porównane są dwie wersje:
- **niezależni**: agent widzi auta, czasy czekania i koszt na każdej relacji swojego skrzyżowania, wyloty i fazę,
- **widzący sąsiadów**: dodatkowo auta nadjeżdżające z dalszej odległości oraz fazy, kolejki i koszty sąsiadów.

Dzielenie się karą za korki sąsiadów (5–100% ich kosztu w nagrodzie) zawsze pogarszało wynik, więc nie jest używane. Wariant 10%
sprawdzono ponownie na nowym ruchu (wynik niżej). Najlepszy model wybierany jest oceną J liczoną względem heurystyki.

**Heurystyka** daje zielone fazie obsługującej auta o największym koszcie, o ile mają dokąd wyjechać. Heurystyka i agenci mają
tę samą regułę bezpieczeństwa (90 s).

**Program dostrojony** to program stałoczasowy z długościami zielonego wyliczonymi metodą Webstera (`tlsCycleAdaptation.py`) z ruchu
o tym samym natężeniu, ale innym ziarnie. Domyślny program SUMO nie wie, które ulice są główne, więc sam byłby zbyt łatwym rywalem.

### Wyniki dla całej sieci
10 scenariuszy na poziom ruchu, ziarna 9301–9310, nieużywane wcześniej. Metryki dotyczą całej podróży każdego auta.

| Metoda | Śr. czekanie | Najdłuższe czekanie | Zatrzymania na auto | J |
|---|---|---|---|---|
| **Normalny ruch (auto co 1,5 s)** | | | | |
| Losowe | 347 s | 1803 s | 7,6 | 1,23 |
| Program SUMO | 251 s | 1951 s | 5,3 | 1,00 |
| Program dostrojony | 162 s | 1501 s | 4,4 | 0,71 |
| Jeden agent RL | 88 s | 407 s | 3,2 | 0,29 |
| Heurystyka | 51 s | 246 s | 2,2 | 0,18 |
| Agenci niezależni | 48 s | 201 s | 2,1 | 0,16 |
| Agenci widzący sąsiadów | 48 s | 217 s | 2,1 | 0,17 |
| **Lekki ruch (auto co 2,5 s)** | | | | |
| Losowe | 168 s | 841 s | 4,5 | 2,02 |
| Program SUMO | 91 s | 418 s | 3,0 | 1,00 |
| Program dostrojony | 55 s | 375 s | 2,8 | 0,72 |
| Jeden agent RL | 58 s | 194 s | 2,5 | 0,59 |
| Heurystyka | 26 s | 138 s | 1,4 | 0,33 |
| Agenci niezależni | 34 s | 150 s | 1,6 | 0,40 |
| Agenci widzący sąsiadów | 31 s | 140 s | 1,5 | 0,36 |
| **Przeciążenie (auto co 1,2 s)** | | | | |
| Losowe | 477 s | 2187 s | 8,8 | 1,17 |
| Program SUMO | 374 s | 2202 s | 6,2 | 1,00 |
| Program dostrojony | 274 s | 1836 s | 5,5 | 0,80 |
| Jeden agent RL | 231 s | 1359 s | 5,5 | 0,63 |
| Heurystyka | 157 s | 1314 s | 5,1 | 0,47 |
| Agenci niezależni | 137 s | 873 s | 4,3 | 0,38 |
| Agenci widzący sąsiadów | 160 s | 1153 s | 4,5 | 0,46 |

![Porównanie metod dla całej sieci](results/siec_porownanie.png)

W tabeli są zespoły wybrane na walidacji. Żeby ocenić metodę, a nie jeden trening, na tych samych scenariuszach sprawdzono
wszystkie zespoły (średnie / najdłuższe czekanie):

| Metoda | Normalny ruch | Lekki ruch | Przeciążenie |
|---|---|---|---|
| Heurystyka | 51 / 246 s | 26 / 138 s | 157 / 1314 s |
| Niezależni (średnia z 4 treningów) | 47 / 203 s | 33 / 143 s | 148 / 1015 s |
| Widzący sąsiadów (średnia z 4 treningów) | 49 / 225 s | 32 / 141 s | 157 / 1116 s |
| Widzący sąsiadów ze wspólną karą 10% (średnia z 2) | 52 / 222 s | 36 / 166 s | 174 / 1292 s |
| Niezależni ze starego ruchu, bez douczania (1 zespół) | 45 / 235 s | 29 / 134 s | 141 / 916 s |
| Widzący sąsiadów ze starego ruchu, bez douczania (1 zespół) | 52 / 244 s | 29 / 138 s | 192 / 1190 s |

**Wnioski**
- **Sterowanie reagujące na auta wygrywa z każdym programem stałoczasowym**, także dostrojonym: przy normalnym ruchu ok. 48 s
  wobec 162 s.
- **Agenci niezależni są nieco lepsi od heurystyki przy większym ruchu.** Średnie czekanie jest krótsze o 7% przy normalnym ruchu
  i o 5% przy przeciążeniu, a najdłuższe o 17% i 23%.
- **Przy lekkim ruchu heurystyka jest lepsza**: 26 s wobec 33 s, w 10 z 10 scenariuszy.
- **Widzenie sąsiadów nie pomogło, a wspólna kara szkodzi.** Nie widać też śladu zielonej fali: liczba zatrzymań jest
  prawie taka sama jak u agentów niezależnych.
- **Agenci wytrenowani na starym ruchu: wynik niejednoznaczny.** Zespół niezależny radzi sobie na nowym ruchu bez douczania mniej
  więcej tak dobrze jak nowe. Zespół widzący sąsiadów przy przeciążeniu wypada gorzej od heurystyki (192 s wobec 157 s). To po
  jednym zespole, więc nie można z tego wnioskować o odporności całej metody na zmianę ruchu.

**Ograniczenia.** Wagi ulic są założeniem. Każde auto jedzie najkrótszą czasowo trasą i nie omija korków. Nie ma tramwajów ani
pieszych. Programy SUMO wygenerował `netconvert`, nie są to programy używane we Wrocławiu, więc zyski wobec nich nie przenoszą
się wprost na prawdziwe skrzyżowania.

## Licencja i źródła danych
- Kod: licencja MIT (plik `LICENSE`).
- Mapa: dane © OpenStreetMap contributors, licencja [ODbL 1.0](https://opendatacommons.org/licenses/odbl/). Wycinek pochodzi
  z pliku `dolnoslaskie-261115.osm.pbf` (wersja z 15.11.2026). Pliku nie ma w repozytorium, bo ma 174 MB, a jest potrzebny
  tylko do ponownego wycięcia mapy (`prepare_map.py`).
