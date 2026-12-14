# Adaptacyjne sterowanie sygnalizacją świetlną – Plac Grunwaldzki (Wrocław)

Projekt z przedmiotu Systemy Inteligentne (PWr). Agent Uczenia ze Wzmocnieniem **Double DQN**, napisany
od zera w PyTorch, steruje w czasie rzeczywistym główną sygnalizacją świetlną na Placu Grunwaldzkim
(promień 750 m wokół `51.1116, 17.0602`) w symulatorze **Eclipse SUMO** przez interfejs **TraCI**.

Projekt ma dwie części: **jeden agent** na głównym skrzyżowaniu oraz **zespół 11 agentów**, z których każdy steruje
innym skrzyżowaniem w wycinku mapy (rozdział „Wiele agentów”).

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
| `traffic_generator.py` | pliki tras przez `randomTrips.py` oraz pula wspólnych scenariuszy ruchu |
| `environment.py` | `gymnasium.Env` (`TrafficLightEnv`): stan, akcje, nagroda, metryki; `libsumo` bez GUI, TraCI z GUI |
| `agent.py` | `QNetwork`, `ReplayBuffer`, `DQNAgent` (Double DQN z uśrednianiem wag), `NetworkAgents` (zespół) |
| `train.py` | jeden trening, wybór najlepszego modelu na scenariuszach walidacyjnych |
| `tune.py` | automatyczne szukanie wag nagrody i hiperparametrów (wiele agentów, trzy rundy) |
| `evaluate.py` | porównanie polityk na nowych scenariuszach, tabela, wykresy, podgląd w GUI |
| `network_env.py` | środowisko wieloagentowe: 11 sterowanych skrzyżowań, stan, koszty, heurystyka |
| `train_network.py` | trening zespołów agentów (niezależni i widzący sąsiadów, kilka ziaren) |
| `evaluate_network.py` | porównanie metod dla całej sieci, wykres, podgląd w GUI |
| `progress.py` | postęp długich obliczeń: co 10% godzina, procent i szacowany czas do końca |
| `archiwum/v1_nagroda_liniowa/` | pierwsza wersja: kod, model i wyniki (punkt odniesienia „Stary RL”) |
| `archiwum/v2_jeden_agent/` | stan projektu sprzed poprawki mapy i wersji wieloagentowej |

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
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Wymagany jest zainstalowany SUMO (skrypty same wykrywają katalog, nawet gdy `SUMO_HOME` jest błędne). Wersje `libsumo`
i zainstalowanego SUMO powinny być takie same.

```powershell
python prepare_map.py                      # 1. wycięcie mapy, net.xml, wybór głównego tls_id
python tune.py                             # 2. szukanie wag (ok. 2 h, po przerwaniu wznawia się tym samym poleceniem)
python train.py --episodes 200             # opcjonalnie: pojedynczy trening na znalezionych wagach
python evaluate.py                         # 3. porównanie wszystkich polityk: tabela i wykres
python evaluate.py --compare-gui           # 4. losowy i nowy RL obok siebie w sumo-gui
python evaluate.py --compare-gui rl_v1 rl  #    dowolna para: random, baseline, heuristic, rl_v1, rl
python evaluate.py --gui --policy rl       #    jedna polityka

python train_network.py                    # 5. trening zespołów agentów (ok. 1 h 40 min)
python evaluate_network.py                 # 6. porównanie metod dla całej sieci: tabela i wykres
python evaluate_network.py --compare-gui baseline independent --period 1.0   # 7. dwa okna obok siebie
```
W `evaluate_network.py` dostępne są polityki: random, baseline, single, heuristic, independent, cooperative.
Długie obliczenia co 10% wypisują godzinę, procent i szacowany czas do końca. Trening sieci pomija zespoły, które mają
już wynik w `results/strojenie_sieci/`, więc trening od zera wymaga usunięcia tego katalogu.

`train.py` nadpisuje `models/best_model.pt`. Nowe szukanie od zera wymaga usunięcia `results/strojenie/`.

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
| Losowy | 82,1 s | 515 s | 26,7 | 160 s | 2,25 |
| Program SUMO | 43,0 s | 155 s | 14,0 | 127 s | 1,00 |
| Stary RL (v1) | 30,4 s | 170 s | 9,9 | 120 s | 0,90 |
| Heurystyka | 28,7 s | 134 s | 9,3 | 124 s | 0,80 |
| **Nowy RL** | 23,7 s | 97 s | 7,7 | 119 s | 0,68 |
| **Lekki ruch (auto co 2,5 s)** | | | | | |
| Losowy | 57,0 s | 358 s | 11,2 | 98 s | 1,84 |
| Program SUMO | 38,1 s | 128 s | 7,4 | 86 s | 1,00 |
| Stary RL (v1) | 26,2 s | 179 s | 5,1 | 80 s | 0,97 |
| Heurystyka | 19,5 s | 79 s | 3,8 | 78 s | 0,64 |
| **Nowy RL** | 18,3 s | 80 s | 3,6 | 76 s | 0,63 |
| **Przeciążenie (auto co 1,0 s)** | | | | | |
| Losowy | 217 s | 1607 s | 82,9 | 459 s | 1,34 |
| Program SUMO | 148 s | 1096 s | 61,2 | 397 s | 1,00 |
| Stary RL (v1) | 195 s | 1474 s | 74,4 | 459 s | 1,34 |
| Heurystyka | 150 s | 1102 s | 62,1 | 395 s | 1,01 |
| **Nowy RL** | 132 s | 1100 s | 53,9 | 379 s | 0,97 |

![Porównanie polityk](results/evaluation_comparison.png)

Kolejne uruchomienie może dać minimalnie inne liczby (przy powtórce zmieniło się 8 ze 150 przebiegów, w tym jeden z
programem SUMO, czyli bez żadnej decyzji agenta), bo sama symulacja nie jest w pełni powtarzalna.

**Wnioski**
- **Wobec sterowania losowego** (normalny ruch): średnie czekanie krótsze o 71%, najdłuższe o 81%. Nowy RL wygrywa we
  wszystkich 20 scenariuszach z normalnym i lekkim ruchem.
- **Wobec programu SUMO**: średnie czekanie krótsze o 45%, najdłuższe o 37%. Wobec starego RL: o 22% i 43%.
- **Wobec heurystyki** przewaga jest mniejsza: średnie czekanie krótsze o 17% przy normalnym ruchu (w 10 z 10
  scenariuszy, ale część tej różnicy to pojedyncze zatory heurystyki) i o 6% przy lekkim.
- **W całej sieci** zysk jest mały (7% wobec programu SUMO), bo agent steruje jedną z 12 sygnalizacji.
- **Przy przeciążeniu** nowy RL jest lepszy od losowego, ale tylko na poziomie programu SUMO: korki powstają wtedy
  na innych skrzyżowaniach. To był powód przejścia na wielu agentów.

**Skąd reguła bezpieczeństwa.** W pierwszym teście (ziarna 9001–9005) przy przeciążeniu sam agent utknął raz na jednej
fazie na 38 minut i wypadł gorzej niż sterowanie losowe (J 2,04 wobec 1,70). Regułę i limit 90 s dobrano na ziarnach
7101–7108, a tabela powyżej pochodzi z nowych ziaren. Przy normalnym ruchu reguła zmienia ok. 0,04% decyzji.

**Znalezione wagi:** $T=10$ s, $p=2$, $w_s=0{,}3$, LR $=0{,}001$, $\gamma=0{,}95$, sieć 256×256. Pięć treningów tej
konfiguracji od zera dało prawie identyczną ocenę walidacyjną (0,655–0,657), ale różnice między trzema finalistami
też są małe (0,656–0,661). Najwyraźniejszy jest wpływ wykładnika kary: kara liniowa ($p=1$) dała medianę J 0,751, a
$p=2$ i $p=3$ odpowiednio 0,713 i 0,703.

![Szukanie wag](results/tuning.png)

## Wiele agentów: sterowanie całą siecią

**Diagnoza.** Przy dużym ruchu korek zaczynał się zawsze w tym samym miejscu: w ciągu ulic na północy, prowadzącym do
skrzyżowania w północno-zachodnim rogu mapy. Dojeżdża tam ok. 500 aut/h, a program SUMO daje temu wlotowi 12 s zielonego na 90 s,
co przepuszcza ok. 480 aut/h. Kolejka rośnie i cofa się przez kolejne skrzyżowania, także te bez świateł.

**Poprawka mapy.** Na dwóch odcinkach krótszych od auta (jeden miał 20 cm) każdy pas prowadził gdzie indziej, więc auta
na złych pasach blokowały się nawzajem na stałe. Działo się to w ok. 3% przebiegów, przy każdym sterowaniu. Naprawia to
`prepare_map.fix_lane_traps`. Obie tabele z wynikami końcowymi pochodzą z poprawionej mapy. Pojedynczy agent był trenowany
jeszcze na poprzedniej.

**Model.** Steruje 11 z 12 sygnalizacji (ostatnia ma tylko jedną fazę). Każde skrzyżowanie ma własną sieć Double DQN
(2×128 neuronów) i własną pamięć. Nagroda ma tę samą postać co dla jednego agenta ($T=10$, $p=2$, $w_s=0{,}1$) i dotyczy
tylko jego skrzyżowania. Decyzje zapadają w różnych chwilach, a dyskonto zależy od długości kroku. Porównane są dwie wersje:
- **niezależni**: agent widzi auta, czasy czekania i koszt na każdej relacji swojego skrzyżowania, wyloty i fazę,
- **widzący sąsiadów**: dodatkowo auta nadjeżdżające z dalszej odległości oraz fazy, kolejki i koszty sąsiadów.

Dzielenie się karą za korki sąsiadów (5%, 10%, 30% i 100% ich kosztu w nagrodzie) w pilotażu zawsze pogarszało wynik, więc nie
jest używane.

**Heurystyka** daje zielone fazie obsługującej auta o największym koszcie, o ile mają dokąd wyjechać. Heurystyka i agenci mają
tę samą regułę bezpieczeństwa (90 s).

### Wyniki dla całej sieci
10 scenariuszy na poziom ruchu, ziarna 9201–9210, nieużywane wcześniej. Metryki dotyczą całej podróży każdego auta.

| Metoda | Śr. czekanie | Najdłuższe czekanie | Zatrzymania na auto | J |
|---|---|---|---|---|
| **Normalny ruch (auto co 1,5 s)** | | | | |
| Losowe | 190 s | 1464 s | 5,3 | 2,18 |
| Program SUMO | 87 s | 757 s | 3,2 | 1,00 |
| Jeden agent RL | 86 s | 855 s | 3,3 | 1,05 |
| Heurystyka | 29 s | 202 s | 1,6 | 0,34 |
| Agenci niezależni | 28 s | 148 s | 1,8 | 0,32 |
| Agenci widzący sąsiadów | 34 s | 335 s | 1,9 | 0,45 |
| **Lekki ruch (auto co 2,5 s)** | | | | |
| Losowe | 90 s | 598 s | 2,8 | 1,78 |
| Program SUMO | 58 s | 274 s | 2,3 | 1,00 |
| Jeden agent RL | 50 s | 214 s | 2,3 | 0,84 |
| Heurystyka | 21 s | 146 s | 1,3 | 0,46 |
| Agenci niezależni | 23 s | 127 s | 1,5 | 0,47 |
| Agenci widzący sąsiadów | 23 s | 133 s | 1,5 | 0,47 |
| **Przeciążenie (auto co 1,0 s)** | | | | |
| Losowe | 567 s | 2686 s | 7,8 | 1,54 |
| Program SUMO | 327 s | 2215 s | 5,8 | 1,00 |
| Jeden agent RL | 329 s | 2171 s | 5,8 | 1,00 |
| Heurystyka | 82 s | 878 s | 3,2 | 0,29 |
| Agenci niezależni | 62 s | 582 s | 2,8 | 0,22 |
| Agenci widzący sąsiadów | 58 s | 502 s | 2,8 | 0,20 |

![Porównanie metod dla całej sieci](results/siec_porownanie.png)

W tabeli są najlepsze zespoły, wybrane na walidacji. Żeby ocenić metodę, a nie jeden udany trening, na tych samych
scenariuszach sprawdzono wszystkie 8 zespołów (średnie czekanie / J):

| Metoda | Normalny ruch | Lekki ruch | Przeciążenie |
|---|---|---|---|
| Heurystyka | 28,6 s / 0,34 | 21,1 s / 0,46 | 81,6 s / 0,29 |
| Niezależni (średnia z 4 treningów) | 28,7 s / 0,33 | 23,4 s / 0,48 | 76,2 s / 0,25 |
| Widzący sąsiadów (średnia z 4 treningów) | 29,6 s / 0,36 | 22,9 s / 0,48 | 79,9 s / 0,27 |

**Wnioski**
- **Sterowanie wszystkimi światłami zmienia bardzo dużo**: przy przeciążeniu średnie czekanie spada z 327 s do ok. 60 s,
  przy normalnym ruchu z 87 s do 28 s.
- **RL i heurystyka wypadają podobnie.** Najlepsze zespoły wygrywają przy przeciążeniu (58–62 s wobec 82 s), ale średnio po
  wszystkich treningach różnica jest mała. Przy lekkim ruchu heurystyka jest lepsza o ok. 2 s.
- **Widzenie sąsiadów nie pomogło**, a zielona fala nie powstała: liczba zatrzymań jest taka sama jak u agentów
  niezależnych, a przy normalnym i lekkim ruchu większa niż u heurystyki.
- **Zatory nadal się zdarzają.** Zespół widzący sąsiadów w 1 z 10 scenariuszy przy normalnym ruchu zakorkował sieć
  (najdłuższe czekanie 1741 s).

**Ograniczenia.** `randomTrips.py` wpuszcza tyle samo aut z każdej ulicy na brzegu mapy (ok. 110/h przy `period=1.0`), także ze
strefy zamieszkania, więc rozkład ruchu nie odpowiada rzeczywistemu. Programy SUMO wygenerował `netconvert`, nie są to programy
używane we Wrocławiu, więc zyski wobec nich nie przenoszą się wprost na prawdziwe skrzyżowania.
