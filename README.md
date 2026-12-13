# Adaptacyjne sterowanie sygnalizacją świetlną – Plac Grunwaldzki (Wrocław)

Projekt z przedmiotu Systemy Inteligentne (PWr). Agent Uczenia ze Wzmocnieniem **Double DQN**, napisany
od zera w PyTorch, steruje w czasie rzeczywistym główną sygnalizacją świetlną na Placu Grunwaldzkim
(promień 750 m wokół `51.1116, 17.0602`) w symulatorze **Eclipse SUMO** przez interfejs **TraCI**.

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
| `agent.py` | `QNetwork`, `ReplayBuffer`, `DQNAgent` (Double DQN z uśrednianiem wag) |
| `train.py` | jeden trening, wybór najlepszego modelu na scenariuszach walidacyjnych |
| `tune.py` | automatyczne szukanie wag nagrody i hiperparametrów (wiele agentów, trzy rundy) |
| `evaluate.py` | porównanie polityk na nowych scenariuszach, tabela, wykresy, podgląd w GUI |
| `archiwum/v1_nagroda_liniowa/` | pierwsza wersja: kod, model i wyniki (punkt odniesienia „Stary RL”) |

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
```
`train.py` nadpisuje `models/best_model.pt`. Nowe szukanie od zera wymaga usunięcia `results/strojenie/`.

## Pliki wynikowe
- `models/best_model.pt`, `models/best_params.json` – najlepszy agent i jego wagi nagrody,
- `results/training_log.csv`, `results/training_curve.png` – przebieg jego uczenia,
- `results/tuning.png`, `results/strojenie/wyniki.csv` – wynik szukania: wpływ każdego parametru na ocenę J,
- `results/evaluation.csv`, `results/evaluation_comparison.png` – porównanie polityk na scenariuszach testowych.

## Wyniki
Test: 10 scenariuszy na każdy poziom ruchu, na ziarnach nieużywanych w treningu, w szukaniu wag ani przy doborze
reguły bezpieczeństwa. Czasy dotyczą aut przed głównym skrzyżowaniem i są średnimi ze scenariuszy.

| Polityka | Śr. czekanie | Najdłuższe czekanie | Średnia kolejka | Strata czasu w całej sieci | J |
|---|---|---|---|---|---|
| **Normalny ruch (auto co 1,5 s)** | | | | | |
| Losowy | 81,5 s | 478 s | 26,5 | 153 s | 2,06 |
| Program SUMO | 43,3 s | 179 s | 14,1 | 126 s | 1,00 |
| Stary RL (v1) | 30,5 s | 167 s | 9,9 | 122 s | 0,88 |
| Heurystyka | 27,0 s | 104 s | 8,8 | 121 s | 0,71 |
| **Nowy RL** | **24,2 s** | **101 s** | **7,9** | 122 s | **0,68** |
| **Lekki ruch (auto co 2,5 s)** | | | | | |
| Losowy | 56,8 s | 355 s | 11,1 | 97 s | 1,81 |
| Program SUMO | 38,2 s | 131 s | 7,5 | 86 s | 1,00 |
| Stary RL (v1) | 26,5 s | 174 s | 5,2 | 80 s | 0,95 |
| Heurystyka | 19,0 s | 78 s | 3,7 | 78 s | 0,63 |
| **Nowy RL** | **18,2 s** | 78 s | **3,6** | **76 s** | **0,62** |
| **Przeciążenie (auto co 1,0 s)** | | | | | |
| Losowy | 183 s | 1300 s | 75,0 | 429 s | 1,26 |
| Program SUMO | 139 s | 1031 s | 57,5 | 388 s | 1,00 |
| Stary RL (v1) | 172 s | 1561 s | 67,7 | 430 s | 1,39 |
| Heurystyka | 142 s | 1077 s | 58,9 | 386 s | 1,05 |
| **Nowy RL** | 134 s | 1059 s | 54,3 | 382 s | 1,02 |

![Porównanie polityk](results/evaluation_comparison.png)

Kolejne uruchomienie może dać minimalnie inne liczby: przy powtórce zmieniło się 8 ze 150 przebiegów, w tym jeden z
programem SUMO, czyli bez żadnej decyzji agenta. Źródłem jest więc sama symulacja. Wnioski pozostały takie same.

**Wnioski**
- **Wobec sterowania losowego** (normalny ruch): średnie czekanie krótsze o 70%, najdłuższe o 79%. Nowy RL wygrywa we
  wszystkich 20 scenariuszach z normalnym i lekkim ruchem.
- **Wobec programu SUMO**: średnie i najdłuższe czekanie krótsze o 44%. Wobec starego RL: o 21% i 39%.
- **Wobec heurystyki przewaga jest mała**: średnie czekanie krótsze o 10% przy normalnym ruchu (w 10 z 10 scenariuszy)
  i o 4% przy lekkim, a najdłuższe czekanie praktycznie takie samo.
- **W całej sieci** zysk jest mały (3% wobec programu SUMO), bo agent steruje jedną z 12 sygnalizacji.
- **Przy przeciążeniu** nowy RL jest lepszy od losowego, ale tylko na poziomie programu SUMO. Korkuje się wtedy cała
  sieć, a agent nie uczył się na takim ruchu (trening: auto co 1,4–2,5 s).

**Skąd reguła bezpieczeństwa.** W pierwszym teście (ziarna 9001–9005) przy przeciążeniu sam agent utknął raz na jednej
fazie na 38 minut i wypadł gorzej niż sterowanie losowe (J 2,04 wobec 1,70). Regułę i limit 90 s dobrano na ziarnach
7101–7108, a tabela powyżej pochodzi z nowych ziaren. Przy normalnym ruchu reguła zmienia ok. 0,04% decyzji.

**Znalezione wagi:** $T=10$ s, $p=2$, $w_s=0{,}3$, LR $=0{,}001$, $\gamma=0{,}95$, sieć 256×256. Pięć treningów tej
konfiguracji od zera dało prawie identyczną ocenę walidacyjną (0,655–0,657), ale różnice między trzema finalistami
też są małe (0,656–0,661). Najwyraźniejszy jest wpływ wykładnika kary: kara liniowa ($p=1$) dała medianę J 0,751, a
$p=2$ i $p=3$ odpowiednio 0,713 i 0,703.

![Szukanie wag](results/tuning.png)
