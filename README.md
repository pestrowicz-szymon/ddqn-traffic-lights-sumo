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
| `config.py` | ścieżki, współrzędne i bounding box, parametry SUMO, hiperparametry DQN, wagi nagrody |
| `prepare_map.py` | wycięcie 750 m z `.osm.pbf` (pyosmium), `netconvert`, wybór głównego `tls_id` |
| `traffic_generator.py` | pliki tras `.rou.xml` przez `randomTrips.py` dla zadanego `seed` i `period` |
| `environment.py` | `gymnasium.Env` (`TrafficLightEnv`) komunikujące się z SUMO przez TraCI |
| `agent.py` | `QNetwork`, `ReplayBuffer`, `DQNAgent` (Double DQN) |
| `train.py` | trening bez GUI, log `results/training_log.csv`, model `models/best_model.pt` |
| `evaluate.py` | porównanie Baseline vs Agent RL, wykresy, podgląd `--gui` |

## Opis formalny (MDP)

Niech $L$ oznacza zbiór pasów wlotowych głównego skrzyżowania, a $P$ zbiór jego faz zielonych
(unikalne stany faz z programu SUMO, zawierające `G/g` i niezawierające `y`).

**Stan** $s_t \in [0,1]^{3|L|+|P|+1}$:
$$
s_t=\Big[\underbrace{\min\!\big(1,\tfrac{q_l}{c_l}\big)}_{\text{kolejka}},\;
\underbrace{\min\!\big(1,\tfrac{w_l}{300}\big)}_{\text{czas oczekiwania}},\;
\underbrace{\min\!\big(1,\tfrac{\bar v_l}{v_l^{\max}}\big)}_{\text{średnia prędkość}}\Big]_{l\in L}
\;\|\;\mathrm{onehot}(p_t)\;\|\;\min\!\big(1,\tfrac{\tau_t}{60}\big)
$$
gdzie $q_l$ – liczba pojazdów stojących ($v<0{,}1$ m/s), $c_l=\text{długość pasa}/7{,}5$ m, $w_l$ – skumulowany
czas oczekiwania pojazdów na pasie [s], $\bar v_l$ – średnia prędkość, $p_t$ – aktualna faza zielona,
$\tau_t$ – czas jej trwania [s].

**Akcja** $a_t \in \{0,\dots,|P|-1\}$ (`Discrete(|P|)`) – wybór fazy zielonej na kolejne 5 s.
Jeśli $a_t \neq p_t$ i faza trwa co najmniej `MIN_GREEN_TIME_S` (10 s), środowisko włącza na 3 s fazę żółtą
dla kierunków tracących zielone, po czym włącza fazę docelową. W przeciwnym razie faza jest utrzymywana.
Czas żółtego jest doliczany do kroku decyzyjnego.

**Nagroda**:
$$
r_t=-\kappa\Big(w_q\sum_{l}q_l+w_w\sum_{l}w_l+w_s\cdot\mathbb{1}[\text{zmiana fazy}]\Big),
\quad w_q=1,\;w_w=0{,}05,\;w_s=5,\;\kappa=0{,}01
$$

**Double DQN** – cel uczenia: $y=r+\gamma(1-d)\,Q_{\theta^-}\big(s',\arg\max_{a'}Q_\theta(s',a')\big)$,
strata Hubera (`SmoothL1Loss`), optymalizator Adam, twarda synchronizacja sieci docelowej $\theta^-\leftarrow\theta$
co `TARGET_UPDATE_FREQ` kroków uczenia, polityka $\varepsilon$-greedy z mnożnikowym zanikiem.

Sygnalizacje peryferyjne (11 pozostałych w wycinku) pracują na domyślnych programach SUMO.

## Instalacja i uruchomienie (PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Wymagany jest zainstalowany SUMO (skrypty same wykrywają katalog, nawet gdy `SUMO_HOME` jest błędne).

```powershell
python prepare_map.py                 # 1. wycięcie mapy, net.xml, wybór głównego tls_id
python train.py --episodes 200        # 2. trening (ok. 25 s / epizod 3600 s)
python evaluate.py                    # 3. Baseline vs Agent RL (seed=9999), tabela + wykres
python evaluate.py --gui              # 4. pokaz agenta w sumo-gui
```
Opcja `--length N` (w `train.py` i `evaluate.py`) skraca epizod do `N` s – przydatne do szybkich testów.

## Wyniki
- `results/training_log.csv`, `results/training_curve.png` – przebieg uczenia,
- `models/best_model.pt` – najlepszy model (średnia krocząca nagrody z 5 epizodów), `models/last_model.pt` – ostatni,
- `results/evaluation_comparison.png` – porównanie kolejek, czasu oczekiwania i przepustowości.

Metryki ewaluacji: średni czas oczekiwania i strata czasu z `tripinfo` SUMO, długość kolejki na wlotach
(średnia i maksimum) oraz przepustowość (liczba pojazdów, które ukończyły trasę w 3600 s).
