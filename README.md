# Adaptive traffic signal control – Plac Grunwaldzki (Wrocław, Poland)

*Polska wersja: [README.pl.md](README.pl.md).*

A university project (course "Intelligent Systems", Wrocław University of Science and Technology). A **Double DQN**
reinforcement learning agent, written from scratch in PyTorch, controls the main traffic lights at Plac Grunwaldzki in
real time (a 750 m radius around `51.1116, 17.0602`) in the **Eclipse SUMO** simulator through the **TraCI** interface.

The project has two parts: **one agent** at the main junction and **a team of 11 agents**, each controlling a different
junction of the map (section "Multiple agents").

The code comments, console logs and the full report (`raport/raport.pdf`) are in Polish.

## Project constraints
- The map is processed only locally from `data/dolnoslaskie-261115.osm.pbf` (no Overpass API, no internet).
- No high-level RL libraries (SB3, Ray, Tianshou): Double DQN, the target network and the replay buffer are plain PyTorch.

## Files
| File | Role |
|---|---|
| `config.py` | paths, SUMO parameters, traffic scenarios, `Params` (reward weights and DQN hyperparameters) |
| `prepare_map.py` | cuts the 750 m area from the `.osm.pbf` (pyosmium), runs `netconvert`, picks the main `tls_id` |
| `plot_map.py` | map preview (`results/map_preview.png`) |
| `traffic_generator.py` | route files via `randomTrips.py` with street weights, scenario pool, program tuned to the traffic |
| `environment.py` | `gymnasium.Env` (`TrafficLightEnv`): state, actions, reward, metrics; `libsumo` without GUI, TraCI with GUI |
| `agent.py` | `QNetwork`, `ReplayBuffer`, `DQNAgent` (Double DQN with weight averaging), `NetworkAgents` (team) |
| `train.py` | a single training run, best model chosen on validation scenarios |
| `tune.py` | automatic search for reward weights and hyperparameters (many agents, three rounds) |
| `evaluate.py` | compares policies on unseen scenarios: table, plots, GUI preview |
| `network_env.py` | multi-agent environment: 11 controlled junctions, state, costs, heuristic |
| `train_network.py` | trains agent teams (independent and neighbour-aware, several seeds) |
| `evaluate_network.py` | compares methods for the whole network: table, plot, GUI preview |
| `progress.py` | progress of long runs: every 10% the time, percentage and estimated time left |
| `raport/` | the report (`raport.tex`, `raport.pdf`), its data and `przygotuj.py`, which builds its tables and figures |
| `archiwum/v1_nagroda_liniowa/` | first version: code, model and results (the "Old RL" reference) |
| `archiwum/v2_jeden_agent/` | the project before the map fix and the multi-agent version |
| `archiwum/v3_rowny_ruch/` | models and results on the old traffic (the same number of cars from every street) |

## Traffic
`randomTrips.py` draws the entry and exit of every car among the streets on the edge of the map. The chance of a street
is its class weight times its number of lanes (`STREET_WEIGHTS`, `SIDE_STREET_WEIGHT` in `config.py`):

| Street class | Class weight | Inflow at `period=1.0` |
|---|---|---|
| main (`secondary`) | 1 | 420–630 cars/h (two lanes) |
| collector (`tertiary`) | 0.4 | 220–315 cars/h |
| residential and other | 0.05 | about 15 cars/h |

The weights are an assumption, not a measurement: the city does not publish hourly traffic counts for these streets.
Before, almost every street produced about 110 cars/h and every tenth car started in the middle of the map. The `period`
parameter says every how many seconds a new car appears. At 1.0 a single-lane street from the west gets over 1000 cars/h
but lets through about 650, so it jams under any control. That is why the hardest level in the tests is 1.2.

## Formal description (MDP)

Let $W$ be the set of approaches of the main junction, $L$ their lanes, $O$ the exit segments and $P$ the set of green
phases (unique states of the SUMO program that contain `G/g` and no `y`).

**Zone.** The agent sees cars up to 150 m before the stop line, also on the segments before short approaches (two of
them are only 9 and 14 m long). The approach a car is heading to comes from its route, which corresponds to cameras with
direction recognition or vehicle-to-infrastructure communication.

**State** (79 numbers in $[0,1]$): for every lane $l\in L$ the occupancy by stopped and by all cars; for every approach
$w\in W$ the number of stopped and moving cars, the longest waiting time and the total cost of its cars; the occupancy
of every exit segment $o\in O$; the current phase (one-hot) and how long it has lasted.

**Action** $a_t\in\{0,\dots,|P|-1\}$ – the choice of a green phase. Keeping the phase lasts 5 s. A change lasts 13 s:
3 s of yellow and 10 s of minimum green, so the agent is never asked for a decision it is not allowed to make.

**Safety rule** (outside learning, as in real controllers): if cars on an approach have been standing without green for
over 90 s (`MAX_RED_S`), the next phase is the one that serves this approach. The heuristic has the same rule.

**Reward.** A car $i$ that has stood for a total of $w_i$ seconds so far costs every second
$$c_i = 1+\Big(\tfrac{\min(w_i,\,150)}{T}\Big)^{p}$$
and the reward for a step lasting $\Delta t$ seconds is
$$r_t=-\frac{\kappa}{5}\sum_{\tau=t+1}^{t+\Delta t}\;\sum_{i\in\text{zone}(\tau)}c_i(\tau)\;-\;w_s\cdot\mathbb{1}[\text{phase change}]$$
The term $1$ counts cars (the queue) and the second grows faster than linearly, so one car waiting very long weighs more
than many cars waiting briefly. With the weights found ($T=10$, $p=2$) one car waiting 120 s costs 145, as much as 116
cars waiting 5 s each. A linear reward cannot achieve this with weights alone. The scale $\kappa$ is set automatically
so that the SUMO fixed-time program has an average cost of about $1$ per 5 s.

**Double DQN.** Target $y=r+\gamma^{\Delta t/5}\,Q_{\theta^-}\big(s',\arg\max_{a'}Q_\theta(s',a')\big)$ (the discount
depends on the step length), Huber loss, Adam, the target network copied every `TARGET_UPDATE_FREQ` steps,
$\varepsilon$-greedy policy. In validation and evaluation the network uses weights averaged over the last ~5 episodes.

The peripheral traffic lights (the other 11 in the area) run the default SUMO programs.

## How the weights and the model are chosen

**Score J** is the mean ratio of four metrics to the SUMO fixed-time program on the same traffic: mean waiting time,
95th percentile, longest wait and time loss in the whole network. 1 = the same as SUMO, lower = better. Agents with
different weights cannot be compared by reward, because its scale depends on the weights.

1. **Round 1:** 48 configurations, 60 episodes each on the same traffic.
2. **Round 2:** the best 8 keep learning, up to 150 episodes.
3. **Round 3:** the best 3 train from scratch for 200 episodes on 5 seeds. The best mean over the seeds wins.

Training, validation and test use disjoint traffic seeds. Validation (6 scenarios) skips its worst scenario, because a
single gridlock happens to every policy. Nothing is skipped in the final test.

Everything runs on the CPU: about 90% of the time was the SUMO simulation, which cannot be moved to a GPU. The speed-up
comes from `libsumo` (about 4 times faster than TraCI, identical results) and parallel training runs.

## Installation and running (PowerShell)
```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```
Only Python 3.12 (64-bit) is needed. SUMO is installed together with the rest by pip (`eclipse-sumo`), without Docker
and without a separate installer. In the commands below `python` means `.\venv\Scripts\python.exe`.

```powershell
python prepare_map.py                      # 1. cut the map, net.xml, pick the main tls_id
python tune.py                             # 2. weight search (about 2 h, resumes with the same command after interruption)
python train.py --episodes 200             # optional: a single training run with the weights found
python evaluate.py                         # 3. compare all policies: table and plot
python evaluate.py --compare-gui           # 4. random and new RL side by side in sumo-gui
python evaluate.py --compare-gui rl_v1 rl  #    any pair: random, baseline, heuristic, rl_v1, rl
python evaluate.py --gui --policy rl       #    a single policy

python train_network.py                    # 5. train the agent teams (about 2 h)
python evaluate_network.py                 # 6. compare methods for the whole network: table and plot
python evaluate_network.py --compare-gui baseline independent --period 1.5   # 7. two windows side by side
```
`evaluate_network.py` offers the policies: random, baseline, tuned, single, heuristic, independent, cooperative.
Long runs print the time, percentage and estimated time left every 10%. Network training skips teams that already have
a result in `results/strojenie_sieci/`, so training from scratch requires deleting that folder. After a change of street
weights, the traffic and the team trainings are regenerated automatically.

`train.py` overwrites `models/best_model.pt`. A new search from scratch requires deleting `results/strojenie/`.

## Running the visualisations
Run the commands in PowerShell in the project folder. Each opens a `sumo-gui` window. All models drive on the same
traffic with street weights (stage 4).

**One controlled junction** (the view is set on the main junction):
```powershell
# stage 1: one agent, linear penalty
.\venv\Scripts\python.exe evaluate.py --gui --policy rl_v1
# stage 2: one agent, new penalty
.\venv\Scripts\python.exe evaluate.py --gui --policy rl --model archiwum/v2_jeden_agent/models/best_model.pt
# stage 4: one agent trained on traffic with street weights
.\venv\Scripts\python.exe evaluate.py --gui --policy rl
```

**11 controlled junctions** (view of the whole map):
```powershell
# stage 3: independent agents
.\venv\Scripts\python.exe evaluate_network.py --gui --policy independent --model archiwum/v3_rowny_ruch/models/siec_niezalezni.pt
# stage 3: neighbour-aware agents
.\venv\Scripts\python.exe evaluate_network.py --gui --policy cooperative --model archiwum/v3_rowny_ruch/models/siec_wspolpraca.pt
# stage 4: independent agents
.\venv\Scripts\python.exe evaluate_network.py --gui --policy independent
# stage 4: neighbour-aware agents
.\venv\Scripts\python.exe evaluate_network.py --gui --policy cooperative
```

**Without a neural network** (whole map):
```powershell
.\venv\Scripts\python.exe evaluate_network.py --gui --policy baseline    # default SUMO program
.\venv\Scripts\python.exe evaluate_network.py --gui --policy tuned       # program tuned with Webster's method
.\venv\Scripts\python.exe evaluate_network.py --gui --policy heuristic   # heuristic
.\venv\Scripts\python.exe evaluate_network.py --gui --policy random      # random phases
```

**Two windows side by side on the same traffic** (the first name on the left):
```powershell
.\venv\Scripts\python.exe evaluate.py --compare-gui rl_v1 rl                      # stage 1 and stage 4, one junction
.\venv\Scripts\python.exe evaluate_network.py --compare-gui baseline independent  # SUMO program and 11 agents
```

Any command accepts:
- `--period 2.5` (light traffic), `--period 1.5` (normal, default) or `--period 1.2` (overload),
- `--delay 20` (faster) or `--delay 200` (slower), by default 50 ms per simulated second.

The mean and longest waiting times are printed in PowerShell when the simulation ends. Closing the window earlier stops
it with an error message and no result. `evaluate.py` measures waiting before the main junction and `evaluate_network.py`
over the whole trip, so their numbers should not be compared with each other.

## Output files
- `models/best_model.pt`, `models/best_params.json` – the best agent and its reward weights,
- `results/training_log.csv`, `results/training_curve.png` – its learning curve,
- `results/tuning.png`, `results/strojenie/wyniki.csv` – the search result: the effect of every parameter on score J,
- `results/evaluation.csv`, `results/evaluation_comparison.png` – comparison of policies on the test scenarios,
- `models/siec_niezalezni.pt`, `models/siec_wspolpraca.pt` – the best agent teams,
- `results/siec_porownanie.csv`, `results/siec_porownanie.png`, `results/siec_uczenie.png` – results for the whole network.

## Results: one agent at the main junction
Test: 10 scenarios per traffic level, on seeds not used in training, in the weight search or when choosing the safety
rule. Times are for cars before the main junction and are means over the scenarios.

| Policy | Mean wait | Longest wait | Mean queue | Time loss in the network | J |
|---|---|---|---|---|---|
| **Normal traffic (a car every 1.5 s)** | | | | | |
| Random | 145 s | 859 s | 49.9 | 393 s | 1.55 |
| SUMO program | 98 s | 480 s | 35.1 | 290 s | 1.00 |
| Old RL (v1, trained on the old traffic) | 70 s | 551 s | 23.9 | 315 s | 1.06 |
| Heuristic | 61 s | 250 s | 26.1 | 145 s | 0.53 |
| **New RL** | 41 s | 193 s | 17.9 | 126 s | 0.41 |
| **Light traffic (a car every 2.5 s)** | | | | | |
| Random | 108 s | 575 s | 26.6 | 211 s | 1.77 |
| SUMO program | 67 s | 322 s | 17.4 | 124 s | 1.00 |
| Old RL (v1, trained on the old traffic) | 32 s | 188 s | 8.3 | 96 s | 0.60 |
| Heuristic | 25 s | 100 s | 6.6 | 90 s | 0.45 |
| **New RL** | 24 s | 115 s | 6.3 | 87 s | 0.46 |
| **Overload (a car every 1.2 s)** | | | | | |
| Random | 199 s | 1115 s | 74.7 | 515 s | 1.38 |
| SUMO program | 145 s | 875 s | 58.2 | 421 s | 1.00 |
| Old RL (v1, trained on the old traffic) | 84 s | 663 s | 32.5 | 388 s | 0.86 |
| Heuristic | 98 s | 371 s | 45.9 | 305 s | 0.60 |
| **New RL** | 77 s | 417 s | 36.1 | 298 s | 0.57 |

![Policy comparison](results/evaluation_comparison.png)

Another run may give slightly different numbers (in one earlier repetition 8 of 150 runs changed, including one with the
SUMO program), because the simulation itself is not fully reproducible.

**Conclusions**
- **Normal traffic:** mean wait 58% shorter than with the SUMO program and the longest wait 60% shorter. Against the
  heuristic: 32% and 23%.
- **Light traffic:** RL and the heuristic are practically tied.
- **Overload:** mean wait 21% shorter than with the heuristic, but the longest wait 12% longer.
- **Whole network:** time loss per car at normal traffic drops from 290 s to 126 s, although the agent controls one of
  12 traffic lights. The main streets meet at this junction.

**Why the safety rule.** In the first test (seeds 9001–9005) under overload the agent alone once got stuck on one phase
for 38 minutes and did worse than random control (J 2.04 vs 1.70). The rule and the 90 s limit were chosen on seeds
7101–7108. All these numbers are for the old traffic; the table above comes from the new traffic and new seeds.

**Weights found** (chosen on the old traffic; on the new one the agent was only retrained from scratch): $T=10$ s, $p=2$,
$w_s=0.3$, LR $=0.001$, $\gamma=0.95$, network 256×256. Five trainings of this configuration from scratch gave almost
the same validation score (0.655–0.657), but the differences between the three finalists are also small
(0.656–0.661). The clearest effect is the penalty exponent: a linear penalty ($p=1$) gave a median J of 0.751, while
$p=2$ and $p=3$ gave 0.713 and 0.703.

![Weight search](results/tuning.png)

## Multiple agents: controlling the whole network

**Diagnosis (old traffic).** Under heavy traffic the jam always started in the same place: in the chain of streets in
the north leading to the junction in the north-west corner of the map. About 500 cars/h arrive there, and the SUMO
program gives this approach 12 s of green per 90 s, which lets through about 480 cars/h. The queue grows and spills back
through the next junctions, including those without lights.

**Map fix.** On two segments shorter than a car (one was 20 cm) each lane led somewhere else, so cars in wrong lanes
blocked each other permanently. This happened in about 3% of runs, under any control. `prepare_map.fix_lane_traps`
fixes it. All trainings and final tables in this file come from the fixed map.

**Model.** 11 of the 12 traffic lights are controlled (the last one has a single phase). Each junction has its own
Double DQN network (2×128 neurons) and its own memory. The reward has the same form as for one agent ($T=10$, $p=2$,
$w_s=0.1$) and covers only its own junction. Decisions are made at different moments, and the discount depends on the
step length. Two versions are compared:
- **independent**: the agent sees the cars, waiting times and cost on every movement of its junction, the exits and the phase,
- **neighbour-aware**: additionally cars approaching from further away and the phases, queues and costs of its neighbours.

Sharing the penalty for neighbours' jams (5–100% of their cost in the reward) always made the result worse, so it is not
used. The 10% variant was checked again on the new traffic (result below). The best model is chosen by score J computed
against the heuristic.

**The heuristic** gives green to the phase serving the cars with the highest cost, as long as they have somewhere to go.
The heuristic and the agents share the same safety rule (90 s).

**The tuned program** is a fixed-time program with green times computed with Webster's method (`tlsCycleAdaptation.py`)
from traffic of the same intensity but a different seed. The default SUMO program does not know which streets are main
ones, so on its own it would be too easy an opponent.

### Results for the whole network
10 scenarios per traffic level, seeds 9301–9310, not used before. The metrics cover the whole trip of every car.

| Method | Mean wait | Longest wait | Stops per car | J |
|---|---|---|---|---|
| **Normal traffic (a car every 1.5 s)** | | | | |
| Random | 347 s | 1803 s | 7.6 | 1.23 |
| SUMO program | 251 s | 1951 s | 5.3 | 1.00 |
| Tuned program | 162 s | 1501 s | 4.4 | 0.71 |
| One RL agent | 88 s | 407 s | 3.2 | 0.29 |
| Heuristic | 51 s | 246 s | 2.2 | 0.18 |
| Independent agents | 48 s | 201 s | 2.1 | 0.16 |
| Neighbour-aware agents | 48 s | 217 s | 2.1 | 0.17 |
| **Light traffic (a car every 2.5 s)** | | | | |
| Random | 168 s | 841 s | 4.5 | 2.02 |
| SUMO program | 91 s | 418 s | 3.0 | 1.00 |
| Tuned program | 55 s | 375 s | 2.8 | 0.72 |
| One RL agent | 58 s | 194 s | 2.5 | 0.59 |
| Heuristic | 26 s | 138 s | 1.4 | 0.33 |
| Independent agents | 34 s | 150 s | 1.6 | 0.40 |
| Neighbour-aware agents | 31 s | 140 s | 1.5 | 0.36 |
| **Overload (a car every 1.2 s)** | | | | |
| Random | 477 s | 2187 s | 8.8 | 1.17 |
| SUMO program | 374 s | 2202 s | 6.2 | 1.00 |
| Tuned program | 274 s | 1836 s | 5.5 | 0.80 |
| One RL agent | 231 s | 1359 s | 5.5 | 0.63 |
| Heuristic | 157 s | 1314 s | 5.1 | 0.47 |
| Independent agents | 137 s | 873 s | 4.3 | 0.38 |
| Neighbour-aware agents | 160 s | 1153 s | 4.5 | 0.46 |

![Method comparison for the whole network](results/siec_porownanie.png)

The table shows the teams chosen in validation. To judge the method rather than one training run, all teams were
checked on the same scenarios (mean / longest wait):

| Method | Normal traffic | Light traffic | Overload |
|---|---|---|---|
| Heuristic | 51 / 246 s | 26 / 138 s | 157 / 1314 s |
| Independent (mean of 4 trainings) | 47 / 203 s | 33 / 143 s | 148 / 1015 s |
| Neighbour-aware (mean of 4 trainings) | 49 / 225 s | 32 / 141 s | 157 / 1116 s |
| Neighbour-aware with 10% shared penalty (mean of 2) | 52 / 222 s | 36 / 166 s | 174 / 1292 s |
| Independent from the old traffic, not retrained (1 team) | 45 / 235 s | 29 / 134 s | 141 / 916 s |
| Neighbour-aware from the old traffic, not retrained (1 team) | 52 / 244 s | 29 / 138 s | 192 / 1190 s |

**Conclusions**
- **Control that reacts to cars beats every fixed-time program**, including the tuned one: at normal traffic about 48 s
  vs 162 s.
- **Independent agents are slightly better than the heuristic at higher traffic.** The mean wait is 7% shorter at normal
  traffic and 5% shorter under overload, and the longest wait 17% and 23% shorter.
- **At light traffic the heuristic is better**: 26 s vs 33 s, in 10 of 10 scenarios.
- **Seeing the neighbours did not help, and the shared penalty hurts.** There is also no sign of a green wave: the number
  of stops is almost the same as for the independent agents.
- **Agents trained on the old traffic: an ambiguous result.** The independent team copes with the new traffic without
  retraining about as well as the new ones. The neighbour-aware team does worse than the heuristic under overload
  (192 s vs 157 s). This is one team each, so no conclusion can be drawn about how robust the whole method is to a change
  of traffic.

**Limitations.** The street weights are an assumption. Every car takes the fastest route and does not avoid jams. There
are no trams or pedestrians. The SUMO programs were generated by `netconvert` and are not the programs used in Wrocław,
so the gains against them do not carry over directly to the real junctions.

## License and data sources
- Code: MIT license (`LICENSE` file).
- Map: data © OpenStreetMap contributors, [ODbL 1.0](https://opendatacommons.org/licenses/odbl/) license. The area was
  cut from `dolnoslaskie-261115.osm.pbf` (version of 15 Nov 2026). The file is not in the repository: it is 174 MB and is
  only needed to cut the map again (`prepare_map.py`).
