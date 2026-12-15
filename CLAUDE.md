# Projekt: Adaptacyjne Sterowanie Sygnalizacją Świetlną (Plac Grunwaldzki, Wrocław)

## Cel i zakres
Projekt z przedmiotu Systemy Inteligentne (Politechnika Wrocławska). Celem jest budowa i ewaluacja agenta Uczenia ze Wzmocnieniem (Double DQN) sterującego w czasie rzeczywistym fazami sygnalizacji świetlnej na Placu Grunwaldzkim we Wrocławiu (promień 750 m wokół `51.1116, 17.0602`) w symulatorze Eclipse SUMO przez interfejs TraCI.

## Twarde ograniczenia (ZAKAZ ŁAMANIA)
1. **Offline Map Processing:** Zakaz używania Overpass API i pobierania map z internetu. Siatkę drogową należy wyciąć lokalnie z pliku `data/dolnoslaskie-261115.osm.pbf`.
2. **Czysty PyTorch:** Zakaz używania wysokopoziomowych bibliotek RL (`stable-baselines3`, `ray`, `tianshou`). Architektura Double DQN, Target Network oraz Replay Buffer muszą być napisane od zera w `PyTorch`.
3. **Izolacja kontekstu:** Nigdy nie otwieraj ani nie czytaj zawartości plików `.osm`, `.xml`, `.pbf` ani folderu `venv/`.
4. **Język:** Dokumentacja (`README.pl.md`, raport), komentarze w kodzie, docstringi oraz logi konsolowe muszą być w języku polskim. Wyjątek na prośbę użytkownika (grudzień 2026): `README.md` jest angielskim tłumaczeniem `README.pl.md` dla GitHuba. Każdą zmianę wprowadzaj w obu plikach.

## Praca na dwóch komputerach (przeczytaj na początku każdej sesji)
Użytkownik pracuje na zmianę na **PC** i **laptopie**, a projekt synchronizuje gitem. Historia rozmów i pamięć Claude Code
**nie przechodzą** między komputerami, więc ten plik jest jedyną wspólną pamięcią.

- **Na początku sesji:** `git pull`, potem `git log --oneline -5` i sekcja „Stan prac” niżej. Jeśli w gicie są zmiany nowsze
  niż wpis w „Stanie prac”, zapytaj użytkownika, co się zmieniło.
- **Na końcu większego kawałka pracy:** zaktualizuj „Stan prac” i dopisz wpis do „Dziennika” (data, komputer, co zrobiono,
  co zostało).
- Duże pliki spoza gita (mapa `.pbf`, ewentualnie archiwa wyników) użytkownik przenosi przez osobny folder na Dysku Google.
  Folderu projektu nie trzymać na Dysku Google (psuje `.git` i `venv`).
- Projekt ma własne repozytorium `pestrowicz-szymon/ddqn-traffic-lights-sumo` (gałąź `main`), na PC w
  `C:\Users\szymo\Documents\Projekty\ddqn-traffic-lights-sumo`. W grudniu 2026 został wydzielony razem z historią z repozytorium
  studiów `pestrowicz-szymon/Studia`, gdzie leżał w `Semestr 9/SI`. Claude Code otwiera się w głównym folderze repozytorium.
- Operacje git (commit, push, pull, klonowanie) wykonuje użytkownik sam. Claude podaje polecenia, a sam wykonuje je tylko
  na wyraźną prośbę.
- Nie zapisuj tu haseł, tokenów ani danych osobowych.

| | PC (stacjonarny) | Laptop |
|---|---|---|
| Procesor | Ryzen 7 5700X3D (8 rdzeni, 96 MB L3) | Ryzen 7 8840HS (8 rdzeni) |
| RAM | 32 GB DDR4-3600 | 16 GB LPDDR5-7500 |
| System | Windows 11 | Windows 11 (rozważa Ubuntu/Arch) |
| Rola | długie treningi | pokaz na zajęciach, drobne zmiany |
| Stan | wszystko działa, zmierzone czasy | instalacja i GUI **jeszcze nie sprawdzone** |

Szacunek (niezmierzony) dla 8 zespołów z etapu 4: na laptopie ok. 1:55–2:40 wobec zmierzonych 1:56 na PC. Przy braku
pamięci na laptopie: `--workers 6`. Trenować z zasilaczem i w trybie wydajności.

## Środowisko
```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```
- Python 3.12 (64-bit). SUMO 1.28.0 instaluje się przez pip (`eclipse-sumo`, w pakiecie są `sumo`, `sumo-gui` i `tools/`),
  bez Dockera i osobnego instalatora. Instalacja trwa ok. 2 min i zajmuje ok. 1,7 GB. Sprawdzona na PC w czystym venv.
- `config.find_sumo_home()` woli pakiet z pip niż `SUMO_HOME` i `C:\Program Files...`.
- Zawsze wywołuj `.\venv\Scripts\python.exe`, nie systemowego `python`.
- Bez GUI symulacja idzie przez `libsumo` (ok. 4 razy szybciej, te same wyniki), z GUI przez `traci`.
- **Raport** kompiluje Tectonic 0.17.0: na PC leży w `%USERPROFILE%\.local\bin\tectonic.exe`
  (`cd raport; & "$env:USERPROFILE\.local\bin\tectonic.exe" raport.tex`). Na laptopie trzeba go najpierw pobrać
  (`tectonic-0.17.0-x86_64-pc-windows-msvc.zip` z GitHuba `tectonic-typesetting/tectonic`, ok. 21 MB). Przed pobraniem
  zapytaj użytkownika. Pierwsza kompilacja dociąga pakiety LaTeX.

### Czego nie ma w gicie (różnica między komputerami)
| Ścieżka | Rozmiar | Skutek na świeżym klonie |
|---|---|---|
| `venv/` | ok. 1,7 GB | trzeba założyć (wyżej) |
| `data/dolnoslaskie-261115.osm.pbf` | duży | potrzebny tylko do `prepare_map.py`; `net.xml`, `.osm` i `main_tls.json` są w gicie |
| `data/routes/pula/` | ok. 1 GB | pliki ruchu powstają same przy pierwszym użyciu (`traffic_generator.scenario`), te same ziarna dają ten sam ruch |
| `results/strojenie/*/` | ok. 1 GB | foldery konfiguracji z `tune.py`; zbiorczy `wyniki.csv` jest w gicie |
| `results/strojenie_sieci/*/` | ok. 14 MB | modele, logi i wyniki **każdego** zespołu; w gicie są tylko najlepsze (`models/siec_*.pt`) |
| `archiwum/*/results/strojenie_sieci/*/` | ok. 37 MB | to samo dla etapu 3 i pilotażu |

Uwaga na świeżym klonie: `train_network.py` pomija tylko zespoły, które mają już wynik w `results/strojenie_sieci/`, więc
na laptopie wytrenuje od zera wszystkie 8 (ok. 2 h) i **nadpisze** `models/siec_*.pt`. Bez tych folderów nie da się też
powtórzyć testu wszystkich zespołów (tabele „wszystkie zespoły” w README i raporcie).

## Architektura plików
| Plik | Rola |
|---|---|
| `config.py` | ścieżki, parametry SUMO, ziarna i natężenia testów, wagi ulic, `Params` (wagi nagrody i hiperparametry), szukanie SUMO |
| `prepare_map.py` | wycięcie 750 m z `.osm.pbf`, `netconvert`, `fix_lane_traps` (poprawka pułapek pasów), wybór głównego `tls_id` |
| `plot_map.py` | podgląd mapy (`results/map_preview.png`) |
| `traffic_generator.py` | ruch przez `randomTrips.py` z wagami ulic, pula scenariuszy, program dostrojony metodą Webstera |
| `environment.py` | `TrafficLightEnv` (gymnasium): jedno skrzyżowanie, stan 79 liczb, nagroda, reguła 90 s |
| `agent.py` | `QNetwork`, `ReplayBuffer`, `DQNAgent` (Double DQN, uśrednianie wag), `NetworkAgents` (zespół) |
| `train.py` | jeden trening, **nadpisuje** `models/best_model.pt` |
| `tune.py` | szukanie wag nagrody i hiperparametrów (3 rundy, wznawia się po przerwaniu) |
| `evaluate.py` | test polityk na głównym skrzyżowaniu, tabela, wykres, `--gui`, `--compare-gui` |
| `network_env.py` | środowisko 11 sterowanych skrzyżowań, heurystyka |
| `train_network.py` | trening zespołów (niezależni i widzący sąsiadów, `--seeds 4`), kopiuje najlepsze do `models/siec_*.pt` |
| `evaluate_network.py` | test całej sieci, `--gui`, `--compare-gui`, `--model` (tylko GUI) |
| `progress.py` | postęp długich obliczeń co 10% |
| `raport/` | `raport.tex`, `raport.pdf` (11 stron), `przygotuj.py`, `dane/`, `tabele/`, `rys/` |
| `archiwum/v1_nagroda_liniowa/`, `v2_jeden_agent/`, `v3_rowny_ruch/` | kod, modele i wyniki etapów 1–3 |

`evaluate.py` i `evaluate_network.py` bez `--gui` liczą pełny test i **nadpisują** `results/evaluation.*` lub `results/siec_porownanie.*`.

## Etapy projektu
| Etap | Co | Gdzie |
|---|---|---|
| 1 | jeden agent, równy ruch z każdej ulicy, kara liniowa | `archiwum/v1_nagroda_liniowa/` (polityka `rl_v1`) |
| 2 | nowa kara $c_i = 1+(\min(w_i,150)/T)^p$, widok 150 m, reguła 90 s, `tune.py` | `archiwum/v2_jeden_agent/` |
| 3 | 11 agentów (niezależni / widzący sąsiadów), poprawka mapy, heurystyka, program Webstera | `archiwum/v3_rowny_ruch/` |
| 4 | wagi ulic (waga klasy × liczba pasów), ponowny trening jednego agenta i 8 zespołów | `models/`, `results/` (obecny stan) |

Polecenia do pokazu w GUI dla każdego etapu są w `README.pl.md`, sekcja „Instrukcja odpalania wizualizacji”
(w `README.md`: „Running the visualisations”).

## Metryki (żeby nie mylić przy pytaniach)
- `period` = co ile sekund nowe auto: 2,5 lekki, 1,5 normalny, 1,2 przeciążenie (w etapach 1–3 przeciążenie to 1,0).
- **J** = średni stosunek czterech metryk (średnie czekanie, 95. percentyl, najdłuższe czekanie, strata czasu) do domyślnego
  programu SUMO na tym samym ruchu. Mniej = lepiej. W treningu zespołów J liczone jest względem heurystyki.
- `evaluate.py`: czekanie tylko przed głównym skrzyżowaniem (do 150 m), ziarna 9401–9410. Tabele 3 i 8 w raporcie.
- `evaluate_network.py`: cała podróż każdego auta, z czekaniem na wjazd, ziarna 9301–9310. Tabele 6, 9, 10.
  Liczb z obu skryptów nie wolno porównywać ze sobą.
- Symulacja nie jest w pełni powtarzalna: powtórka testu z etapu 2 zmieniła 8 ze 150 przebiegów.

## Raport
- `python raport/przygotuj.py` buduje `raport/tabele/*.tex` i `raport/rys/*.pdf` z zamrożonych CSV w `raport/dane/`
  (bez symulacji, kilka sekund). Potem kompilacja Tectonic. Nowe wyniki trafiają do raportu tylko po skopiowaniu CSV do `dane/`.
- Ręcznie w `raport.tex`: wyniki etapu 1, sprawdzone wartości parametrów, pilotaż, zestawienie zmian, czasy szkolenia, liczby w tekście.
- `etap3_heurystyka.csv`, `etap3_zespoly.csv`, `etap4_zespoly.csv` i `etap4_wjazdy.csv` powstały z jednorazowych skryptów
  Claude'a (m.in. `teams.py`, `teams2.py`, `h1.py`, `h2.py`, `flows.py`). **Nie ma ich w repozytorium**: leżą tylko
  na PC w folderze tymczasowym `C:\Users\szymo\AppData\Local\Temp\claude\s\883881693742\scratchpad` i mogą zniknąć.
  Pozostałe CSV to kopie wyników skryptów projektu (`etap3_pilotaz.csv` zebrany z plików `wynik_*.json` pilotażu).
- Kolejność poziomów ruchu w tabelach: lekki → normalny → przeciążenie.

## Jak użytkownik chce pracować
- Wszystko po polsku. Wyjaśnienia proste: co, jak i dlaczego, bez żargonu.
- Uczciwie: pokazywać, gdzie RL nie wygrywa z heurystyką (lekki ruch, cała sieć). Odróżniać wyniki zmierzone od szacunków.
- Jedno auto czekające bardzo długo jest gorsze niż wiele czekających krótko (stąd nacisk na najdłuższe czekanie i p95).
- Długie obliczenia: co 10% godzina, procent i szacowany czas do końca (`progress.py`). Puszczać je w tle.
- Nie tworzyć skryptów-nakładek do uruchamiania (np. `pokaz.py` został odrzucony). Podawać bezpośrednie polecenia i dopisywać
  instrukcje do README. Plik zależności nazywa się `requirements.txt`.
- Pełne typowanie i `pathlib.Path` w kodzie.

## Znane problemy i pułapki
- **Linux:** `config.sumo_binary()` i `config.sumo_tool()` szukają `bin/<nazwa>.exe`, więc na Linuksie projekt nie ruszy bez
  poprawki (użyć nazwy bez `.exe`, gdy `os.name != "nt"`). Na Linuksie torch instalować w wersji CPU, a na Archu doinstalować
  Pythona 3.12 (np. przez `uv`).
- Komunikat „Retrying in 1 seconds” przy starcie `sumo-gui` jest nieszkodliwy.
- Zamknięcie okna `sumo-gui` przed końcem symulacji kończy się błędem bez wyniku.
- Limity prędkości i pierwszeństwo ulic z mapy nie zostały sprawdzone.
- `tune.py` od zera wymaga usunięcia `results/strojenie/`, a `train_network.py` od zera usunięcia `results/strojenie_sieci/`.

## Stan prac (aktualizuj przy każdej zmianie komputera)
**Ostatnia aktualizacja: 2026-12-15, PC.**
- Etapy 1–4 skończone, raport gotowy (`raport/raport.pdf`, 11 stron) i omówiony z użytkownikiem przed prezentacją.
- README zawiera instalację przez pip i polecenia GUI dla każdego etapu. Wszystkie sprawdzone na PC w czystym venv.
- Otwarte propozycje, na które użytkownik jeszcze nie odpowiedział:
  1. poprawka `config.py` dla Linuksa,
  2. przeniesienie jednorazowych skryptów pomiarowych do `raport/pomiary/`, żeby tabele 4, 7 i 10 dało się odtworzyć.
- Planowane rozszerzenia (jeszcze nie zaczęte): pojazdy uprzywilejowane, komunikacja publiczna, piesi.
- Na laptopie nic jeszcze nie zostało uruchomione.

## Dziennik
- **2026-12-15, PC:** projekt wydzielony do własnego repozytorium (zrobił to użytkownik). Do nowego folderu doskopiowane
  ignorowane wyniki (`results/strojenie/`, `archiwum/v3_rowny_ruch/results/strojenie_sieci/`), więc na PC nic nie
  zostało w starym folderze. `README.md` przetłumaczony na angielski, polska wersja w `README.pl.md`. W repozytorium
  `Studia` główne README ma link do nowego repozytorium.
- **2026-12-15, PC:** przygotowanie do wydzielenia osobnego repozytorium: `LICENSE` (MIT + informacja o ODbL dla mapy),
  sekcja licencji i krótki opis po angielsku w README, reguły z `.gitignore` repozytorium `Studia` przeniesione do
  `.gitignore` projektu (`venv/`, `__pycache__/`, `data/*.osm.pbf`). Wydzielenie wykonuje użytkownik.
- **2026-12-15, PC:** ten plik przepisany pod pracę na dwóch komputerach.
- **2026-12-14, PC:** commit `e7bd994b`: SUMO przez pip, `requirements.txt` z wersjami, instrukcja wizualizacji w README,
  opcja `--model` w `evaluate_network.py`. Wcześniej poprawki raportu (kolejność poziomów ruchu, wiersz zespołu
  z etapu 3, wniosek o odporności).
