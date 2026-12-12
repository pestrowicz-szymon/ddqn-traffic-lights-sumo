# Projekt: Adaptacyjne Sterowanie Sygnalizacją Świetlną (Plac Grunwaldzki, Wrocław)

## Cel i zakres
Projekt z przedmiotu Systemy Inteligentne (Politechnika Wrocławska). Celem jest budowa i ewaluacja agenta Uczenia ze Wzmocnieniem (Double DQN) sterującego w czasie rzeczywistym fazami sygnalizacji świetlnej na Placu Grunwaldzkim we Wrocławiu (promień 750 m wokół `51.1116, 17.0602`) w symulatorze Eclipse SUMO przez interfejs TraCI.

## Twarde ograniczenia (ZAKAZ ŁAMANIA)
1. **Offline Map Processing:** Zakaz używania Overpass API i pobierania map z internetu. Siatkę drogową należy wyciąć lokalnie z pliku `data/dolnoslaskie-261115.osm.pbf`.
2. **Czysty PyTorch:** Zakaz używania wysokopoziomowych bibliotek RL (`stable-baselines3`, `ray`, `tianshou`). Architektura Double DQN, Target Network oraz Replay Buffer muszą być napisane od zera w `PyTorch`.
3. **Izolacja kontekstu:** Nigdy nie otwieraj ani nie czytaj zawartości plików `.osm`, `.xml`, `.pbf` ani folderu `venv/`.
4. **Język:** Dokumentacja (`README.md`), komentarze w kodzie, docstringi oraz logi konsolowe muszą być w języku polskim.

## Architektura plików
- `config.py` – centralne stałe, współrzędne, parametry symulacji SUMO i hiperparametry DQN.
- `prepare_map.py` – lokalne wycięcie wycinka 750 m z `.osm.pbf`, konwersja przez `netconvert` do `data/plac_grunwaldzki.net.xml` oraz identyfikacja głównego `tls_id`.
- `traffic_generator.py` – generowanie plików tras `.rou.xml` przez `$SUMO_HOME/tools/randomTrips.py` z obsługą zmiennych ziaren losowości (`seed`).
- `environment.py` – środowisko `gymnasium.Env` komunikujące się z SUMO przez `traci` (obsługa fazy żółtej 3 s, sterowanie głównym węzłem przy pozostawieniu domyślnych programów na węzłach brzegowych).
- `agent.py` – implementacja `QNetwork`, `ReplayBuffer` oraz `DQNAgent` w PyTorch.
- `train.py` – pętla treningowa bez GUI (`sumo`), zapis logów do `results/` i wag do `models/best_model.pt`.
- `evaluate.py` – porównanie Baseline (stałoczasowy program SUMO) vs Agent RL na ustalonym scenariuszu testowym, generowanie wykresów oraz podgląd `--gui` (`sumo-gui`).

## Środowisko i konwencje
- System: Windows, PowerShell, Python 3.12+ w środowisku `venv`.
- Wymagane pełne typowanie (`type hints`) oraz stosowanie `pathlib.Path` do obsługi ścieżek.