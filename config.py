"""Centralna konfiguracja projektu: ścieżki, geometria obszaru, parametry SUMO i hiperparametry DQN."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Ścieżki
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"
RESULTS_DIR: Path = BASE_DIR / "results"
ROUTES_DIR: Path = DATA_DIR / "routes"
POOL_DIR: Path = ROUTES_DIR / "pula"          # gotowe scenariusze ruchu (wspólne dla wszystkich treningów)
TUNING_DIR: Path = RESULTS_DIR / "strojenie"  # wyniki automatycznego szukania wag (tune.py)
LEGACY_MODEL_PATH: Path = BASE_DIR / "archiwum" / "v1_nagroda_liniowa" / "models" / "best_model.pt"

OSM_EXTRACT_PATH: Path = DATA_DIR / "plac_grunwaldzki.osm"
NET_PATH: Path = DATA_DIR / "plac_grunwaldzki.net.xml"
MAIN_TLS_PATH: Path = DATA_DIR / "main_tls.json"

BEST_PARAMS_PATH: Path = MODELS_DIR / "best_params.json"
BEST_MODEL_PATH: Path = MODELS_DIR / "best_model.pt"
LAST_MODEL_PATH: Path = MODELS_DIR / "last_model.pt"
TRAINING_LOG_PATH: Path = RESULTS_DIR / "training_log.csv"
TRAINING_CURVE_PATH: Path = RESULTS_DIR / "training_curve.png"
EVAL_PLOT_PATH: Path = RESULTS_DIR / "evaluation_comparison.png"
EVAL_TABLE_PATH: Path = RESULTS_DIR / "evaluation.csv"
NET_MODEL_PATHS: dict[str, Path] = {"independent": MODELS_DIR / "siec_niezalezni.pt",
                                    "cooperative": MODELS_DIR / "siec_wspolpraca.pt"}
NET_TUNING_DIR: Path = RESULTS_DIR / "strojenie_sieci"
NET_EVAL_TABLE_PATH: Path = RESULTS_DIR / "siec_porownanie.csv"
NET_EVAL_PLOT_PATH: Path = RESULTS_DIR / "siec_porownanie.png"

# ---------------------------------------------------------------------------
# Geometria obszaru (Plac Grunwaldzki, Wrocław)
# ---------------------------------------------------------------------------
CENTER_LAT: float = 51.1116
CENTER_LON: float = 17.0602
RADIUS_M: float = 750.0

_M_PER_DEG_LAT: float = 111_320.0

# Odcinki krótsze od auta, na których pasy prowadzą w różne strony (naprawia je prepare_map.fix_lane_traps).
LANE_TRAP_EDGES: tuple[str, ...] = ("2254879200#2", "30202686300#0")


def compute_bbox(lat: float = CENTER_LAT, lon: float = CENTER_LON,
                 radius_m: float = RADIUS_M) -> tuple[float, float, float, float]:
    """Zwraca prostokąt ``(min_lon, min_lat, max_lon, max_lat)`` o połowie boku ``radius_m``."""
    d_lat = radius_m / _M_PER_DEG_LAT
    d_lon = radius_m / (_M_PER_DEG_LAT * math.cos(math.radians(lat)))
    return lon - d_lon, lat - d_lat, lon + d_lon, lat + d_lat


BBOX: tuple[float, float, float, float] = compute_bbox()

# ---------------------------------------------------------------------------
# Parametry symulacji SUMO
# ---------------------------------------------------------------------------
EPISODE_LENGTH_S: int = 3600       # czas trwania epizodu [s]
DELTA_TIME_S: int = 5              # krok decyzyjny agenta [s]
YELLOW_TIME_S: int = 3             # czas fazy żółtej [s]
MIN_GREEN_TIME_S: int = 10         # minimalny czas trwania fazy zielonej [s]
MAX_RED_S: int = 90                # wlot ze stojącymi autami musi po tym czasie dostać zielone (reguła bezpieczeństwa) [s]
MAX_GREEN_NORM_S: float = 60.0     # normalizacja czasu trwania zielonego do [0, 1]
VEHICLE_LENGTH_M: float = 7.5      # długość + odstęp pojazdu (do normalizacji kolejki)

# Strefa obserwacji: same pasy wlotowe bywają bardzo krótkie (9 i 14 m), dlatego agent widzi też auta
# na odcinkach prowadzących do skrzyżowania, do tej odległości od linii zatrzymania.
ZONE_LENGTH_M: float = 150.0
STOP_SPEED_MPS: float = 0.1        # poniżej tej prędkości auto uznajemy za stojące
QUEUE_NORM: float = 40.0           # normalizacja liczby aut na jednym wlocie (w całej strefie)
WAIT_CAP_S: float = 150.0          # limit czasu czekania jednego auta w koszcie (zator nie zalewa pamięci ogromnymi karami)

# Sterowanie wszystkimi skrzyżowaniami (network_env.py)
NEIGHBOUR_RANGE_M: float = 600.0   # z tej odległości skrzyżowania widzą nadjeżdżające auta i sąsiadów
MAX_PHASES: int = 6                # największa liczba faz na jednym skrzyżowaniu w wycinku
EXIT_FULL: float = 0.7             # heurystyka nie wpuszcza aut na odcinek zapełniony powyżej tego poziomu
NET_TRAIN_PERIOD_RANGE: tuple[float, float] = (1.2, 2.5)
NET_BUFFER_SIZE: int = 20_000      # na jednego agenta
NET_COST_FLOOR: float = 20.0       # dolna granica skali nagrody: chroni agentów na prawie pustych skrzyżowaniach
NET_VALIDATION_SCENARIOS: tuple[tuple[int, float], ...] = ((7201, 1.2), (7202, 1.2), (7203, 1.35),
                                                           (7204, 1.5), (7205, 1.5), (7206, 2.2))
NET_TEST_SEEDS: tuple[int, ...] = tuple(range(9301, 9311))  # nieużywane w treningu ani przy doborze ustawień
NET_TEST_PERIODS: tuple[float, ...] = (1.5, 2.5, 1.2)

# Ile aut wjeżdża i wyjeżdża ulicą na brzegu mapy, w przeliczeniu na jeden pas (ulica główna = 1). To założenie, a nie
# pomiar: miasto nie publikuje liczby aut na godzinę dla tych ulic. Zmiana wag tworzy nowe pliki ruchu.
STREET_WEIGHTS: dict[str, float] = {"secondary": 1.0, "tertiary": 0.4}
SIDE_STREET_WEIGHT: float = 0.05   # ulice osiedlowe, dojazdowe, strefa zamieszkania i wyjazdy z parkingów
TUNED_PROGRAM_SEED: int = 7401     # ruch, do którego dostrajany jest program stałoczasowy w evaluate_network.py

# Scenariusze ruchu. "period" = co ile sekund pojawia się nowe auto (mniejsza wartość = większy ruch).
# Przy period=1.0 jednopasmowa ulica z zachodu dostaje ponad 1000 aut/h, a przepuszcza ok. 650, więc korek powstaje przy
# każdym sterowaniu. Dlatego najtrudniejszy poziom w treningu i testach to 1.2.
TRAIN_PERIOD_RANGE: tuple[float, float] = (1.4, 2.5)
TRAIN_BASE_SEED: int = 1000
# Walidacja pomija period < 1.5: na granicy zakorkowania ten sam agent na tym samym ruchu dostaje wyniki różniące
# się nawet 7 razy, więc taki sprawdzian mierzyłby szczęście, a nie jakość sterowania.
VALIDATION_SCENARIOS: tuple[tuple[int, float], ...] = ((7002, 1.5), (7003, 1.5), (7006, 1.5),
                                                       (7005, 1.75), (7007, 1.75), (7004, 2.0))
TEST_SEEDS: tuple[int, ...] = tuple(range(9401, 9411))        # nieużywane w treningu, szukaniu wag ani doborze MAX_RED_S
TEST_PERIODS: tuple[float, ...] = (1.5, 2.5, 1.2)             # główny, lekki, przeciążenie
TEST_SEED: int = 9999              # scenariusz pokazowy w GUI
TEST_PERIOD: float = 1.5

# ---------------------------------------------------------------------------
# Nagroda i hiperparametry Double DQN (zestaw strojony przez tune.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Params:
    """Wagi nagrody i hiperparametry jednego treningu. Zapisywane razem z modelem.

    Koszt jednego auta w każdej sekundzie: ``1 + (min(czas_czekania, WAIT_CAP_S) / wait_threshold_s) ** wait_exponent``.
    Wykładnik > 1 sprawia, że jedno auto czekające bardzo długo waży więcej niż wiele aut czekających krótko.
    """

    wait_threshold_s: float = 20.0   # po tylu sekundach czekania auto kosztuje dwa razy tyle co świeżo przybyłe
    wait_exponent: float = 2.0       # jak szybko rośnie kara za długie czekanie (1 = liniowo)
    switch_penalty: float = 0.1      # kara za zmianę fazy (1 = typowy koszt 5 s przy programie stałoczasowym)
    lr: float = 5e-4
    gamma: float = 0.95              # dyskonto na 5 s symulacji
    hidden_dims: tuple[int, ...] = (128, 128)
    reward_scale: float = 1.0        # wyznaczana automatycznie w train.py (koszt programu stałoczasowego -> 1)

    def to_dict(self) -> dict[str, Any]:
        """Zwraca parametry jako słownik gotowy do zapisu w JSON."""
        return {**asdict(self), "hidden_dims": list(self.hidden_dims)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Params:
        """Odtwarza parametry ze słownika."""
        return cls(**{**d, "hidden_dims": tuple(d["hidden_dims"])})


BATCH_SIZE: int = 64
BUFFER_SIZE: int = 50_000
MIN_BUFFER_SIZE: int = 1_000       # liczba próbek przed rozpoczęciem uczenia
EPSILON_START: float = 1.0
EPSILON_END: float = 0.05
EPSILON_DECAY: float = 0.9997      # mnożnik epsilon po każdej decyzji (0.05 po ok. 10 tys. decyzji, ~25 epizodów)
TARGET_UPDATE_FREQ: int = 500      # co ile kroków uczenia synchronizować sieć docelową
GRAD_CLIP: float = 10.0
AVERAGING_RATE: float = 0.0005     # tempo uśredniania wag sieci używanej do sterowania (ok. 5 ostatnich epizodów)

DEFAULT_EPISODES: int = 200
VALIDATE_EVERY: int = 10           # co ile epizodów sprawdzać agenta na scenariuszach walidacyjnych
VALIDATE_FROM: int = 20            # wcześniej agent powoduje zatory, a sprawdzian trwa długo i nic nie wnosi


# ---------------------------------------------------------------------------
# Funkcje pomocnicze
# ---------------------------------------------------------------------------
def setup_console() -> None:
    """Ustawia kodowanie UTF-8 w konsoli (polskie znaki w logach na Windows)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    try:
        find_sumo_home()  # naprawia zmienną SUMO_HOME dla procesów potomnych
    except FileNotFoundError:
        pass


def ensure_dirs() -> None:
    """Tworzy katalogi wynikowe, jeśli nie istnieją."""
    for d in (DATA_DIR, MODELS_DIR, RESULTS_DIR, ROUTES_DIR, POOL_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _pip_sumo_home() -> Path | None:
    """Katalog SUMO zainstalowanego przez ``pip install eclipse-sumo`` (lub ``None``)."""
    spec = importlib.util.find_spec("sumo")
    home = Path(spec.origin).parent if spec is not None and spec.origin else None
    return home if home is not None and (home / "tools" / "randomTrips.py").exists() else None


def find_sumo_home() -> Path:
    """Zwraca poprawny katalog SUMO: pakiet ``eclipse-sumo``, zmienna ``SUMO_HOME`` lub typowe lokalizacje Windows.

    Pakiet z pip ma pierwszeństwo, bo jego wersja jest zgodna z resztą środowiska.
    """
    pip_home = _pip_sumo_home()
    candidates: list[Path] = [pip_home] if pip_home else []
    env = os.environ.get("SUMO_HOME")
    if env:
        candidates.append(Path(env))
    candidates += [
        Path(r"C:\Program Files (x86)\SUMO"),
        Path(r"C:\Program Files\SUMO"),
        Path(r"C:\Program Files (x86)\Eclipse\Sumo"),
        Path(r"C:\Program Files\Eclipse\Sumo"),
    ]
    for c in candidates:
        if (c / "tools" / "randomTrips.py").exists():
            os.environ["SUMO_HOME"] = str(c)
            return c
    raise FileNotFoundError("Nie znaleziono instalacji SUMO (ustaw poprawną zmienną SUMO_HOME).")


def sumo_binary(gui: bool = False) -> str:
    """Zwraca ścieżkę do ``sumo`` lub ``sumo-gui``."""
    name = "sumo-gui" if gui else "sumo"
    path = shutil.which(name)
    if path and _pip_sumo_home() is None:
        return path
    exe = find_sumo_home() / "bin" / f"{name}.exe"
    if exe.exists():
        return str(exe)
    raise FileNotFoundError(f"Nie znaleziono pliku wykonywalnego: {name}")


def sumo_tool(name: str) -> str:
    """Zwraca ścieżkę do narzędzia SUMO z katalogu ``bin`` (np. ``netconvert``)."""
    path = shutil.which(name)
    if path:
        return path
    exe = find_sumo_home() / "bin" / f"{name}.exe"
    if exe.exists():
        return str(exe)
    raise FileNotFoundError(f"Nie znaleziono narzędzia SUMO: {name}")


def load_main_tls_id() -> str:
    """Wczytuje identyfikator głównej sygnalizacji zapisany przez ``prepare_map.py``."""
    if not MAIN_TLS_PATH.exists():
        raise FileNotFoundError(f"Brak pliku {MAIN_TLS_PATH} – uruchom najpierw `python prepare_map.py`.")
    return str(json.loads(MAIN_TLS_PATH.read_text(encoding="utf-8"))["tls_id"])


def load_params(path: Path = BEST_PARAMS_PATH) -> Params:
    """Wczytuje parametry znalezione przez ``tune.py`` (lub domyślne, gdy pliku jeszcze nie ma)."""
    return Params.from_dict(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else Params()
