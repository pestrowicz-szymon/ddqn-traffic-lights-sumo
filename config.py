"""Centralna konfiguracja projektu: ścieżki, geometria obszaru, parametry SUMO i hiperparametry DQN."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Ścieżki
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"
RESULTS_DIR: Path = BASE_DIR / "results"
ROUTES_DIR: Path = DATA_DIR / "routes"

OSM_EXTRACT_PATH: Path = DATA_DIR / "plac_grunwaldzki.osm"
NET_PATH: Path = DATA_DIR / "plac_grunwaldzki.net.xml"
MAIN_TLS_PATH: Path = DATA_DIR / "main_tls.json"

BEST_MODEL_PATH: Path = MODELS_DIR / "best_model.pt"
LAST_MODEL_PATH: Path = MODELS_DIR / "last_model.pt"
TRAINING_LOG_PATH: Path = RESULTS_DIR / "training_log.csv"
TRAINING_CURVE_PATH: Path = RESULTS_DIR / "training_curve.png"
EVAL_PLOT_PATH: Path = RESULTS_DIR / "evaluation_comparison.png"

# ---------------------------------------------------------------------------
# Geometria obszaru (Plac Grunwaldzki, Wrocław)
# ---------------------------------------------------------------------------
CENTER_LAT: float = 51.1116
CENTER_LON: float = 17.0602
RADIUS_M: float = 750.0

_M_PER_DEG_LAT: float = 111_320.0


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
MAX_GREEN_NORM_S: float = 60.0     # normalizacja czasu trwania zielonego do [0, 1]
VEHICLE_LENGTH_M: float = 7.5      # długość + odstęp pojazdu (do normalizacji kolejki)
WAIT_NORM_S: float = 300.0         # normalizacja skumulowanego czasu oczekiwania na pasie

TEST_SEED: int = 9999              # ziarno scenariusza testowego (nieużywane w treningu)
TEST_PERIOD: float = 1.0           # gęstość ruchu w scenariuszu testowym (trudny)
TRAIN_PERIOD_RANGE: tuple[float, float] = (1.0, 1.5)

# Wagi funkcji nagrody: r = -REWARD_SCALE * (w_q * kolejka + w_w * czas_oczekiwania + w_s * zmiana_fazy)
REWARD_W_QUEUE: float = 1.0
REWARD_W_WAIT: float = 0.05
REWARD_W_SWITCH: float = 5.0
REWARD_SCALE: float = 0.01

# ---------------------------------------------------------------------------
# Hiperparametry Double DQN
# ---------------------------------------------------------------------------
LR: float = 5e-4
GAMMA: float = 0.95
BATCH_SIZE: int = 64
BUFFER_SIZE: int = 50_000
MIN_BUFFER_SIZE: int = 1_000       # liczba próbek przed rozpoczęciem uczenia
EPSILON_START: float = 1.0
EPSILON_END: float = 0.05
EPSILON_DECAY: float = 0.99996     # mnożnik epsilon po każdym kroku środowiska
TARGET_UPDATE_FREQ: int = 500      # co ile kroków uczenia synchronizować sieć docelową
HIDDEN_DIMS: tuple[int, ...] = (128, 128)
GRAD_CLIP: float = 10.0

DEFAULT_EPISODES: int = 200
TRAIN_BASE_SEED: int = 1000
BEST_MODEL_WINDOW: int = 5         # okno średniej kroczącej do wyboru najlepszego modelu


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
    for d in (DATA_DIR, MODELS_DIR, RESULTS_DIR, ROUTES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def find_sumo_home() -> Path:
    """Zwraca poprawny katalog SUMO (zmienna ``SUMO_HOME`` lub typowe lokalizacje Windows)."""
    candidates: list[Path] = []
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
    if path:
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
