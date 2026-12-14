"""Generator ruchu drogowego: wywołuje ``randomTrips.py`` z pakietu SUMO dla zadanego ziarna losowości."""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
from pathlib import Path

import config


def generate_routes(seed: int, period: float = 1.25, end_time: int = config.EPISODE_LENGTH_S,
                    output: Path | None = None, net_path: Path = config.NET_PATH) -> Path:
    """Generuje plik tras ``.rou.xml`` dla danego ziarna i okresu generowania pojazdów.

    Args:
        seed: ziarno losowości (różne ziarno = inny rozkład ruchu).
        period: co ile sekund pojawia się nowy pojazd (mniejsza wartość = większy ruch).
        end_time: czas generowania pojazdów [s].
        output: docelowa ścieżka ``.rou.xml`` (domyślnie ``data/routes/routes_<seed>.rou.xml``).
        net_path: ścieżka do sieci SUMO.

    Returns:
        Ścieżka do wygenerowanego pliku tras.
    """
    config.ensure_dirs()
    sumo_home = config.find_sumo_home()
    out = output or config.ROUTES_DIR / f"routes_{seed}.rou.xml"
    trips = out.with_suffix("").with_suffix(".trips.xml")
    cmd = [
        sys.executable, str(sumo_home / "tools" / "randomTrips.py"),
        "-n", str(net_path),
        "-o", str(trips),
        "-r", str(out),
        "-b", "0", "-e", str(end_time),
        "-p", f"{period:.3f}",
        "--seed", str(seed),
        "--vehicle-class", "passenger",
        "--prefix", "veh",
        "--fringe-factor", "100",
        "--min-distance", "300",
        "--trip-attributes", 'departLane="best" departSpeed="max"',
        "--validate",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not out.exists():
        raise RuntimeError(f"randomTrips.py zakończył się błędem:\n{result.stdout}\n{result.stderr}")
    trips.unlink(missing_ok=True)
    return out


def scenario(seed: int, period: float, length: int | None = None) -> Path:
    """Zwraca plik tras z puli scenariuszy, generując go tylko za pierwszym razem.

    Plik powstaje pod nazwą tymczasową i dopiero gotowy dostaje docelową, więc równoległe treningi
    nigdy nie wczytają pliku zapisanego do połowy.
    """
    length = length or config.EPISODE_LENGTH_S
    out = config.POOL_DIR / f"s{seed}_p{period:.2f}_t{length}.rou.xml"
    if not out.exists():
        tmp = config.POOL_DIR / f"tmp{os.getpid()}_{out.name}"
        generate_routes(seed, period, end_time=length, output=tmp)
        try:
            tmp.replace(out)
        except PermissionError:  # inny proces zdążył utworzyć ten sam plik i już go czyta
            tmp.unlink(missing_ok=True)
    return out


def train_scenario(episode: int, period_range: tuple[float, float] = config.TRAIN_PERIOD_RANGE) -> tuple[int, float]:
    """Zwraca ``(ziarno, period)`` epizodu treningowego. Ten sam numer epizodu = zawsze ten sam ruch."""
    seed = config.TRAIN_BASE_SEED + episode
    return seed, round(random.Random(seed).uniform(*period_range), 2)


def main() -> None:
    """Interfejs CLI do ręcznego generowania pliku tras."""
    config.setup_console()
    parser = argparse.ArgumentParser(description="Generator ruchu SUMO (randomTrips.py)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--period", type=float, default=1.25)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    path = generate_routes(args.seed, args.period, output=args.output)
    print(f"[traffic_generator] Zapisano trasy: {path}")


if __name__ == "__main__":
    main()
