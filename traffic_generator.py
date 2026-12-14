"""Generator ruchu drogowego: wywołuje ``randomTrips.py`` z pakietu SUMO dla zadanego ziarna losowości."""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import tempfile
import zlib
from functools import lru_cache
from pathlib import Path

import sumolib

import config


def traffic_tag() -> str:
    """Krótki znacznik wag ulic. Trafia do nazw plików, więc po zmianie wag nikt nie użyje starego ruchu."""
    weights = (sorted(config.STREET_WEIGHTS.items()), config.SIDE_STREET_WEIGHT)
    return f"{zlib.crc32(repr(weights).encode()):08x}"[:6]


@lru_cache(maxsize=1)
def street_weights(net_path: Path = config.NET_PATH) -> tuple[dict[str, float], dict[str, float]]:
    """Zwraca wagi ``(wjazdów, wyjazdów)`` ulic na brzegu mapy: waga klasy ulicy razy liczba pasów."""
    sources: dict[str, float] = {}
    sinks: dict[str, float] = {}
    for edge in sumolib.net.readNet(str(net_path)).getEdges():
        if not edge.allows("passenger"):
            continue
        street_class = edge.getType().removeprefix("highway.").removesuffix("_link")
        weight = config.STREET_WEIGHTS.get(street_class, config.SIDE_STREET_WEIGHT) * edge.getLaneNumber()
        if edge.is_fringe(edge.getIncoming()):
            sources[edge.getID()] = weight
        if edge.is_fringe(edge.getOutgoing()):
            sinks[edge.getID()] = weight
    return sources, sinks


def _write_weights(path: Path, weights: dict[str, float]) -> None:
    """Zapisuje wagi ulic w formacie czytanym przez ``randomTrips.py --weights-prefix``."""
    rows = "\n".join(f'        <edge id="{edge}" value="{value:.4f}"/>' for edge, value in weights.items())
    path.write_text(f'<edgedata>\n    <interval id="wagi" begin="0" end="10">\n{rows}\n    </interval>\n</edgedata>\n',
                    encoding="utf-8")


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
    sources, sinks = street_weights(net_path)
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "wagi"
        _write_weights(prefix.with_suffix(".src.xml"), sources)
        _write_weights(prefix.with_suffix(".dst.xml"), sinks)
        _run_random_trips(sumo_home, net_path, trips, out, seed, period, end_time, prefix)
    trips.unlink(missing_ok=True)
    return out


def _run_random_trips(sumo_home: Path, net_path: Path, trips: Path, out: Path, seed: int, period: float,
                      end_time: int, weights_prefix: Path) -> None:
    """Uruchamia ``randomTrips.py``: losuje wjazd i wyjazd każdego auta zgodnie z wagami ulic."""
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
        "--weights-prefix", str(weights_prefix),
        "--min-distance", "300",
        "--trip-attributes", 'departLane="best" departSpeed="max"',
        "--validate",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not out.exists():
        raise RuntimeError(f"randomTrips.py zakończył się błędem:\n{result.stdout}\n{result.stderr}")


def scenario(seed: int, period: float, length: int | None = None) -> Path:
    """Zwraca plik tras z puli scenariuszy, generując go tylko za pierwszym razem.

    Plik powstaje pod nazwą tymczasową i dopiero gotowy dostaje docelową, więc równoległe treningi
    nigdy nie wczytają pliku zapisanego do połowy.
    """
    length = length or config.EPISODE_LENGTH_S
    out = config.POOL_DIR / f"s{seed}_p{period:.2f}_t{length}_{traffic_tag()}.rou.xml"
    if not out.exists():
        tmp = config.POOL_DIR / f"tmp{os.getpid()}_{out.name}"
        generate_routes(seed, period, end_time=length, output=tmp)
        try:
            tmp.replace(out)
        except PermissionError:  # inny proces zdążył utworzyć ten sam plik i już go czyta
            tmp.unlink(missing_ok=True)
    return out


def tuned_program(period: float) -> Path:
    """Zwraca plik programów stałoczasowych dostrojonych do ruchu metodą Webstera (``tlsCycleAdaptation.py`` z SUMO).

    Długości zielonego wynikają z ruchu o tym samym natężeniu, ale z innego ziarna niż scenariusze testowe.
    """
    out = config.POOL_DIR / f"webster_p{period:.2f}_{traffic_tag()}.add.xml"
    if not out.exists():
        tmp = config.POOL_DIR / f"tmp{os.getpid()}_{out.name}"
        cmd = [sys.executable, str(config.find_sumo_home() / "tools" / "tlsCycleAdaptation.py"),
               "-n", str(config.NET_PATH), "-r", str(scenario(config.TUNED_PROGRAM_SEED, period)), "-o", str(tmp),
               "-b", "0", "-y", str(config.YELLOW_TIME_S), "-g", "5", "--min-cycle", "40", "--max-cycle", "120", "-R"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0 or not tmp.exists():
            raise RuntimeError(f"tlsCycleAdaptation.py zakończył się błędem:\n{result.stdout}\n{result.stderr}")
        tmp.replace(out)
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
