"""Wizualizacja wyciętego fragmentu mapy (sieć SUMO) jako obraz PNG: drogi, sygnalizacje, okrąg 750 m."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import sumolib
from matplotlib.collections import LineCollection

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402

DEFAULT_OUT: Path = config.RESULTS_DIR / "map_preview.png"


def plot_map(out: Path = DEFAULT_OUT, net_path: Path = config.NET_PATH) -> None:
    """Rysuje sieć drogową, zaznacza wszystkie sygnalizacje (główna wyróżniona) i obszar o promieniu 750 m."""
    net = sumolib.net.readNet(str(net_path), withInternal=False)
    cx, cy = net.convertLonLat2XY(config.CENTER_LON, config.CENTER_LAT)
    main_id = config.load_main_tls_id()

    fig, ax = plt.subplots(figsize=(11, 11))
    segments = [e.getShape() for e in net.getEdges()]
    widths = [0.6 + 0.5 * e.getLaneNumber() for e in net.getEdges()]
    ax.add_collection(LineCollection(segments, colors="#555555", linewidths=widths, zorder=1))

    ax.add_patch(plt.Circle((cx, cy), config.RADIUS_M, fill=False, ls="--", color="tab:blue",
                            label=f"Promień {config.RADIUS_M:.0f} m"))
    ax.plot(cx, cy, "b+", ms=14, label="Środek (51.1116, 17.0602)", zorder=4)

    first_other = True
    for tls in net.getTrafficLights():
        nodes = [e.getToNode() for e in tls.getEdges()]
        if not nodes:
            continue
        x = sum(n.getCoord()[0] for n in nodes) / len(nodes)
        y = sum(n.getCoord()[1] for n in nodes) / len(nodes)
        if tls.getID() == main_id:
            ax.scatter(x, y, s=220, c="red", edgecolors="black", zorder=5, label="Główna sygnalizacja (agent RL)")
        else:
            ax.scatter(x, y, s=60, c="orange", edgecolors="black", zorder=3,
                       label="Sygnalizacje peryferyjne (domyślne)" if first_other else None)
            first_other = False

    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Plac Grunwaldzki – wycięty fragment sieci SUMO ({len(net.getEdges())} krawędzi)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Punkt wejścia CLI."""
    config.setup_console()
    parser = argparse.ArgumentParser(description="Podgląd wyciętej mapy jako obraz PNG")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    plot_map(args.output)
    print(f"[plot_map] Zapisano obraz: {args.output}")


if __name__ == "__main__":
    main()
