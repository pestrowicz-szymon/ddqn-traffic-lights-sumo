"""Buduje tabele (``tabele/*.tex``) i wykresy (``rys/*.pdf``) do raportu z zamrożonych wyników w ``dane/``.

Uruchomienie z katalogu projektu: ``python raport/przygotuj.py``, a potem kompilacja ``raport/raport.tex``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
DATA, FIGS, TABLES = HERE / "dane", HERE / "rys", HERE / "tabele"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 8.5, "pdf.fonttype": 42})

Column = tuple[str, int]  # (nazwa kolumny w CSV, liczba miejsc po przecinku)
SINGLE: list[tuple[str, str]] = [("random", "Losowe"), ("baseline", "Program SUMO"), ("rl_v1", "RL z etapu 1"),
                                 ("heuristic", "Heurystyka"), ("rl", "RL (nowy)")]
NETWORK: list[tuple[str, str]] = [("random", "Losowe"), ("baseline", "Program SUMO"),
                                  ("tuned", "Program dostrojony"), ("single", "Jeden agent RL"),
                                  ("heuristic", "Heurystyka"), ("independent", "Agenci niezależni"),
                                  ("cooperative", "Agenci widzący sąsiadów")]


def pl(value: float, digits: int) -> str:
    """Liczba z przecinkiem dziesiętnym."""
    return f"{value:.{digits}f}".replace(".", ",")


def write_body(name: str, rows: list[list[str]]) -> None:
    """Zapisuje same wiersze tabeli; nagłówek i podpis są w ``raport.tex``."""
    (TABLES / f"{name}.tex").write_text("".join(" & ".join(r) + r" \\" + "\n" for r in rows), encoding="utf-8")


def results_table(name: str, df: pd.DataFrame, key: str, labels: list[tuple[str, str]], periods: list[float],
                  columns: list[Column]) -> None:
    """Średnie ze scenariuszy: wiersz = metoda, grupa kolumn = poziom ruchu. Najlepsza wartość w kolumnie pogrubiona."""
    means = df.groupby([key, "period"])[[c for c, _ in columns]].mean()
    labels = [(k, t) for k, t in labels if k in set(df[key])]
    rows = [[text] for _, text in labels]
    for period in periods:
        for col, digits in columns:
            values = [np.floor(means.loc[(k, period), col] * 10**digits + 0.5) / 10**digits for k, _ in labels]
            for row, v in zip(rows, values):
                cell = pl(v, digits)
                row.append(rf"\textbf{{{cell}}}" if v == min(values) else cell)
    write_body(name, rows)


def build_tables() -> None:
    """Tabele wyników wszystkich etapów."""
    single_cols: list[Column] = [("mean_wait", 0), ("max_wait", 0), ("J", 2)]
    net_cols: list[Column] = [("mean_wait", 0), ("max_wait", 0), ("stops", 1), ("J", 2)]
    results_table("etap2_test", pd.read_csv(DATA / "etap2_skrzyzowanie.csv"), "policy", SINGLE, [2.5, 1.5, 1.0],
                  single_cols)
    results_table("etap4_test", pd.read_csv(DATA / "etap4_skrzyzowanie.csv"), "policy", SINGLE, [2.5, 1.5, 1.2],
                  single_cols)
    results_table("etap3_siec", pd.read_csv(DATA / "etap3_siec.csv"), "policy", NETWORK, [2.5, 1.5, 1.0], net_cols)
    results_table("etap4_siec", pd.read_csv(DATA / "etap4_siec.csv"), "policy", NETWORK, [2.5, 1.5, 1.2], net_cols)

    heur = pd.read_csv(DATA / "etap3_heurystyka.csv").groupby(["name", "period"]).mean_wait.mean()
    write_body("etap3_heurystyka", [[text] + [pl(heur[(k, p)], 0) for p in (2.5, 1.5, 1.2, 1.0)] for k, text in (
        ("sumo", "Program SUMO wszędzie"), ("main_heur", "Heurystyka tylko na głównym"),
        ("g7_T40_m1.5", "Heurystyka na 11 skrzyżowaniach"))])

    teams = pd.read_csv(DATA / "etap4_zespoly.csv")
    groups = [("Heurystyka", ["heuristic"]),
              ("Niezależni, średnia z 4 treningów", [f"independent_s{i}" for i in range(1, 5)]),
              ("Widzący sąsiadów, średnia z 4 treningów", [f"cooperative_s{i}" for i in range(1, 5)]),
              ("Kara wspólna 10\\%, średnia z 2 treningów", ["wspolna_s1", "wspolna_s2"]),
              ("Niezależni z etapu 3 (1 zespół)", ["stary_niez"]),
              ("Widzący sąsiadów z etapu 3 (1 zespół)", ["stary_sas"])]
    rows = []
    for text, names in groups:
        part = teams[teams.policy.isin(names)].groupby("period")[["mean_wait", "max_wait"]].mean()
        assert set(names) <= set(teams.policy), (text, names)
        rows.append([text] + [pl(part.loc[p, c], 0) for p in (2.5, 1.5, 1.2) for c in ("mean_wait", "max_wait")])
    write_body("etap4_zespoly", rows)

    rows = []
    for text, file, rl in (("Etap 2: główne skrzyżowanie", "etap2_skrzyzowanie", ["rl"]),
                           ("Etap 3: cała sieć", "etap3_zespoly", [f"independent_s{i}" for i in range(1, 5)]),
                           ("Etap 4: główne skrzyżowanie", "etap4_skrzyzowanie", ["rl"]),
                           ("Etap 4: cała sieć", "etap4_zespoly", [f"independent_s{i}" for i in range(1, 5)])):
        df, row = pd.read_csv(DATA / f"{file}.csv"), [text]
        for period in (2.5, 1.5):
            part = df[df.period == period]
            ours, rule = part[part.policy.isin(rl)].mean_wait.mean(), part[part.policy == "heuristic"].mean_wait.mean()
            change = round(100 * (ours / rule - 1))
            row += [pl(ours, 1), pl(rule, 1), f"${change:+d}\\%$" if change else "0\\%"]
        rows.append(row)
    write_body("zysk", rows)

    flows = pd.read_csv(DATA / "etap4_wjazdy.csv")
    flows = flows[flows.groupby("ulica").aut_na_h.transform("min") > 5]
    weights = {"główna": "1", "zbiorcza": "0,4", "osiedlowa": "0,05"}
    rows = []
    for kind, weight in weights.items():
        old, new = (flows[(flows.klasa == kind) & (flows.kiedy == k)].aut_na_h for k in ("przed", "po"))
        rows.append([f"{kind}", weight, str(len(new)), f"{old.min():.0f}--{old.max():.0f}",
                     f"{new.min():.0f}--{new.max():.0f}"])
    write_body("etap4_wjazdy", rows)


def save(fig: plt.Figure, name: str) -> None:
    """Zapisuje wykres jako PDF."""
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_map() -> None:
    """Mapa wycinka: klasy ulic i rola każdej sygnalizacji."""
    import sumolib

    import config
    from network_env import NetworkEnv

    net = sumolib.net.readNet(str(config.NET_PATH), withPrograms=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    style = {"secondary": ("#3c3c3c", 2.0, "ulica główna"), "tertiary": ("#8a8a8a", 1.3, "ulica zbiorcza")}
    used: set[str] = set()
    for edge in net.getEdges():
        color, width, label = style.get(edge.getType().split(".")[-1], ("#cfcfcf", 0.8, "ulica osiedlowa i inne"))
        x, y = zip(*edge.getShape())
        ax.plot(x, y, color=color, lw=width, label=None if label in used else label, solid_capstyle="round")
        used.add(label)
    main = config.load_main_tls_id()
    controlled = {j.id: j.position for j in NetworkEnv(cooperative=False).junctions}
    others = [p for k, p in controlled.items() if k != main]
    rest = [np.mean([c[0].getShape()[-1] for c in t.getConnections()], axis=0) for t in net.getTrafficLights()
            if t.getID() not in controlled]
    ring = {"edgecolors": "white", "linewidths": 1.2, "zorder": 5}
    ax.scatter(*zip(controlled[main]), s=130, color=ORANGE, label="główne skrzyżowanie (etapy 1–4)", **ring)
    ax.scatter(*zip(*others), s=70, color=BLUE, label="pozostałe sterowane (etapy 3–4)", **ring)
    ax.scatter(*zip(*rest), s=45, color="white", edgecolors=MUTED, linewidths=1.2, zorder=5,
               label="jedna faza, bez sterowania")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([1250, 1450], [60, 60], color=INK, lw=1.5)
    ax.text(1350, 80, "200 m", ha="center", fontsize=7)
    handles, names = ax.get_legend_handles_labels()
    streets = ["ulica główna", "ulica zbiorcza", "ulica osiedlowa i inne"]
    order = sorted(range(len(names)), key=lambda i: streets.index(names[i]) if names[i] in streets else len(streets))
    ax.legend([handles[i] for i in order], [names[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, 0.0),
              ncol=2, frameon=False, fontsize=7)
    save(fig, "mapa")


def plot_penalty() -> None:
    """Koszt jednego stojącego auta w funkcji czasu czekania."""
    wait = np.linspace(0, 180, 361)
    curves = [(1 + 0.05 * wait, ORANGE, "etap 1: liniowa"),
              (1 + (np.minimum(wait, 150) / 10) ** 2, BLUE, "etapy 2–4: $T=10$ s, $p=2$"),
              (1 + (np.minimum(wait, 150) / 40) ** 2, AQUA, "heurystyka: $T=40$ s, $p=2$")]
    fig, ax = plt.subplots(figsize=(4.7, 2.5))
    for y, color, label in curves:
        ax.plot(wait, y, color=color, lw=2, label=label)
        i = 240
        ax.plot(wait[i], y[i], "o", color=color, ms=6, mec="white", mew=1.2)
        ax.annotate(f"{y[i]:.0f}", (wait[i], y[i]), textcoords="offset points",
                    xytext=(0, -11 if color == ORANGE else 6), ha="center", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_yticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
    ax.minorticks_off()
    ax.set_xticks(range(0, 181, 30))
    ax.set(xlabel="czas czekania auta [s]", ylabel="koszt na sekundę (skala log.)", xlim=(0, 180), ylim=(0.9, 350))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    save(fig, "kara")


def plot_tuning() -> None:
    """Runda 1 szukania: ocena J w zależności od trzech najbardziej wpływowych parametrów."""
    df = pd.read_csv(DATA / "etap2_strojenie.csv")
    df = df[df["round"] == 1]
    panels = [("wait_exponent", "Wykładnik kary $p$"), ("lr", "Krok uczenia"), ("hidden_dims", "Neurony w każdej z 2 warstw")]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (key, title) in zip(axes, panels):
        values = sorted(df[key].unique(), key=lambda v: int(v.strip("()").split(",")[0]) if isinstance(v, str) else v)
        for i, v in enumerate(values):
            y = df[df[key] == v]["rank"]
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(y)), y, s=14, color=BLUE, alpha=0.55, linewidths=0)
            ax.plot([i - 0.3, i + 0.3], [y.median()] * 2, color=INK, lw=1.8)
            ax.text(i + 0.34, y.median(), pl(y.median(), 2), va="center", fontsize=7)
            print(f"[raport] strojenie {key}={v}: mediana {y.median():.3f}, n={len(y)}")
        names = [v.strip("()").split(",")[0] if isinstance(v, str) else f"{v:g}".replace(".", ",") for v in values]
        ax.set_xticks(range(len(values)), names)
        ax.set_title(title, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.5, len(values) - 0.2)
    ticks = [0.68, 0.72, 0.76, 0.80]
    axes[0].set_yticks(ticks, [pl(t, 2) for t in ticks])
    axes[0].set(ylabel="ocena J (mniej = lepiej)", ylim=(0.665, 0.805))
    print("[raport] poza skalą:", df[df["rank"] > 0.805]["rank"].round(2).tolist())
    fig.tight_layout(w_pad=1.0)
    save(fig, "strojenie")


def plot_learning() -> None:
    """Uczenie zespołów w etapie 4: średnia i rozrzut z 4 treningów na tle heurystyki."""
    fig, ax = plt.subplots(figsize=(5.0, 2.5))
    for kind, color, label in (("independent", BLUE, "niezależni"), ("cooperative", ORANGE, "widzący sąsiadów")):
        runs = [pd.read_csv(DATA / f"uczenie_{kind}_s{i}.csv").set_index("episode").val_J.dropna() for i in range(1, 5)]
        table = pd.concat(runs, axis=1)
        print(f"[raport] uczenie {kind}: {table.mean(axis=1).round(2).to_dict()}")
        ax.fill_between(table.index, table.min(axis=1), table.max(axis=1), color=color, alpha=0.12, lw=0)
        ax.plot(table.index, table.mean(axis=1), color=color, lw=2, label=f"{label} (średnia i zakres z 4 treningów)")
    ax.axhline(1.0, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(201, 1.0, "heurystyka = 1", va="center", fontsize=7.5)
    ticks = [1.0, 1.2, 1.4, 1.6, 1.8]
    ax.set_yticks(ticks, [pl(t, 1) for t in ticks])
    ax.set(xlabel="epizod treningu", ylabel="ocena względem heurystyki", xlim=(20, 200))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "uczenie")


def plot_comparison() -> None:
    """Etap 4, cała sieć, normalny ruch: średnie i najdłuższe czekanie."""
    means = pd.read_csv(DATA / "etap4_siec.csv").query("period == 1.5").groupby("policy")[["mean_wait", "max_wait"]].mean()
    labels = NETWORK[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.1), sharey=True)
    for ax, (col, title) in zip(axes, (("mean_wait", "Średnie czekanie [s]"), ("max_wait", "Najdłuższe czekanie [s]"))):
        values = [means.loc[k, col] for k, _ in labels]
        ax.barh(range(len(labels)), values, height=0.6, color=BLUE)
        for i, v in enumerate(values):
            ax.text(v + max(values) * 0.015, i, f"{v:.0f}", va="center", fontsize=7.5)
        ax.set_title(title, color=INK, loc="left")
        ax.set_yticks(range(len(labels)), [t for _, t in labels])
        ax.tick_params(length=0)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_xlim(0, max(values) * 1.12)
    fig.tight_layout(w_pad=1.5)
    save(fig, "porownanie")


def main() -> None:
    """Buduje wszystkie tabele i wykresy."""
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    for d in (FIGS, TABLES):
        d.mkdir(exist_ok=True)
    build_tables()
    plot_map()
    plot_penalty()
    plot_tuning()
    plot_learning()
    plot_comparison()
    print(f"[raport] Gotowe: {TABLES} i {FIGS}")


if __name__ == "__main__":
    main()
