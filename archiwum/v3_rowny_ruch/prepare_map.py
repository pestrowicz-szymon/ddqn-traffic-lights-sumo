"""Przygotowanie sieci drogowej offline: wycięcie 750 m wokół Placu Grunwaldzkiego z lokalnego pliku OSM,
konwersja ``netconvert`` do formatu SUMO oraz identyfikacja głównej sygnalizacji świetlnej."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import config

ALLOWED_HIGHWAYS: frozenset[str] = frozenset({
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
    "residential", "living_street",
})


def find_source_map(data_dir: Path = config.DATA_DIR) -> Path:
    """Wykrywa plik mapy Dolnego Śląska w katalogu ``data/``."""
    candidates: list[Path] = []
    for pattern in ("*.osm.pbf", "*.osm.bz2", "*.pbf"):
        candidates += sorted(p for p in data_dir.glob(pattern) if p.name != config.OSM_EXTRACT_PATH.name)
    if not candidates:
        raise FileNotFoundError(f"Brak pliku mapy (.osm.pbf/.osm.bz2) w {data_dir}")
    return candidates[0]


def extract_region(source: Path, target: Path, bbox: tuple[float, float, float, float]) -> None:
    """Lokalnie wycina prostokąt ``bbox`` z pliku ``source`` i zapisuje tylko drogi samochodowe.

    Dwa przebiegi: (1) po drogach – wyznaczenie odcinków leżących w bbox, (2) po węzłach – zapis
    węzłów (wraz ze znacznikami, np. ``highway=traffic_signals``). Drogi opuszczające prostokąt są
    przycinane i dzielone na ciągłe odcinki wewnątrz niego.
    """
    import osmium  # import lokalny – ciężka zależność potrzebna tylko tutaj

    min_lon, min_lat, max_lon, max_lat = bbox

    def inside(loc: "osmium.osm.Location") -> bool:
        return loc.valid() and min_lon <= loc.lon <= max_lon and min_lat <= loc.lat <= max_lat

    segments: list[tuple[int, list[int], dict[str, str]]] = []
    node_ids: set[int] = set()

    print("[prepare_map] Przebieg 1/2: wyszukiwanie dróg w obszarze...")
    fp = (osmium.FileProcessor(str(source))
          .with_locations()
          .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
          .with_filter(osmium.filter.KeyFilter("highway")))
    for way in fp:
        tags = way.tags
        if tags.get("highway") not in ALLOWED_HIGHWAYS:
            continue
        if tags.get("access") in ("no", "private") and tags.get("motor_vehicle") not in ("yes", "designated"):
            continue
        current: list[int] = []
        runs: list[list[int]] = []
        for n in way.nodes:
            try:
                ok = inside(n.location)
            except osmium.InvalidLocationError:
                ok = False
            if ok:
                current.append(n.ref)
            else:
                if len(current) >= 2:
                    runs.append(current)
                current = []
        if len(current) >= 2:
            runs.append(current)
        keep = {k: v for k, v in tags}
        for i, run in enumerate(runs):
            segments.append((way.id * 100 + i, run, keep))
            node_ids.update(run)

    print(f"[prepare_map] Znaleziono {len(segments)} odcinków dróg, {len(node_ids)} węzłów.")
    if not segments:
        raise RuntimeError("W wybranym obszarze nie znaleziono żadnych dróg.")

    print("[prepare_map] Przebieg 2/2: zapis węzłów i dróg do pliku OSM...")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    writer = osmium.SimpleWriter(str(target))
    try:
        node_fp = (osmium.FileProcessor(str(source), osmium.osm.NODE)
                   .with_filter(osmium.filter.IdFilter(node_ids)))
        written = 0
        for node in node_fp:
            writer.add_node(node)
            written += 1
        print(f"[prepare_map] Zapisano {written} węzłów.")
        for wid, refs, tags in segments:
            writer.add_way(osmium.osm.mutable.Way(id=wid, nodes=refs, tags=tags))
    finally:
        writer.close()


def run_netconvert(osm_path: Path, net_path: Path) -> None:
    """Konwertuje wycinek OSM na sieć SUMO przy użyciu ``netconvert``."""
    cmd = [
        config.sumo_tool("netconvert"),
        "--osm-files", str(osm_path),
        "--output-file", str(net_path),
        "--geometry.remove", "--ramps.guess", "--junctions.join",
        "--tls.discard-simple", "--tls.join", "--tls.guess-signals", "--tls.join-dist", "60",
        "--keep-edges.by-vclass", "passenger",
        "--remove-edges.isolated",
        "--no-warnings",
    ]
    print("[prepare_map] Uruchamianie netconvert...")
    subprocess.run(cmd, check=True)


def fix_lane_traps(net_path: Path = config.NET_PATH, edges: tuple[str, ...] = config.LANE_TRAP_EDGES) -> None:
    """Usuwa pułapki: odcinki krótsze od auta, na których każdy pas prowadzi gdzie indziej.

    Nie ma na nich miejsca na zmianę pasa, więc dwa auta na "złych" pasach blokowały się nawzajem na stałe i
    korkowały okolicę (w ok. 3% przebiegów, przy każdym sterowaniu). Po poprawce każdy pas prowadzi wszędzie.
    """
    import sumolib

    net = sumolib.net.readNet(str(net_path))
    rows = []
    for edge_id in edges:
        edge = net.getEdge(edge_id)
        for out in edge.getOutgoing():
            last = out.getLaneNumber() - 1
            rows += [f'    <connection from="{edge_id}" to="{out.getID()}" fromLane="{i}" toLane="{min(i, last)}"/>'
                     for i in range(edge.getLaneNumber())]
    patch = net_path.with_name("poprawki.con.xml")
    patch.write_text("<connections>\n" + "\n".join(rows) + "\n</connections>\n", encoding="utf-8")
    target = net_path.with_name("poprawiona.net.xml")
    subprocess.run([config.sumo_tool("netconvert"), "--sumo-net-file", str(net_path), "--connection-files", str(patch),
                    "--output-file", str(target), "--no-warnings"], check=True)
    target.replace(net_path)
    patch.unlink()
    print(f"[prepare_map] Poprawiono pasy na {len(edges)} odcinkach.")


def list_tls(net_path: Path = config.NET_PATH) -> list[dict[str, object]]:
    """Zwraca listę sygnalizacji z siecią: id, pozycja (x, y), liczba kontrolowanych połączeń i odległość od centrum."""
    import sumolib

    net = sumolib.net.readNet(str(net_path), withPrograms=True)
    cx, cy = net.convertLonLat2XY(config.CENTER_LON, config.CENTER_LAT)
    result: list[dict[str, object]] = []
    for tls in net.getTrafficLights():
        nodes = [e.getToNode() for e in tls.getEdges()]
        if nodes:
            x = sum(n.getCoord()[0] for n in nodes) / len(nodes)
            y = sum(n.getCoord()[1] for n in nodes) / len(nodes)
        else:
            x, y = cx, cy
        result.append({
            "tls_id": tls.getID(),
            "x": x, "y": y,
            "links": len(tls.getConnections()),
            "dist_m": float(((x - cx) ** 2 + (y - cy) ** 2) ** 0.5),
        })
    result.sort(key=lambda d: float(d["dist_m"]))  # type: ignore[arg-type]
    return result


def find_main_tls(net_path: Path = config.NET_PATH) -> str:
    """Identyfikuje główną sygnalizację – najbliższą punktowi (51.1116, 17.0602)."""
    tls_list = list_tls(net_path)
    if not tls_list:
        raise RuntimeError("W sieci nie znaleziono żadnych sygnalizacji świetlnych.")
    print(f"[prepare_map] Znaleziono {len(tls_list)} sygnalizacji:")
    for t in tls_list:
        print(f"    {t['tls_id']:<40} połączeń: {t['links']:>3}  odległość od centrum: {t['dist_m']:7.1f} m")
    main = tls_list[0]
    print(f"[prepare_map] Główna sygnalizacja: {main['tls_id']} ({main['dist_m']:.1f} m od centrum)")
    return str(main["tls_id"])


def main() -> None:
    """Punkt wejścia: wycięcie mapy, konwersja i zapis identyfikatora głównej sygnalizacji."""
    config.setup_console()
    config.ensure_dirs()
    t0 = time.time()
    source = find_source_map()
    print(f"[prepare_map] Plik źródłowy: {source.name}")
    print(f"[prepare_map] Obszar (min_lon, min_lat, max_lon, max_lat): {config.BBOX}")
    extract_region(source, config.OSM_EXTRACT_PATH, config.BBOX)
    run_netconvert(config.OSM_EXTRACT_PATH, config.NET_PATH)
    fix_lane_traps()
    tls_id = find_main_tls(config.NET_PATH)
    config.MAIN_TLS_PATH.write_text(json.dumps({"tls_id": tls_id}, ensure_ascii=False), encoding="utf-8")
    print(f"[prepare_map] Gotowe w {time.time() - t0:.1f} s. Zapisano {config.NET_PATH.name} i {config.MAIN_TLS_PATH.name}.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[prepare_map] BŁĄD: {exc}", file=sys.stderr)
        raise
