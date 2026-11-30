"""Read the Exercise 3 routes.zip; provide a clearly labeled offline demo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import io
import json
import re
import unicodedata
from math import asin, cos, radians, sin, sqrt
from pathlib import PurePosixPath
from zipfile import ZipFile, ZIP_DEFLATED, is_zipfile

import numpy as np


@dataclass(frozen=True)
class TSPData:
    names: tuple[str, ...]
    coordinates: dict[str, tuple[float, float]]  # longitude, latitude
    distances: np.ndarray  # road distances in km, or straight-line DEMO distances
    shapes: dict[tuple[int, int], tuple[tuple[float, float], ...]]
    is_demo: bool


# These approximate city coordinates are used ONLY when the official dataset is missing.
DEMO_CITIES = {
    "Graz": (15.4395, 47.0707),
    "Vienna": (16.3738, 48.2082),
    "Linz": (14.2858, 48.3069),
    "Salzburg": (13.0550, 47.8095),
    "Klagenfurt": (14.3053, 46.6247),
    "Innsbruck": (11.4041, 47.2692),
}



def load_local_routes(project_root: Path) -> tuple[bytes | None, str | None]:
    """Auto-load official data from either data/routes.zip or extracted data/routes/.

    This is the local filesystem counterpart to Streamlit's ZIP uploader.
    Returns (bytes_for_existing_zip_parser, human_readable_source).
    """
    data_dir = Path(project_root) / "data"

    # Prefer the original archive when it is present.
    candidates = [data_dir / "routes.zip", data_dir / "routes", data_dir / "routes" / "routes.zip"]
    folder = data_dir / "routes"
    if folder.is_dir():
        candidates.extend(sorted(folder.rglob("*.zip")))

    seen = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if path.is_file():
            if not is_zipfile(path):
                raise ValueError(f"Local file is not a valid ZIP archive: {path}")
            return path.read_bytes(), str(path.relative_to(project_root))

    # Handle a folder extracted from routes.zip. Preserve relative paths inside
    # the in-memory archive so the existing ZIP-based parser can be reused.
    for folder in [data_dir / "routes", data_dir]:
        if not folder.is_dir():
            continue
        json_files = [path for path in folder.rglob("*.json") if path.is_file()]
        coords = [path for path in json_files if path.name.casefold() == "city_coordinates.json"]
        routes = [path for path in json_files if path.name.casefold().startswith("route_")]
        if not coords or not routes:
            continue
        output = io.BytesIO()
        with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
            for path in [*coords[:1], *[p for p in json_files if p.name.casefold() == "routes_summary.json"][:1], *routes]:
                archive.write(path, arcname=path.relative_to(folder).as_posix())
        return output.getvalue(), str(folder.relative_to(project_root)) + "/ (extracted)"

    return None, None

def _haversine_km(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    """Great-circle distance between coordinates (longitude, latitude)."""
    lon1, lat1 = map(radians, point_a)
    lon2, lat2 = map(radians, point_b)
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 6371.0088 * 2 * asin(min(1.0, sqrt(a)))


def demo_tsp(names: tuple[str, ...] | None = None) -> TSPData:
    """Demonstrate the algorithm without silently pretending to have road data."""
    chosen = names or tuple(DEMO_CITIES)
    if any(n not in DEMO_CITIES for n in chosen):
        raise ValueError("Unknown demo city.")
    coords = {n: DEMO_CITIES[n] for n in chosen}
    size = len(chosen)
    distances = np.zeros((size, size), dtype=float)
    shapes = {}
    for i in range(size):
        for j in range(i + 1, size):
            distances[i, j] = distances[j, i] = _haversine_km(coords[chosen[i]], coords[chosen[j]])
            shapes[i, j] = (coords[chosen[i]], coords[chosen[j]])
    return TSPData(tuple(chosen), coords, distances, shapes, is_demo=True)


def _coordinates_json(zip_file: ZipFile) -> dict:
    filenames = [n for n in zip_file.namelist() if PurePosixPath(n).name.lower() == "city_coordinates.json"]
    if not filenames:
        raise ValueError("routes.zip must contain city_coordinates.json.")
    return json.loads(zip_file.read(filenames[0]).decode("utf-8-sig"))


def _parse_coordinates(data: dict) -> dict[str, tuple[float, float]]:
    """The lecturer's file uses {city: [longitude, latitude]}."""
    result = {}
    for name, value in data.items():
        if isinstance(value, dict):
            lon = value.get("lon", value.get("longitude"))
            lat = value.get("lat", value.get("latitude"))
            if lon is None or lat is None:
                raise ValueError(f"Missing coordinates for {name}.")
        elif isinstance(value, (list, tuple)) and len(value) >= 2:
            lon, lat = value[:2]
        else:
            raise ValueError(f"Unknown coordinate format for {name}.")
        result[str(name)] = (float(lon), float(lat))
    return result


def available_cities(zip_bytes: bytes) -> list[str]:
    """Read just city_coordinates.json, not hundreds of road geometries."""
    try:
        with ZipFile(io.BytesIO(zip_bytes)) as f:
            return sorted(_parse_coordinates(_coordinates_json(f)))
    except (OSError, KeyError, json.JSONDecodeError) as err:
        raise ValueError("Could not read the city coordinates from routes.zip.") from err


def _route_geometry(data: dict) -> tuple[tuple[float, float], ...]:
    """Extract a GeoJSON LineString containing a real road polyline."""
    geometry = data["features"][0]["geometry"] if "features" in data else data["geometry"]
    kind = geometry.get("type", "LineString")
    if kind == "LineString":
        points = geometry["coordinates"]
    elif kind == "MultiLineString":
        points = [point for part in geometry["coordinates"] for point in part]
    else:
        raise ValueError(f"Unsupported GeoJSON geometry: {kind}")
    if len(points) < 2:
        raise ValueError("A road route must contain at least two coordinates.")
    return tuple((float(p[0]), float(p[1])) for p in points)


def _route_key(name: str) -> str:
    """Normalize city-pair filenames: spaces/underscores/punctuation are equivalent.

    Example: Bruck an der Mur <-> Bruck_an_der_Mur.
    Only normalizes names; it does not fabricate missing road distances.
    """
    normalized = unicodedata.normalize("NFKD", name.casefold().replace("ß", "ss"))
    without_accents = "".join(c for c in normalized if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", without_accents)


def _indexed_route_files(zip_file: ZipFile) -> dict[str, str]:
    """Index all route files regardless of city order, spaces or diacritics.

    Fail on ambiguous normalized names instead of silently overwriting one.
    """
    result: dict[str, str] = {}
    for path in zip_file.namelist():
        basename = PurePosixPath(path).name
        if not (basename.casefold().startswith("route_") and basename.casefold().endswith(".json")):
            continue
        key = _route_key(PurePosixPath(path).stem)
        if key in result:
            raise ValueError(
                f"Ambiguous route file names: {result[key]!r} and {path!r}. "
                "Both normalize to the same city-pair key."
            )
        result[key] = path
    return result


def audit_route_names(zip_bytes: bytes) -> dict:
    """Check every possible city pair against the uploaded lecturer dataset.

    Checks all N*(N-1)/2 undirected pairs and all references in routes_summary.json.
    Missing routes are reported, never invented or replaced by air-line distances.
    """
    from itertools import combinations
    with ZipFile(io.BytesIO(zip_bytes)) as f:
        cities = _parse_coordinates(_coordinates_json(f))
        routes = _indexed_route_files(f)
        missing_pairs: list[str] = []
        used_paths: set[str] = set()
        for a, b in combinations(cities, 2):
            route = (routes.get(_route_key(f"route_{a}_{b}"))
                     or routes.get(_route_key(f"route_{b}_{a}")))
            if route is None:
                missing_pairs.append(f"{a} ↔ {b}")
            else:
                used_paths.add(route)

        summary_paths = [path for path in f.namelist()
                         if PurePosixPath(path).name.casefold() == "routes_summary.json"]
        broken_summary_links: list[str] = []
        summary_entries: int | None = None
        if summary_paths:
            summary = json.loads(f.read(summary_paths[0]).decode("utf-8-sig"))
            summary_entries = len(summary)
            known_route_basenames = {PurePosixPath(path).name for path in routes.values()}
            for pair_name, item in summary.items():
                filename = PurePosixPath(item["file"]).name
                if filename not in known_route_basenames:
                    broken_summary_links.append(f"{pair_name} → {filename}")

        expected_pairs = len(cities) * (len(cities) - 1) // 2
        return {
            "cities": len(cities),
            "city_names": tuple(cities),
            "expected_pairs": expected_pairs,
            "route_files": len(routes),
            "matched_pairs": expected_pairs - len(missing_pairs),
            "missing_pairs": missing_pairs,
            "unused_route_files": sorted(set(routes.values()) - used_paths),
            "summary_entries": summary_entries,
            "broken_summary_links": broken_summary_links,
        }


def build_tsp_from_zip(zip_bytes: bytes, selected: tuple[str, ...]) -> TSPData:
    """Build a symmetric road-length matrix from lecturer-provided GeoJSON roads.

    Route files may be named route_A_B.json OR route_B_A.json. Road distances
    are the cumulative geodesic lengths of the supplied polylines, in km.
    """
    if len(selected) < 4 or len(set(selected)) != len(selected):
        raise ValueError("Choose at least four distinct cities.")
    try:
        with ZipFile(io.BytesIO(zip_bytes)) as f:
            coordinates = _parse_coordinates(_coordinates_json(f))
            for name in selected:
                if name not in coordinates:
                    raise ValueError(f"Unknown city in routes.zip: {name}")
            route_files = _indexed_route_files(f)
            n = len(selected)
            distances = np.zeros((n, n), dtype=float)
            shapes = {}
            for i, a in enumerate(selected):
                for j in range(i + 1, n):
                    b = selected[j]
                    name_ab = _route_key(f"route_{a}_{b}")
                    name_ba = _route_key(f"route_{b}_{a}")
                    route_file = route_files.get(name_ab) or route_files.get(name_ba)
                    if not route_file:
                        examples = ", ".join(
                            PurePosixPath(path).name
                            for path in list(route_files.values())[:3]
                        )
                        raise ValueError(
                            f"No matching route file for {a} ↔ {b} "
                            f"(checked both directions and common spelling variants). "
                            f"Found {len(route_files)} road-route files. "
                            f"Example filenames: {examples or 'none'}. "
                            "Please check whether the downloaded dataset is complete."
                        )
                    coordinates_line = _route_geometry(json.loads(f.read(route_file).decode("utf-8-sig")))
                    # Route geometry could be stored in either direction.
                    if _haversine_km(coordinates_line[0], coordinates[a]) > _haversine_km(coordinates_line[-1], coordinates[a]):
                        coordinates_line = tuple(reversed(coordinates_line))
                    distance = sum(
                        _haversine_km(p, q) for p, q in zip(coordinates_line, coordinates_line[1:])
                    )
                    if distance <= 0:
                        raise ValueError(f"Invalid road route between {a} and {b}.")
                    distances[i, j] = distances[j, i] = distance
                    # Reduce high-resolution polylines to limit Plotly payload.
                    if len(coordinates_line) > 400:
                        keep = np.linspace(0, len(coordinates_line) - 1, 400, dtype=int)
                        coordinates_line = tuple(coordinates_line[k] for k in keep)
                    shapes[i, j] = coordinates_line
            return TSPData(selected, {n: coordinates[n] for n in selected}, distances, shapes, is_demo=False)
    except (OSError, KeyError, json.JSONDecodeError) as err:
        raise ValueError("Could not read the road data from routes.zip.") from err
