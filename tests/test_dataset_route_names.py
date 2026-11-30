"""Data-integrity test: supports official archive without copying it into git."""
from pathlib import Path
import pytest
from bio_inspired_optimisation.tsp_data import audit_route_names, build_tsp_from_zip, load_local_routes


@pytest.mark.parametrize("city_a,city_b", [
    ("Bruck an der Mur", "Graz"),
    ("Sankt Pölten", "Mödling"),
    ("Saalfelden am Steinernen Meer", "Spittal an der Drau"),
    ("Krems an der Donau", "Tulln an der Donau"),
    ("Wiener Neustadt", "Zell am See"),
])
def test_city_pair_file_spellings(city_a, city_b):
    root = Path(__file__).resolve().parents[1]
    blob, _ = load_local_routes(root)
    if blob is None:
        pytest.skip('Official routes dataset not present locally')
    data = build_tsp_from_zip(blob, (city_a, city_b, "Graz", "Wien") if "Graz" not in (city_a,city_b) else (city_a, city_b, "Linz", "Wien"))
    assert data.distances[0, 1] > 0


def test_all_city_pair_names():
    root = Path(__file__).resolve().parents[1]
    blob, _ = load_local_routes(root)
    if blob is None:
        pytest.skip('Official routes dataset not present locally')
    result = audit_route_names(blob)
    assert result['cities'] == 30
    assert result['expected_pairs'] == 435
    assert result['matched_pairs'] == 435
    assert result['missing_pairs'] == []
    assert result['unused_route_files'] == []
    assert result['broken_summary_links'] == []
