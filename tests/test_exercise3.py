"""Exercise 3 tests: TSP data, acceptance bookkeeping and road ZIP loading."""

import io
import json
from zipfile import ZipFile

import numpy as np
import pytest

from bio_inspired_optimisation.simulated_annealing import (
    inversion_neighbor,
    route_distance,
    simulated_annealing,
)
from bio_inspired_optimisation.tsp_data import available_cities, build_tsp_from_zip, demo_tsp


def test_sa_permutations_and_best_monotonic():
    data = demo_tsp()
    result = simulated_annealing(data.distances, iterations=250, seed=123)
    assert result.evaluations == 251
    assert len(result.routes) == len(result.best_routes) == 251
    assert all(tour[0] == 0 and sorted(tour) == list(range(6)) for tour in result.routes)
    assert all(b <= a + 1e-8 for a, b in zip(result.best_km, result.best_km[1:]))
    assert all(abs(route_distance(tour, data.distances) - dist) < 1e-7
               for tour, dist in zip(result.routes, result.current_km))
    assert result.best_km[-1] <= result.current_km[0]


def test_same_seed_reproduces():
    matrix = demo_tsp().distances
    a = simulated_annealing(matrix, iterations=60, seed=9)
    b = simulated_annealing(matrix, iterations=60, seed=9)
    assert a.best_km == b.best_km
    assert a.routes == b.routes


def test_neighbors_preserve_cities():
    rng = np.random.default_rng(42)
    candidate = inversion_neighbor((0, 2, 1, 4, 3), rng)
    assert candidate[0] == 0
    assert sorted(candidate) == list(range(5))


def test_bad_parameters_rejected():
    matrix = demo_tsp().distances
    with pytest.raises(ValueError):
        simulated_annealing(matrix, cooling_rate=0.0)
    with pytest.raises(ValueError):
        simulated_annealing(matrix[:3, :3])


def test_official_format_reverse_pair_file():
    coords = {"A": [12.0, 47.0], "B": [13.0, 47.0], "C": [14.0, 47.0], "D": [15.0, 47.0]}
    output = io.BytesIO()
    with ZipFile(output, 'w') as archive:
        archive.writestr('routes/city_coordinates.json', json.dumps(coords))
        for i, a in enumerate(coords):
            for b in list(coords)[i + 1:]:
                # Intentionally store only the B->A filename for A,B.
                route_name = 'route_B_A.json' if (a, b) == ('A', 'B') else f'route_{a}_{b}.json'
                geometry = {'type': 'FeatureCollection', 'features': [{
                    'geometry': {'type': 'LineString', 'coordinates': [coords[a], coords[b]]},
                    'properties': {},
                }]}
                archive.writestr('routes/' + route_name, json.dumps(geometry))
    blob = output.getvalue()
    assert available_cities(blob) == ['A', 'B', 'C', 'D']
    data = build_tsp_from_zip(blob, ('A', 'B', 'C', 'D'))
    assert data.is_demo is False
    assert data.distances.shape == (4, 4)
    assert np.allclose(data.distances, data.distances.T)
    assert all(data.distances[i, j] > 0 for i in range(4) for j in range(4) if i != j)
