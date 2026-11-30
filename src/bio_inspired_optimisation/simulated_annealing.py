"""Minimal Simulated Annealing solver for the symmetric Travelling Salesman Problem."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class SAResult:
    """One snapshot per iteration, including generation 0 (the initial tour)."""

    routes: tuple[tuple[int, ...], ...]
    current_km: tuple[float, ...]
    best_routes: tuple[tuple[int, ...], ...]
    best_km: tuple[float, ...]
    temperatures: tuple[float, ...]
    accepted: tuple[bool, ...]
    accepted_worse: int
    evaluations: int
    elapsed_seconds: float


def route_distance(route: tuple[int, ...] | list[int] | np.ndarray, distances: np.ndarray) -> float:
    """Length of a closed route (the last city returns to the first)."""
    idx = np.asarray(route, dtype=int)
    return float(distances[idx, np.roll(idx, -1)].sum())


def inversion_neighbor(route: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
    """Reverse a random subsequence; keep the starting city at position zero."""
    if len(route) < 4:
        raise ValueError("Please select at least four cities.")
    a, b = sorted(rng.choice(np.arange(1, len(route)), size=2, replace=False).tolist())
    candidate = list(route)
    candidate[a : b + 1] = reversed(candidate[a : b + 1])
    return tuple(candidate)


def simulated_annealing(
    distances: np.ndarray,
    *,
    iterations: int = 500,
    initial_temperature: float = 150.0,
    cooling_rate: float = 0.995,
    seed: int = 42,
) -> SAResult:
    """Minimize a TSP tour with Metropolis acceptance and geometric cooling.

    Each iteration evaluates one inversion neighbor. History[0] is the random
    initial tour; history[k] describes the state AFTER iteration k.
    """
    matrix = np.asarray(distances, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Distances must form a square matrix.")
    n = matrix.shape[0]
    if n < 4:
        raise ValueError("Select at least four cities.")
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError("Distances must be finite and nonnegative.")
    if not np.allclose(matrix, matrix.T):
        raise ValueError("This solver expects symmetric road distances.")
    if iterations < 1:
        raise ValueError("Iterations must be positive.")
    if initial_temperature <= 0 or not np.isfinite(initial_temperature):
        raise ValueError("The initial temperature must be positive.")
    if not 0 < cooling_rate <= 1:
        raise ValueError("The cooling rate must be in (0, 1].")

    started = perf_counter()
    rng = np.random.default_rng(seed)
    current = (0, *tuple(int(x) for x in (rng.permutation(n - 1) + 1)))
    current_cost = route_distance(current, matrix)
    best, best_cost = current, current_cost

    routes = [current]
    current_costs = [current_cost]
    best_routes = [best]
    best_costs = [best_cost]
    temperatures = [initial_temperature]
    accepted = [False]
    accepted_worse = 0

    for k in range(iterations):
        temperature = max(initial_temperature * cooling_rate**k, 1e-12)
        candidate = inversion_neighbor(current, rng)
        proposed_cost = route_distance(candidate, matrix)
        delta = proposed_cost - current_cost
        accept = delta <= 0 or rng.random() < np.exp(-delta / temperature)
        if accept:
            if delta > 0:
                accepted_worse += 1
            current, current_cost = candidate, proposed_cost
        if current_cost < best_cost:
            best, best_cost = current, current_cost

        routes.append(current)
        current_costs.append(current_cost)
        best_routes.append(best)
        best_costs.append(best_cost)
        temperatures.append(temperature)
        accepted.append(bool(accept))

    return SAResult(
        routes=tuple(routes),
        current_km=tuple(current_costs),
        best_routes=tuple(best_routes),
        best_km=tuple(best_costs),
        temperatures=tuple(temperatures),
        accepted=tuple(accepted),
        accepted_worse=accepted_worse,
        evaluations=iterations + 1,
        elapsed_seconds=perf_counter() - started,
    )
