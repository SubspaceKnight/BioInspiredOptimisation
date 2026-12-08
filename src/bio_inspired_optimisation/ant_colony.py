"""Standard Ant System (ACO) solver for the symmetric Travelling Salesman Problem."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from bio_inspired_optimisation.simulated_annealing import route_distance


@dataclass(frozen=True)
class ACOIterationRecord:
    """Snapshot of the colony state after one ACO iteration."""

    iteration: int
    best_tour: tuple[int, ...]
    best_km: float
    iter_best_tour: tuple[int, ...]
    iter_best_km: float
    iter_mean_km: float
    iter_worst_km: float
    unique_tours: int
    pheromone_entropy: float
    eval_count: int
    tau: np.ndarray
    deposit: np.ndarray
    evaporated: np.ndarray
    ant_tours: tuple[tuple[int, ...], ...]
    ant_raw_tours: tuple[tuple[int, ...], ...]
    ant_lengths: tuple[float, ...]
    edge_ant_counts: np.ndarray
    iter_best_ant_idx: int


@dataclass(frozen=True)
class AntStepDecision:
    """Transition probabilities at one construction step along a tour."""

    step: int
    current_city: int
    chosen_city: int
    candidates: tuple[int, ...]
    probabilities: tuple[float, ...]
    tau_only_probabilities: tuple[float, ...]
    eta_only_probabilities: tuple[float, ...]
    pheromones: tuple[float, ...]
    heuristics: tuple[float, ...]
    tau_alpha: tuple[float, ...]
    eta_beta: tuple[float, ...]
    distances_km: tuple[float, ...]


@dataclass(frozen=True)
class EdgeLifecycleRow:
    """Pheromone accounting on one undirected road segment during a single iteration."""

    city_a: int
    city_b: int
    distance_km: float
    ant_count: int
    tau_before: float
    evaporated: float
    deposit: float
    tau_after: float
    net_delta: float
    status: str


@dataclass(frozen=True)
class ACOResult:
    """Full trajectory and final solution returned by Standard Ant System."""

    history: tuple[ACOIterationRecord, ...]
    initial_tau: np.ndarray
    heuristic: np.ndarray
    best_tour: tuple[int, ...]
    best_km: float
    evaluations: int
    elapsed_seconds: float
    n_ants: int
    alpha: float
    beta: float
    evaporation_rate: float
    q: float
    seed: int


def compute_heuristic_matrix(distances: np.ndarray) -> np.ndarray:
    """Compute eta_ij = 1 / (1 + distance_ij) once with zero diagonal."""
    matrix = _validate_distance_matrix(distances)
    eta = 1.0 / (1.0 + matrix)
    np.fill_diagonal(eta, 0.0)
    return eta


def _validate_distance_matrix(distances: np.ndarray) -> np.ndarray:
    matrix = np.asarray(distances, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Distances must form a square matrix.")
    if matrix.shape[0] < 4:
        raise ValueError("Select at least four cities.")
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError("Distances must be finite and nonnegative.")
    if not np.allclose(matrix, matrix.T):
        raise ValueError("This solver expects symmetric road distances.")
    return matrix


def _nearest_neighbor_tour(matrix: np.ndarray, start: int = 0) -> tuple[int, ...]:
    """Build a greedy nearest-neighbor tour used to scale initial pheromone tau_0."""
    n = matrix.shape[0]
    visited = np.zeros(n, dtype=bool)
    tour = [start]
    visited[start] = True
    current = start
    for _ in range(n - 1):
        row = np.where(visited, np.inf, matrix[current])
        nxt = int(np.argmin(row))
        tour.append(nxt)
        visited[nxt] = True
        current = nxt
    return tuple(tour)


def _rotate_to_start(tour: list[int] | tuple[int, ...], start: int = 0) -> tuple[int, ...]:
    """Rotate a closed TSP cycle so the chosen starting city appears first."""
    pos = tour.index(start)
    return tuple(tour[pos:]) + tuple(tour[:pos])


def _canonical_undirected_key(tour: tuple[int, ...]) -> tuple[int, ...]:
    """Canonicalize an undirected closed tour (starting at 0) regardless of traversal direction."""
    tail = tour[1:]
    return min(tail, tuple(reversed(tail)))


def pheromone_entropy(tau: np.ndarray) -> float:
    """Average normalized Shannon entropy of outgoing pheromone per city in [0, 1]."""
    n = tau.shape[0]
    if n <= 2:
        return 1.0
    denom = float(np.log(n - 1))
    entropies = np.zeros(n, dtype=float)
    for i in range(n):
        row = np.delete(tau[i], i)
        total = float(row.sum())
        if total <= 0.0 or not np.isfinite(total):
            entropies[i] = 0.0
            continue
        probs = row / total
        positive = probs[probs > 0.0]
        entropies[i] = float(-np.sum(positive * np.log(positive)) / denom)
    return float(np.clip(entropies.mean(), 0.0, 1.0))


def _construct_ant_tour(
    attractiveness: np.ndarray,
    start_city: int,
    rng: np.random.Generator,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Construct one closed tour, returning (rotated_at_0, chronological_raw_tour)."""
    n = attractiveness.shape[0]
    unvisited = np.ones(n, dtype=bool)
    unvisited[start_city] = False
    raw_tour = [start_city]
    current = start_city

    for _ in range(n - 1):
        weights = attractiveness[current] * unvisited
        total = float(weights.sum())
        if total > 0.0 and np.isfinite(total):
            cdf = np.cumsum(weights) / total
            # Clamp final entry to 1.0 against floating-point drift.
            cdf[-1] = 1.0
            nxt = int(np.searchsorted(cdf, rng.random(), side="right"))
            if nxt >= n or not unvisited[nxt]:
                available = np.flatnonzero(unvisited)
                nxt = int(available[-1])
        else:
            available = np.flatnonzero(unvisited)
            nxt = int(rng.choice(available))
        raw_tour.append(nxt)
        unvisited[nxt] = False
        current = nxt

    raw = tuple(raw_tour)
    return _rotate_to_start(raw, start=0), raw


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    total = float(weights.sum())
    if total > 0.0 and np.isfinite(total):
        return weights / total
    return np.full(len(weights), 1.0 / len(weights), dtype=float)


def explain_tour_decisions(
    tour: tuple[int, ...],
    tau_before: np.ndarray,
    distances: np.ndarray,
    *,
    alpha: float,
    beta: float,
) -> tuple[AntStepDecision, ...]:
    """Compute exact AS transition probabilities and alpha/beta term weights per step."""
    n = len(tour)
    eta = compute_heuristic_matrix(distances)
    tau_pow = np.power(tau_before, alpha)
    eta_pow = np.power(eta, beta)
    np.fill_diagonal(tau_pow, 0.0)
    np.fill_diagonal(eta_pow, 0.0)
    attractiveness = tau_pow * eta_pow

    unvisited = np.ones(n, dtype=bool)
    unvisited[tour[0]] = False
    decisions: list[AntStepDecision] = []

    for step in range(n - 1):
        current = tour[step]
        chosen = tour[step + 1]
        candidates = tuple(int(c) for c in np.flatnonzero(unvisited))
        tau_w = np.array([tau_pow[current, c] for c in candidates], dtype=float)
        eta_w = np.array([eta_pow[current, c] for c in candidates], dtype=float)
        comb_w = np.array([attractiveness[current, c] for c in candidates], dtype=float)

        probs = _normalize_weights(comb_w)
        tau_probs = _normalize_weights(tau_w)
        eta_probs = _normalize_weights(eta_w)

        decisions.append(
            AntStepDecision(
                step=step + 1,
                current_city=current,
                chosen_city=chosen,
                candidates=candidates,
                probabilities=tuple(float(p) for p in probs),
                tau_only_probabilities=tuple(float(p) for p in tau_probs),
                eta_only_probabilities=tuple(float(p) for p in eta_probs),
                pheromones=tuple(float(tau_before[current, c]) for c in candidates),
                heuristics=tuple(float(eta[current, c]) for c in candidates),
                tau_alpha=tuple(float(v) for v in tau_w),
                eta_beta=tuple(float(v) for v in eta_w),
                distances_km=tuple(float(distances[current, c]) for c in candidates),
            )
        )
        unvisited[chosen] = False

    return tuple(decisions)


def summarize_iteration_edges(
    result: ACOResult,
    iteration: int,
    distances: np.ndarray,
) -> tuple[EdgeLifecycleRow, ...]:
    """Summarize pheromone creation, evaporation, and ant traffic per undirected road edge."""
    if not (1 <= iteration <= len(result.history)):
        raise ValueError(f"Iteration must be in [1, {len(result.history)}].")
    rec = result.history[iteration - 1]
    tau_before = result.initial_tau if iteration == 1 else result.history[iteration - 2].tau
    n = tau_before.shape[0]
    rows: list[EdgeLifecycleRow] = []

    for i in range(n):
        for j in range(i + 1, n):
            count = int(rec.edge_ant_counts[i, j])
            t_prev = float(tau_before[i, j])
            evap = float(rec.evaporated[i, j])
            dep = float(rec.deposit[i, j])
            t_next = float(rec.tau[i, j])
            net = t_next - t_prev
            if count == 0:
                status = "Dismissed (0 ants)"
            elif net > 1e-15:
                status = "Reinforced (+)"
            else:
                status = "Fading (-)"
            rows.append(
                EdgeLifecycleRow(
                    city_a=i,
                    city_b=j,
                    distance_km=float(distances[i, j]),
                    ant_count=count,
                    tau_before=t_prev,
                    evaporated=evap,
                    deposit=dep,
                    tau_after=t_next,
                    net_delta=net,
                    status=status,
                )
            )
    rows.sort(key=lambda row: (row.net_delta, row.ant_count, -row.distance_km), reverse=True)
    return tuple(rows)


def ant_colony_tsp(
    distances: np.ndarray,
    *,
    n_ants: int = 35,
    iterations: int = 100,
    alpha: float = 1.0,
    beta: float = 4.0,
    evaporation_rate: float = 0.5,
    q: float = 1.0,
    initial_pheromone: float | None = None,
    seed: int = 42,
) -> ACOResult:
    """Solve symmetric TSP with Standard Ant System (offline all-ants pheromone update).

    Precomputes eta_ij = 1 / (1 + d_ij) once before the main loop.
    Each iteration builds n_ants tours probabilistically from (tau^alpha * eta^beta),
    evaporates pheromone by (1 - rho), and deposits sum_k (Q / L_k) symmetrically.
    """
    matrix = _validate_distance_matrix(distances)
    n = matrix.shape[0]
    if n_ants < 1:
        raise ValueError("Number of ants must be at least 1.")
    if iterations < 1:
        raise ValueError("Iterations must be positive.")
    if alpha < 0.0 or not np.isfinite(alpha):
        raise ValueError("Alpha must be finite and nonnegative.")
    if beta < 0.0 or not np.isfinite(beta):
        raise ValueError("Beta must be finite and nonnegative.")
    if not (0.0 < evaporation_rate <= 1.0) or not np.isfinite(evaporation_rate):
        raise ValueError("Evaporation rate rho must be in (0, 1].")
    if q <= 0.0 or not np.isfinite(q):
        raise ValueError("Pheromone deposit constant Q must be positive.")
    if initial_pheromone is not None and (initial_pheromone <= 0.0 or not np.isfinite(initial_pheromone)):
        raise ValueError("Initial pheromone tau_0 must be positive.")

    started = perf_counter()
    rng = np.random.default_rng(seed)

    # Precompute static heuristic matrix once before entering iteration loops.
    eta = 1.0 / (1.0 + matrix)
    np.fill_diagonal(eta, 0.0)
    eta_beta = np.power(eta, beta)
    np.fill_diagonal(eta_beta, 0.0)

    if initial_pheromone is None:
        nn_length = route_distance(_nearest_neighbor_tour(matrix), matrix)
        tau_0 = float(n_ants * q / (n * max(nn_length, 1e-12)))
    else:
        tau_0 = float(initial_pheromone)

    tau = np.full((n, n), tau_0, dtype=float)
    np.fill_diagonal(tau, 0.0)
    initial_tau = tau.copy()

    best_tour: tuple[int, ...] | None = None
    best_km = np.inf
    history: list[ACOIterationRecord] = []
    eval_count = 0

    for t in range(1, iterations + 1):
        tau_alpha = np.power(tau, alpha)
        np.fill_diagonal(tau_alpha, 0.0)
        attractiveness = tau_alpha * eta_beta

        tours: list[tuple[int, ...]] = []
        raw_tours: list[tuple[int, ...]] = []
        lengths = np.empty(n_ants, dtype=float)
        starts = rng.integers(0, n, size=n_ants)

        for k in range(n_ants):
            tour, raw_tour = _construct_ant_tour(attractiveness, int(starts[k]), rng)
            length = route_distance(tour, matrix)
            tours.append(tour)
            raw_tours.append(raw_tour)
            lengths[k] = length

        eval_count += n_ants
        iter_best_idx = int(np.argmin(lengths))
        iter_best_tour = tours[iter_best_idx]
        iter_best_km = float(lengths[iter_best_idx])

        if iter_best_km < best_km:
            best_km = iter_best_km
            best_tour = iter_best_tour

        # Standard Ant System offline pheromone update: evaporation + all-ants deposition.
        evaporated = tau * evaporation_rate
        tau -= evaporated
        deposit = np.zeros((n, n), dtype=float)
        edge_counts = np.zeros((n, n), dtype=int)
        for tour, length in zip(tours, lengths):
            delta = q / max(float(length), 1e-12)
            idx = np.asarray(tour, dtype=int)
            nxt = np.roll(idx, -1)
            deposit[idx, nxt] += delta
            deposit[nxt, idx] += delta
            edge_counts[idx, nxt] += 1
            edge_counts[nxt, idx] += 1
        tau += deposit
        # Guard against floating-point underflow to exact zero on off-diagonal edges.
        tau = np.maximum(tau, 1e-12)
        np.fill_diagonal(tau, 0.0)

        unique_count = len({_canonical_undirected_key(tour) for tour in tours})
        history.append(
            ACOIterationRecord(
                iteration=t,
                best_tour=best_tour,  # type: ignore[arg-type]
                best_km=float(best_km),
                iter_best_tour=iter_best_tour,
                iter_best_km=iter_best_km,
                iter_mean_km=float(lengths.mean()),
                iter_worst_km=float(lengths.max()),
                unique_tours=unique_count,
                pheromone_entropy=pheromone_entropy(tau),
                eval_count=eval_count,
                tau=tau.copy(),
                deposit=deposit,
                evaporated=evaporated,
                ant_tours=tuple(tours),
                ant_raw_tours=tuple(raw_tours),
                ant_lengths=tuple(float(v) for v in lengths),
                edge_ant_counts=edge_counts,
                iter_best_ant_idx=iter_best_idx,
            )
        )

    assert best_tour is not None
    return ACOResult(
        history=tuple(history),
        initial_tau=initial_tau,
        heuristic=eta,
        best_tour=best_tour,
        best_km=float(best_km),
        evaluations=eval_count,
        elapsed_seconds=perf_counter() - started,
        n_ants=n_ants,
        alpha=alpha,
        beta=beta,
        evaporation_rate=evaporation_rate,
        q=q,
        seed=seed,
    )
