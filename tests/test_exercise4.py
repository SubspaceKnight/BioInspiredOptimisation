"""Tests for Exercise 4 Standard Ant System (ACO) solver and Streamlit page."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bio_inspired_optimisation.ant_colony import (
    ant_colony_tsp,
    compute_heuristic_matrix,
    explain_tour_decisions,
    pheromone_entropy,
    summarize_iteration_edges,
)
from bio_inspired_optimisation.simulated_annealing import route_distance
from bio_inspired_optimisation.tsp_data import demo_tsp


def test_heuristic_matrix_formula() -> None:
    data = demo_tsp()
    eta = compute_heuristic_matrix(data.distances)
    n = data.distances.shape[0]
    assert eta.shape == (n, n)
    assert np.allclose(np.diag(eta), 0.0)
    for i in range(n):
        for j in range(n):
            if i != j:
                assert eta[i, j] == pytest.approx(1.0 / (1.0 + data.distances[i, j]))


def test_aco_invariants_symmetry_and_evals() -> None:
    data = demo_tsp()
    result = ant_colony_tsp(
        data.distances,
        n_ants=20,
        iterations=35,
        alpha=1.0,
        beta=4.0,
        evaporation_rate=0.5,
        seed=123,
    )
    assert result.evaluations == 20 * 35
    assert len(result.history) == 35
    assert pheromone_entropy(result.initial_tau) == pytest.approx(1.0)
    assert np.allclose(result.initial_tau, result.initial_tau.T)

    best_curve = [rec.best_km for rec in result.history]
    assert all(b <= a + 1e-9 for a, b in zip(best_curve, best_curve[1:]))
    assert result.best_km == pytest.approx(result.history[-1].best_km)
    assert result.best_tour == result.history[-1].best_tour

    n = len(data.names)
    for idx, rec in enumerate(result.history, start=1):
        assert rec.iteration == idx
        assert rec.eval_count == idx * 20
        assert rec.best_tour[0] == 0 and sorted(rec.best_tour) == list(range(n))
        assert rec.iter_best_tour[0] == 0 and sorted(rec.iter_best_tour) == list(range(n))
        assert route_distance(rec.best_tour, data.distances) == pytest.approx(rec.best_km)
        assert route_distance(rec.iter_best_tour, data.distances) == pytest.approx(rec.iter_best_km)
        assert rec.iter_best_km <= rec.iter_mean_km <= rec.iter_worst_km + 1e-9
        assert 1 <= rec.unique_tours <= 20
        assert 0.0 <= rec.pheromone_entropy <= 1.0
        assert np.allclose(rec.tau, rec.tau.T)
        assert np.allclose(np.diag(rec.tau), 0.0)
        assert np.all(rec.tau[~np.eye(n, dtype=bool)] > 0.0)

        # Verify exact pheromone balance and per-ant counts
        tau_prev = result.initial_tau if idx == 1 else result.history[idx - 2].tau
        assert np.allclose(rec.evaporated, tau_prev * result.evaporation_rate)
        expected_tau = np.maximum(tau_prev - rec.evaporated + rec.deposit, 1e-12)
        np.fill_diagonal(expected_tau, 0.0)
        assert np.allclose(rec.tau, expected_tau)
        assert np.allclose(rec.deposit, rec.deposit.T)
        assert np.allclose(rec.edge_ant_counts, rec.edge_ant_counts.T)
        assert int(rec.edge_ant_counts.sum()) == 2 * n * 20
        assert len(rec.ant_tours) == len(rec.ant_raw_tours) == len(rec.ant_lengths) == 20
        assert all(sorted(raw) == list(range(n)) for raw in rec.ant_raw_tours)
        assert sorted(rec.ant_raw_tours[rec.iter_best_ant_idx]) == list(range(n))
        assert rec.ant_lengths[rec.iter_best_ant_idx] == pytest.approx(rec.iter_best_km)

    edge_summary = summarize_iteration_edges(result, 1, data.distances)
    assert len(edge_summary) == n * (n - 1) // 2
    assert all(row.status in ("Reinforced (+)", "Fading (-)", "Dismissed (0 ants)") for row in edge_summary)


def test_same_seed_reproduces() -> None:
    distances = demo_tsp().distances
    run_a = ant_colony_tsp(distances, n_ants=15, iterations=25, seed=7)
    run_b = ant_colony_tsp(distances, n_ants=15, iterations=25, seed=7)
    assert run_a.best_tour == run_b.best_tour
    assert run_a.best_km == run_b.best_km
    assert [r.iter_best_km for r in run_a.history] == [r.iter_best_km for r in run_b.history]
    assert np.allclose(run_a.history[-1].tau, run_b.history[-1].tau)


def test_edge_parameter_modes_and_validation() -> None:
    distances = demo_tsp().distances
    # alpha=0 disables pheromone influence; beta=0 disables heuristic influence
    res_no_tau = ant_colony_tsp(distances, n_ants=10, iterations=10, alpha=0.0, beta=4.0, seed=1)
    res_no_eta = ant_colony_tsp(distances, n_ants=10, iterations=10, alpha=1.0, beta=0.0, seed=1)
    res_full_evap = ant_colony_tsp(distances, n_ants=10, iterations=10, evaporation_rate=1.0, seed=1)
    assert res_no_tau.best_km > 0 and res_no_eta.best_km > 0 and res_full_evap.best_km > 0

    with pytest.raises(ValueError):
        ant_colony_tsp(distances[:3, :3])
    with pytest.raises(ValueError):
        ant_colony_tsp(distances, n_ants=0)
    with pytest.raises(ValueError):
        ant_colony_tsp(distances, iterations=0)
    with pytest.raises(ValueError):
        ant_colony_tsp(distances, alpha=-0.1)
    with pytest.raises(ValueError):
        ant_colony_tsp(distances, beta=-1.0)
    with pytest.raises(ValueError):
        ant_colony_tsp(distances, evaporation_rate=0.0)
    with pytest.raises(ValueError):
        ant_colony_tsp(distances, evaporation_rate=1.2)
    with pytest.raises(ValueError):
        ant_colony_tsp(distances, q=0.0)


def test_explain_tour_decisions_probabilities() -> None:
    data = demo_tsp()
    res = ant_colony_tsp(data.distances, n_ants=20, iterations=15, alpha=1.0, beta=4.0, seed=5)
    rec = res.history[-1]
    tau_before = res.history[-2].tau
    decisions = explain_tour_decisions(
        rec.ant_raw_tours[rec.iter_best_ant_idx],
        tau_before,
        data.distances,
        alpha=1.0,
        beta=4.0,
    )
    n = len(data.names)
    assert len(decisions) == n - 1
    for idx, dec in enumerate(decisions):
        assert dec.step == idx + 1
        assert len(dec.candidates) == n - 1 - idx
        assert dec.chosen_city in dec.candidates
        assert sum(dec.probabilities) == pytest.approx(1.0)
        assert sum(dec.tau_only_probabilities) == pytest.approx(1.0)
        assert sum(dec.eta_only_probabilities) == pytest.approx(1.0)
        assert all(0.0 <= p <= 1.0 for p in dec.probabilities)


def test_aco_finds_known_optimum_on_6_demo_cities() -> None:
    from itertools import permutations

    data = demo_tsp()
    n = len(data.names)
    exact_best = min(
        route_distance((0, *perm), data.distances)
        for perm in permutations(range(1, n))
    )
    res = ant_colony_tsp(data.distances, n_ants=30, iterations=50, alpha=1.0, beta=4.0, evaporation_rate=0.5, seed=42)
    assert res.best_km == pytest.approx(exact_best, rel=1e-6)
    res_80 = ant_colony_tsp(data.distances, n_ants=80, iterations=100, alpha=1.0, beta=4.0, evaporation_rate=0.5, seed=47)
    assert res_80.history[-1].iter_best_km == pytest.approx(exact_best, rel=1e-6)


def test_streamlit_exercise4_page_renders_and_replays() -> None:
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    at_home = AppTest.from_file(root / "Home.py", default_timeout=30).run()
    assert not at_home.exception

    at_ex4 = at_home.switch_page("pages/4_Exercise_04_Ant_Colony_Optimization.py").run()
    assert not at_ex4.exception
    tab_labels = [tab.label for tab in at_ex4.tabs]
    assert tab_labels == [
        "1. Introduction",
        "2. Methods",
        "3. Results",
        "4. Discussion",
    ]

    # Step backward from final iteration, jump to 0, then step to 1
    final_iter = int(at_ex4.slider(key="ex4_replay_iter").value)
    at_ex4.button(key="ex4_nav_prev").click().run()
    assert not at_ex4.exception
    assert int(at_ex4.slider(key="ex4_replay_iter").value) == final_iter - 1

    at_ex4.slider(key="ex4_replay_iter").set_value(0).run()
    assert not at_ex4.exception
    at_ex4.button(key="ex4_nav_next").click().run()
    assert not at_ex4.exception
    assert int(at_ex4.slider(key="ex4_replay_iter").value) == 1

    # Switch between both route overlay choices
    for mode in ("Iteration-best ant", "Best found so far"):
        at_ex4.radio(key="ex4_route_choice").set_value(mode).run()
        assert not at_ex4.exception

    # Step through the single best ant's construction decisions
    at_ex4.button(key="ex4_step_next").click().run()
    assert not at_ex4.exception
    assert int(at_ex4.slider(key="ex4_decision_step").value) == 2

    # Adjust sidebar parameter -> warning appears -> rerun clears warning and clamps cleanly
    ants_slider = next(s for s in at_ex4.sidebar.slider if s.label == "Number of ants (n_ants)")
    ants_slider.set_value(15).run()
    iter_slider = next(s for s in at_ex4.sidebar.slider if s.label == "Iterations (n_iter)")
    iter_slider.set_value(20).run()
    assert not at_ex4.exception
    assert any("Sidebar settings changed" in w.value for w in at_ex4.warning)

    run_btn = next(b for b in at_ex4.button if b.label == "Run Ant Colony Optimization")
    run_btn.click().run()
    assert not at_ex4.exception
    assert not any("Sidebar settings changed" in w.value for w in at_ex4.warning)
    assert int(at_ex4.slider(key="ex4_replay_iter").value) == 20
