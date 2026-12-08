"""Exercise 4: Ant Colony Optimization (Standard Ant System) for TSP."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bio_inspired_optimisation.ant_colony import (
    ACOIterationRecord,
    ACOResult,
    AntStepDecision,
    ant_colony_tsp,
    explain_tour_decisions,
)
from bio_inspired_optimisation.tsp_data import (
    DEMO_CITIES,
    TSPData,
    available_cities,
    build_tsp_from_zip,
    demo_tsp,
    load_local_routes,
)

st.set_page_config(page_title="Exercise 04 · Ant Colony Optimization", page_icon="🐜", layout="wide")
st.title("Exercise 04 — Ant Colony Optimization")
st.caption("Travelling Salesman Problem (TSP) · Standard Ant System · Minimize road distance")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@st.cache_data(show_spinner=False)
def _get_city_names(content: bytes) -> list[str]:
    return available_cities(content)


@st.cache_data(show_spinner=False)
def _load_roads(content: bytes, names: tuple[str, ...]) -> TSPData:
    return build_tsp_from_zip(content, names)


def _pheromone_color(norm: float) -> str:
    """Map normalized pheromone intensity in [0, 1] to a warm amber-orange RGBA color."""
    t = float(np.clip(norm, 0.0, 1.0))
    r = int(round(180 + t * (234 - 180)))
    g = int(round(165 - t * (165 - 88)))
    b = int(round(135 - t * (135 - 12)))
    alpha = 0.14 + 0.78 * (t ** 1.15)
    return f"rgba({r}, {g}, {b}, {alpha:.3f})"


def _downsample_points(
    points: tuple[tuple[float, float], ...],
    max_points: int = 60,
) -> tuple[tuple[float, float], ...]:
    if len(points) <= max_points:
        return points
    indices = np.linspace(0, len(points) - 1, max_points, dtype=int)
    return tuple(points[int(k)] for k in indices)


def _add_route_traces(
    fig: go.Figure,
    data: TSPData,
    tour: tuple[int, ...],
    *,
    color: str,
    width: float,
    label_prefix: str,
) -> None:
    legs = [*tour, tour[0]]
    for idx, (i, j) in enumerate(zip(legs, legs[1:])):
        key = (min(i, j), max(i, j))
        points = data.shapes[key]
        if i > j:
            points = tuple(reversed(points))
        leg_km = float(data.distances[i, j])
        fig.add_trace(
            go.Scattermap(
                lon=[p[0] for p in points],
                lat=[p[1] for p in points],
                mode="lines",
                name=label_prefix if idx == 0 else None,
                legendgroup=label_prefix,
                showlegend=(idx == 0),
                line={"width": width, "color": color},
                hoverinfo="text",
                text=f"{label_prefix}: {data.names[i]} → {data.names[j]} ({leg_km:.1f} km)",
            )
        )


def pheromone_route_map(
    data: TSPData,
    tau: np.ndarray,
    *,
    rec: ACOIterationRecord | None = None,
    route_choice: str = "Best found so far",
) -> go.Figure:
    """Display Austrian road geometries with pheromone trails and selected tour."""
    fig = go.Figure()
    n = len(data.names)
    edge_count = n * (n - 1) // 2

    upper_vals = tau[np.triu_indices(n, k=1)]
    tau_max = float(upper_vals.max()) if upper_vals.size else 1.0
    tau_min = float(upper_vals.min()) if upper_vals.size else 0.0
    uniform = abs(tau_max - tau_min) < 1e-15

    edges_tau = sorted(
        ((float(tau[i, j]), i, j) for i in range(n) for j in range(i + 1, n)),
        key=lambda item: item[0],
    )
    for val, i, j in edges_tau:
        norm = 0.35 if uniform else (val - tau_min) / max(tau_max - tau_min, 1e-15)
        if edge_count > 45 and not uniform and norm < 0.03:
            continue
        pts = _downsample_points(data.shapes[(i, j)], max_points=65)
        fig.add_trace(
            go.Scattermap(
                lon=[p[0] for p in pts],
                lat=[p[1] for p in pts],
                mode="lines",
                line={"width": 1.5 + 6.0 * norm, "color": _pheromone_color(norm)},
                hoverinfo="text",
                text=(
                    f"{data.names[i]} ↔ {data.names[j]} ({data.distances[i, j]:.1f} km)<br>"
                    f"Pheromone τ: {val:.5f}"
                ),
                showlegend=False,
            )
        )

    overlay_tour: tuple[int, ...] | None = None
    if rec is not None:
        if route_choice == "Iteration-best ant":
            overlay_tour = rec.iter_best_tour
            _add_route_traces(fig, data, overlay_tour, color="#0D9488", width=4.0, label_prefix="Iteration-best ant")
        else:
            overlay_tour = rec.best_tour
            _add_route_traces(fig, data, overlay_tour, color="#0284C7", width=4.0, label_prefix="Best found so far")

    marker_tour = overlay_tour if overlay_tour is not None else tuple(range(n))
    order_lookup = {city_id: pos + 1 for pos, city_id in enumerate(marker_tour)}

    lons, lats, labels, hover_texts, sizes, colors = [], [], [], [], [], []
    for city_id, city in enumerate(data.names):
        lon, lat = data.coordinates[city]
        pos = order_lookup[city_id]
        is_start = pos == 1 and overlay_tour is not None
        lons.append(lon)
        lats.append(lat)
        labels.append(f"{pos}. {city}" if overlay_tour is not None else city)
        hover_texts.append(
            f"{city} (start & finish)"
            if is_start
            else (f"{pos}. {city}" if overlay_tour is not None else city)
        )
        sizes.append(14 if is_start else 10)
        colors.append("#DC2626" if is_start else "#0F172A")

    fig.add_trace(
        go.Scattermap(
            lon=lons,
            lat=lats,
            mode="markers+text",
            text=labels,
            textposition="top right",
            marker={"size": sizes, "color": colors},
            hovertext=hover_texts,
            hoverinfo="text",
            showlegend=False,
        )
    )

    locs = np.asarray(list(data.coordinates.values()))
    fig.update_layout(
        height=490,
        map={
            "style": "open-street-map",
            "zoom": 5.7 if n > 5 else 6.5,
            "center": {"lon": float(locs[:, 0].mean()), "lat": float(locs[:, 1].mean())},
        },
        legend={"orientation": "h", "y": 1.02, "x": 0.0, "bgcolor": "rgba(255,255,255,0.85)"},
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
    )
    return fig


def pheromone_heatmap(data: TSPData, tau: np.ndarray, iteration: int) -> go.Figure:
    """Plot the n x n pheromone matrix tau_ij with distance and heuristic hover details."""
    names = list(data.names)
    n = len(names)
    eta = 1.0 / (1.0 + data.distances)
    np.fill_diagonal(eta, 0.0)

    hover_text = [
        [
            f"{names[i]} (self-loop disabled)"
            if i == j
            else (
                f"{names[i]} ↔ {names[j]}<br>"
                f"τ = {tau[i, j]:.5f}<br>"
                f"Distance = {data.distances[i, j]:.1f} km<br>"
                f"η = {eta[i, j]:.5f}"
            )
            for j in range(n)
        ]
        for i in range(n)
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=tau,
            x=names,
            y=names,
            colorscale="YlOrRd",
            text=hover_text,
            hoverinfo="text",
            colorbar={"title": "τ"},
        )
    )
    fig.update_layout(
        title={"text": f"Pheromone matrix τ after iteration {iteration}", "y": 0.96},
        height=490,
        margin={"l": 10, "r": 10, "t": 55, "b": 20},
        yaxis={"autorange": "reversed"},
    )
    return fig


def convergence_chart(result: ACOResult, current_iter: int | None = None) -> go.Figure:
    """Plot best-so-far, iteration-best, and colony mean tour distances."""
    iters = [r.iteration for r in result.history]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=[r.iter_mean_km for r in result.history],
            mode="lines",
            name="Colony mean",
            line={"color": "#EA580C", "width": 2, "dash": "dot"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=[r.iter_best_km for r in result.history],
            mode="lines",
            name="Iteration-best ant",
            line={"color": "#0D9488", "width": 2},
            opacity=0.85,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=[r.best_km for r in result.history],
            mode="lines",
            name="Best found so far",
            line={"color": "#0284C7", "width": 3},
        )
    )
    if current_iter is not None and current_iter >= 1:
        fig.add_vline(x=current_iter, line_dash="dash", line_color="#7C3AED", line_width=1.5)
    fig.update_layout(
        title={"text": "Tour distance across iterations", "y": 0.95},
        xaxis_title="Iteration",
        yaxis_title="Tour distance (km)",
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0.0},
        height=330,
        margin={"t": 85, "b": 30, "l": 10, "r": 10},
    )
    return fig


def decision_probabilities_chart(data: TSPData, decision: AntStepDecision) -> go.Figure:
    """Horizontal bar chart of exact transition probabilities P(next | current)."""
    cand_names = [data.names[c] for c in decision.candidates]
    probs_pct = [100.0 * p for p in decision.probabilities]
    colors = ["#0284C7" if c == decision.chosen_city else "#94A3B8" for c in decision.candidates]

    fig = go.Figure(
        data=go.Bar(
            x=probs_pct,
            y=cand_names,
            orientation="h",
            marker_color=colors,
            text=[f"{p:.1f}% ({d:.1f} km)" for p, d in zip(probs_pct, decision.distances_km)],
            textposition="outside",
            cliponaxis=False,
            hovertext=[
                f"To {name}<br>Probability: {p:.2f}%<br>Distance: {d:.1f} km<br>"
                f"τ = {tau_v:.5f} · η = {eta_v:.5f}"
                for name, p, d, tau_v, eta_v in zip(
                    cand_names,
                    probs_pct,
                    decision.distances_km,
                    decision.pheromones,
                    decision.heuristics,
                )
            ],
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title={
            "text": (
                f"Step {decision.step}: from {data.names[decision.current_city]} "
                f"→ chose {data.names[decision.chosen_city]}"
            ),
            "y": 0.94,
        },
        xaxis_title="Transition probability P (%)",
        xaxis={"range": [0, 118]},
        yaxis={"autorange": "reversed"},
        height=max(240, 44 * len(cand_names) + 80),
        margin={"l": 10, "r": 35, "t": 55, "b": 30},
    )
    return fig


def _safe_int_state(key: str, default: int, lo: int, hi: int) -> int:
    val = st.session_state.get(key)
    if not isinstance(val, int) or isinstance(val, bool):
        val = default
    clamped = int(np.clip(val, lo, hi))
    st.session_state[key] = clamped
    return clamped


def _set_replay_iter(target_iter: int) -> None:
    st.session_state["ex4_replay_iter"] = int(target_iter)


def _set_decision_step(target_step: int) -> None:
    st.session_state["ex4_decision_step"] = int(target_step)


with st.sidebar:
    st.header("ACO Settings")
    try:
        local_blob, local_source = load_local_routes(PROJECT_ROOT)
    except (ValueError, OSError) as exc:
        st.error(f"Could not load local route data: {exc}")
        st.stop()

    use_custom_zip = False
    if local_blob is not None:
        st.success(f"Road data loaded: `{local_source}`")
        use_custom_zip = st.checkbox("Upload another routes.zip (e.g., Carinthian towns)", value=False)

    if local_blob is None or use_custom_zip:
        upload = st.file_uploader(
            "Dataset ZIP (routes.zip)",
            type="zip",
            help="Expects city_coordinates.json and pairwise route_*.json files.",
        )
        blob = upload.getvalue() if upload is not None else local_blob
        if upload is None and local_blob is None:
            st.caption("No route data found under `data/routes.zip` or `data/routes/`. Using demo distances.")
    else:
        blob = local_blob

    if blob is None:
        city_options = list(DEMO_CITIES)
        st.caption("Demo data: air-line distances. Upload routes.zip for road distances.")
    else:
        try:
            city_options = _get_city_names(blob)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

    preferred = [
        name
        for name in ("Graz", "Wien", "Vienna", "Linz", "Salzburg", "Klagenfurt", "Innsbruck")
        if name in city_options
    ]
    if len(preferred) < 4:
        preferred = city_options[:6]
    selected = st.multiselect("Cities (start with 5–6)", city_options, default=preferred)
    if len(selected) < 4:
        st.warning("Please select at least four cities.")
        st.stop()
    start_city = st.selectbox("Starting city", selected, index=0)
    names = (start_city, *[name for name in selected if name != start_city])

    st.divider()
    n_ants = st.slider("Number of ants (n_ants)", min_value=5, max_value=100, value=35, step=5)
    iterations = st.slider("Iterations (n_iter)", min_value=10, max_value=300, value=100, step=10)
    alpha = st.slider("Pheromone weight α", min_value=0.0, max_value=4.0, value=1.0, step=0.1)
    beta = st.slider("Heuristic weight β", min_value=0.0, max_value=8.0, value=4.0, step=0.5)
    evaporation = st.slider("Evaporation rate ρ", min_value=0.05, max_value=1.00, value=0.50, step=0.05)
    seed = int(st.number_input("Seed", min_value=0, value=42, step=1))

run_key = (
    hashlib.sha256(blob).hexdigest() if blob is not None else "demo",
    names,
    n_ants,
    iterations,
    alpha,
    beta,
    evaporation,
    seed,
)

intro, methods, results, discussion = st.tabs(
    ["1. Introduction", "2. Methods", "3. Results", "4. Discussion"]
)

with intro:
    st.header("1. Introduction")
    st.markdown(r"""
**Ant Colony Optimization (ACO)** is a population-based, constructive metaheuristic inspired by how
real ants find shortest paths between their nest and food sources.

Instead of mutating an existing full route (as in **Simulated Annealing** or **Genetic Algorithms**),
a colony of artificial ants builds solutions **step by step** on a graph, coordinating indirectly
through **pheromone trails** (**stigmergy**):

1. **Explore:** Ants probabilistically walk through unvisited cities, guided by both existing pheromone
   $\tau_{ij}$ and local distance desirability $\eta_{ij}$.
2. **Evaluate:** After every ant finishes a closed tour, compute its total distance $L_k$.
3. **Evaporate:** Existing pheromone decays by a factor $(1 - \rho)$, helping the colony forget weak paths.
4. **Deposit:** Each ant deposits pheromone proportional to $1 / L_k$ along the edges it used, reinforcing
   shorter tours so future ants prefer them.

| Property | Summary |
| :--- | :--- |
| **Algorithm used** | Standard **Ant System (AS)** |
| **Problem** | Symmetric Travelling Salesman Problem (TSP) — shortest closed road tour visiting every selected city once |
| **Strengths** | Naturally guarantees valid permutations; blends learned memory ($\tau$) with greedy heuristic ($\eta$); parallel colony exploration |
| **Weaknesses** | Sensitive to $(\alpha, \beta, \rho)$; without pheromone bounds, Standard AS can stagnate early or converge slowly on large graphs |
| **Complexity** | Time $O(n_{\text{iter}} \cdot n_{\text{ants}} \cdot n^2)$ per run · Space $O(n^2)$ for distance, heuristic, and pheromone matrices |
""")

with methods:
    st.header("2. Methods")
    st.markdown(r"""
### Standard Ant System (AS) Implementation

**1. Graph & Precomputed Heuristic Matrix**

- Cities are nodes in a complete undirected graph with symmetric road distances $d_{ij} = d_{ji}$ (in km).
- As suggested in the assignment, we compute the heuristic desirability matrix **once before the loop**:

$$
\eta_{ij} = \frac{1}{1 + d_{ij}} \quad (i \neq j), \qquad \eta_{ii} = 0
$$

- Adding $1$ in the denominator prevents division by zero, and precomputing $\eta^\beta$ avoids repeated exponentiation inside the inner loop.

**2. Scale-Invariant Initial Pheromone**

- Before iteration 1, all edges start with a uniform pheromone level scaled to a greedy nearest-neighbor tour length $L_{\text{nn}}$:

$$
\tau_0 = \frac{n_{\text{ants}} \cdot Q}{n \cdot L_{\text{nn}}} \qquad (Q = 1)
$$

- Because $\tau_0$ scales automatically with both city count $n$ and tour length scale, evaporation and deposition stay balanced across 4-city demos, Carinthian towns, or all 30 Austrian cities.

**3. Probabilistic Tour Construction**

- In each iteration, every ant $k \in \{1, \dots, n_{\text{ants}}\}$ starts at a randomly chosen city (avoiding forced long closing legs back to a single fixed city) and visits all unvisited cities $\mathcal{N}_i^k$ using the **random proportional rule**:

$$
p_{ij}^k = \frac{[\tau_{ij}]^\alpha [\eta_{ij}]^\beta}{\sum_{l \in \mathcal{N}_i^k} [\tau_{il}]^\alpha [\eta_{il}]^\beta}
$$

- Once complete, each closed tour is rotated so the user's selected **starting city** sits at position 1 for consistent map display and step-by-step tracing.

**4. Offline Pheromone Evaporation & Deposition**

- After all $n_{\text{ants}}$ ants complete their tours, pheromone evaporates and every ant deposits pheromone on its traversed edges (applied symmetrically to $(i, j)$ and $(j, i)$):

$$
\tau_{ij} \leftarrow (1 - \rho)\,\tau_{ij} + \sum_{k=1}^{n_{\text{ants}}} \Delta\tau_{ij}^k,
\qquad
\Delta\tau_{ij}^k =
\begin{cases}
Q / L_k & \text{if edge } \{i,j\} \text{ is in ant } k\text{'s tour} \\
0 & \text{otherwise}
\end{cases}
$$

### Parameters & Critical Design Choices

| Parameter | Role | Trade-off |
| :--- | :--- | :--- |
| **$\alpha$** | Weight on learned pheromone $\tau_{ij}$ | $\alpha = 0$ disables colony memory; high $\alpha$ can cause early lock-in to the first decent route. |
| **$\beta$** | Weight on local heuristic $\eta_{ij}$ | $\beta = 0$ ignores road distance; $\beta \in [3, 5]$ strongly favors nearby cities early on. |
| **$\rho$** | Evaporation rate in $(0, 1]$ | High $\rho$ forgets old trails quickly; low $\rho$ preserves long-term memory across iterations. |
| **$n_{\text{ants}}$** | Colony size per iteration | More ants sample more diverse tours per step, at cost $n_{\text{ants}}$ evaluations per iteration. |
| **$n_{\text{iter}}$** | Number of colony iterations | Total fitness evaluations $= n_{\text{iter}} \times n_{\text{ants}}$. |

- **Pros of Standard AS:** Simple, faithful baseline with no hidden elitist biases; explores the full graph naturally in early iterations.
- **Cons of Standard AS:** Every ant (including poor tours) deposits $Q/L_k$, and there are no explicit $[\tau_{\min}, \tau_{\max}]$ bounds to prevent trail stagnation or near-zero underflow (we floor $\tau_{ij} \ge 10^{-12}$ only for numerical safety).
""")

with results:
    st.header("3. Results")
    if blob is None:
        st.warning(
            "**DEMO ONLY:** Distances are straight-line estimates, not real road geometries. "
            "Upload a `routes.zip` dataset in the sidebar for real driving distances."
        )
    else:
        st.success("Using real road-route geometries and geodesic road lengths.")

    action_col, info_col = st.columns([1, 2])
    with action_col:
        rerun = st.button("Run Ant Colony Optimization", type="primary", width="stretch")
    with info_col:
        st.caption(
            f"{len(names)} cities · {n_ants} ants × {iterations} iterations = "
            f"{n_ants * iterations:,} tour evaluations · α={alpha:.1f}, β={beta:.1f}, ρ={evaporation:.2f}"
        )

    if "ex4_last_run" not in st.session_state or rerun:
        try:
            with st.spinner("Running ant colony optimization..."):
                tsp_data = _load_roads(blob, names) if blob is not None else demo_tsp(names)
                aco_res = ant_colony_tsp(
                    tsp_data.distances,
                    n_ants=n_ants,
                    iterations=iterations,
                    alpha=alpha,
                    beta=beta,
                    evaporation_rate=evaporation,
                    seed=seed,
                )
            st.session_state["ex4_last_run"] = (run_key, tsp_data, aco_res)
            st.session_state["ex4_replay_iter"] = len(aco_res.history)
            st.session_state["ex4_decision_step"] = 1
        except (ValueError, KeyError) as exc:
            st.error(f"Cannot run the experiment: {exc}")
            st.stop()

    stored_key, tsp, outcome = st.session_state["ex4_last_run"]
    if stored_key != run_key:
        st.warning(
            "Sidebar settings changed. The results below are from the **previous run** — "
            "click **Run Ant Colony Optimization** to update."
        )

    first_rec = outcome.history[0]
    improvement_pct = 100.0 * (first_rec.iter_best_km - outcome.best_km) / max(first_rec.iter_best_km, 1e-12)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Iter 1 best route", f"{first_rec.iter_best_km:,.1f} km")
    m2.metric(
        "Best route found",
        f"{outcome.best_km:,.1f} km",
        f"-{improvement_pct:.1f}% vs. Iter 1",
        delta_color="inverse",
    )
    m3.metric("Tour evaluations", f"{outcome.evaluations:,}")
    m4.metric("Runtime", f"{outcome.elapsed_seconds:.3f} s")

    max_iter_done = len(outcome.history)
    cur_iter = _safe_int_state("ex4_replay_iter", max_iter_done, 0, max_iter_done)

    st.plotly_chart(
        convergence_chart(outcome, current_iter=cur_iter),
        width="stretch",
        config={"displaylogo": False},
    )

    st.subheader("1. Pheromone trails & best route across iterations")
    nav_prev, nav_next, nav_slide, nav_mode = st.columns([0.8, 0.8, 2.4, 2.0])
    nav_prev.button(
        "◀ Prev",
        key="ex4_nav_prev",
        width="stretch",
        disabled=(cur_iter <= 0),
        on_click=_set_replay_iter,
        args=(max(0, cur_iter - 1),),
    )
    nav_next.button(
        "Next ▶",
        key="ex4_nav_next",
        width="stretch",
        disabled=(cur_iter >= max_iter_done),
        on_click=_set_replay_iter,
        args=(min(max_iter_done, cur_iter + 1),),
    )
    with nav_slide:
        replay_iter = st.slider(
            "Show colony state after iteration (0 = uniform τ₀)",
            min_value=0,
            max_value=max_iter_done,
            key="ex4_replay_iter",
        )
    with nav_mode:
        route_choice = st.radio(
            "Overlay route",
            ["Best found so far", "Iteration-best ant"],
            horizontal=True,
            disabled=(replay_iter == 0),
            key="ex4_route_choice",
        )

    if replay_iter == 0:
        tau_view = outcome.initial_tau
        rec_view = None
        st.caption(
            f"Iteration 0: every road starts with uniform initial pheromone τ₀ = {outcome.initial_tau[0, 1]:.5f}. "
            "Click **Next ▶** to watch Iteration 1."
        )
    else:
        rec_view = outcome.history[replay_iter - 1]
        tau_view = rec_view.tau
        shown_tour = rec_view.iter_best_tour if route_choice == "Iteration-best ant" else rec_view.best_tour
        shown_km = rec_view.iter_best_km if route_choice == "Iteration-best ant" else rec_view.best_km
        route_str = " → ".join([*(tsp.names[i] for i in shown_tour), tsp.names[shown_tour[0]]])
        st.caption(f"Iteration {replay_iter} · {shown_km:.1f} km · {route_str}")

    map_col, heat_col = st.columns([1.35, 1.0], gap="medium")
    with map_col:
        st.plotly_chart(
            pheromone_route_map(
                tsp,
                tau_view,
                rec=rec_view,
                route_choice=route_choice,
            ),
            width="stretch",
            config={"displaylogo": False},
        )
    with heat_col:
        st.plotly_chart(
            pheromone_heatmap(tsp, tau_view, replay_iter),
            width="stretch",
            config={"displaylogo": False},
        )

    if replay_iter >= 1:
        st.divider()
        st.subheader(f"2. Step-by-step: how Iteration {replay_iter}'s best loop is traversed from {tsp.names[0]}")
        best_loop = rec_view.iter_best_tour
        tau_before_view = outcome.initial_tau if replay_iter == 1 else outcome.history[replay_iter - 2].tau
        decisions = explain_tour_decisions(
            best_loop,
            tau_before_view,
            tsp.distances,
            alpha=outcome.alpha,
            beta=outcome.beta,
        )
        cur_step = _safe_int_state("ex4_decision_step", 1, 1, len(decisions))

        s_prev, s_next, s_slide = st.columns([0.8, 0.8, 4.0])
        s_prev.button(
            "◀ Step",
            key="ex4_step_prev",
            width="stretch",
            disabled=(cur_step <= 1),
            on_click=_set_decision_step,
            args=(max(1, cur_step - 1),),
        )
        s_next.button(
            "Step ▶",
            key="ex4_step_next",
            width="stretch",
            disabled=(cur_step >= len(decisions)),
            on_click=_set_decision_step,
            args=(min(len(decisions), cur_step + 1),),
        )
        with s_slide:
            step_idx = st.slider(
                "Construction step",
                min_value=1,
                max_value=len(decisions),
                key="ex4_decision_step",
            )

        dec = decisions[step_idx - 1]
        walked_prefix = " → ".join(tsp.names[i] for i in best_loop[: step_idx + 1])
        st.caption(
            f"Ants spawn across different cities during exploration to avoid dead-end closing legs; "
            f"here we trace the winning loop from **{tsp.names[0]}** under τ^(t−1) "
            f"(P(j) ∝ τ^{outcome.alpha:.1f} · η^{outcome.beta:.1f}). Path so far: **{walked_prefix}**"
        )

        d_left, d_right = st.columns([1.2, 1.0], gap="medium")
        with d_left:
            st.plotly_chart(
                decision_probabilities_chart(tsp, dec),
                width="stretch",
                config={"displaylogo": False},
            )
        with d_right:
            rows = [
                {
                    "Candidate": tsp.names[c],
                    "Dist (km)": round(d_km, 1),
                    "τ^α": f"{ta:.3g}",
                    "η^β": f"{eb:.2e}",
                    "P (%)": round(100.0 * p, 2),
                    "Chosen": "✓" if c == dec.chosen_city else "",
                }
                for c, d_km, ta, eb, p in zip(
                    dec.candidates,
                    dec.distances_km,
                    dec.tau_alpha,
                    dec.eta_beta,
                    dec.probabilities,
                )
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

with discussion:
    st.header("4. Discussion")
    st.markdown(r"""
### Expected vs. Observed Findings

- **Heuristic guidance ($\beta$) drives early quality:** At iteration 0, pheromones are completely uniform,
  so every ant relies purely on $\eta_{ij}^\beta$. Setting $\beta \in [3, 5]$ (with $\alpha = 1$) immediately
  steers early ants away from long cross-country hops while keeping enough randomness to explore alternatives.
- **Why 6 cities converge in Iteration 1:** With 6 cities there are only $(6-1)!/2 = 60$ distinct round trips,
  so 35 ants guided by $\beta=4$ typically hit the optimal tour right away while the colony mean continues
  to fluctuate above it due to ongoing stochastic exploration. Try selecting **10–15 cities** (or lowering $\beta$)
  to observe gradual multi-iteration improvements.
- **Parameter sensitivity:**
  - Setting $\alpha$ too high (or $\rho$ too low) can lock the colony onto a suboptimal tour found in early iterations.
  - Setting $\beta = 0$ removes distance awareness entirely; early tours become near-random and take far more
    iterations to stabilize.
  - Setting $\rho$ very close to $1$ wipes out historical memory every iteration, preventing cumulative trail learning.

### Efficiency & Comparison with Exercise 3 (Simulated Annealing)

- **Evaluation budget:** Standard Ant System constructs $n_{\text{ants}}$ complete tours per iteration, so
  $100$ iterations with $35$ ants uses **$3,500$ tour evaluations**, compared to $501$ single-neighbor
  evaluations in our default SA run.
- **Exploration mechanism:** SA explores sequentially along one trajectory via inversion moves; ACO builds
  tours constructively from scratch every iteration, sharing edge-level memory across the entire colony.

### Limitations & Possible Improvements

1. **No pheromone bounds (stagnation risk):** In Standard AS, $\tau_{ij}$ on unused edges decays exponentially
   while popular edges grow unchecked, potentially trapping the colony in a local optimum.
   - *Improvement:* **Max-Min Ant System (MMAS)** clamps $\tau_{ij} \in [\tau_{\min}, \tau_{\max}]$ and lets only
     the iteration-best or global-best ant deposit pheromone.
2. **Every ant deposits pheromone:** Weak tours still add small amounts of pheromone in Standard AS, slightly
   diluting reinforcement of the best edges.
   - *Improvement:* **Elitist Ant System** or **Rank-based AS** weights the best tour(s) more strongly.
3. **Lack of local refinement:** Constructive edges can still cross slightly on larger city maps.
   - *Improvement:* Apply a fast **2-opt local search** pass to ant tours before depositing pheromone.
""")
