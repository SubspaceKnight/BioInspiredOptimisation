"""Exercise 3: minimal, interactive Simulated Annealing TSP experiment."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from bio_inspired_optimisation.simulated_annealing import simulated_annealing
from bio_inspired_optimisation.tsp_data import (
    DEMO_CITIES,
    available_cities,
    build_tsp_from_zip,
    demo_tsp,
    load_local_routes,
)

st.set_page_config(page_title="Exercise 03 · Simulated Annealing", page_icon="🗺️", layout="wide")
st.title("Exercise 03 — Simulated Annealing")
st.caption("Travelling Salesman Problem (TSP) · Austrian cities · Minimize travel distance")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@st.cache_data(show_spinner=False)
def _get_city_names(content: bytes) -> list[str]:
    return available_cities(content)


@st.cache_data(show_spinner=False)
def _load_roads(content: bytes, names: tuple[str, ...]):
    return build_tsp_from_zip(content, names)


def route_map(data, tour: tuple[int, ...]):
    """Display one closed tour; with official data, draw the actual road shapes."""
    fig = go.Figure()
    legs = [*tour, tour[0]]
    for i, j in zip(legs, legs[1:]):
        key = (min(i, j), max(i, j))
        points = data.shapes[key]
        if i > j:
            points = tuple(reversed(points))
        fig.add_trace(
            go.Scattermap(
                lon=[p[0] for p in points],
                lat=[p[1] for p in points],
                mode="lines",
                line={"width": 3, "color": "#0089D6"},
                hoverinfo="text",
                text=f"{data.names[i]} → {data.names[j]}",
                showlegend=False,
            )
        )
    start = data.names[tour[0]]
    for position, city_id in enumerate(tour):
        city = data.names[city_id]
        lon, lat = data.coordinates[city]
        fig.add_trace(
            go.Scattermap(
                lon=[lon], lat=[lat], mode="markers+text",
                text=[f"{position + 1}. {city}"],
                textposition="top right",
                marker={"size": 13 if position == 0 else 10, "color": "#D53F46" if position == 0 else "#163F65"},
                hovertext=f"{city} {'(start and finish)' if city == start else ''}",
                hoverinfo="text", showlegend=False,
            )
        )
    locs = np.asarray(list(data.coordinates.values()))
    fig.update_layout(
        height=490,
        map={"style": "open-street-map", "zoom": 5.7 if len(data.names) > 5 else 6.5,
             "center": {"lon": float(locs[:, 0].mean()), "lat": float(locs[:, 1].mean())}},
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
    )
    return fig


with st.sidebar:
    st.header("Settings")
    # Load official road data automatically if present in the project.
    # Supports BOTH data/routes.zip and extracted JSON files in data/routes/.
    try:
        blob, local_source = load_local_routes(PROJECT_ROOT)
    except (ValueError, OSError) as exc:
        st.error(f"Could not load local route data: {exc}")
        st.stop()

    if blob is not None:
        st.success(f"Road data loaded automatically: `{local_source}`")
    else:
        upload = st.file_uploader(
            "Lecturer's routes.zip", type="zip",
            help="Only needed if no route data is stored in the project's data folder.",
        )
        blob = upload.getvalue() if upload is not None else None
        if blob is None:
            st.caption("No route data found under `data/routes.zip` or `data/routes/`. Using demo distances.")

    if blob is None:
        city_options = list(DEMO_CITIES)
        st.caption("Demo data: air-line distances. Upload routes.zip for the actual task.")
    else:
        try:
            city_options = _get_city_names(blob)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

    preferred = [name for name in ("Graz", "Vienna", "Linz", "Salzburg", "Klagenfurt", "Innsbruck") if name in city_options]
    if len(preferred) < 4:
        preferred = city_options[:6]
    selected = st.multiselect("Cities (start with 5–6)", city_options, default=preferred)
    if len(selected) < 4:
        st.warning("Please select at least four cities.")
        st.stop()
    start = st.selectbox("Starting city", selected, index=0)
    names = (start, *[name for name in selected if name != start])
    iterations = st.slider("Iterations", min_value=50, max_value=2000, value=500, step=50)
    temperature = st.number_input("Initial temperature T₀ (km)", 1.0, 1000.0, 150.0, 10.0)
    cooling = st.slider("Cooling factor α", 0.900, 1.000, 0.995, 0.001, format="%.3f")
    seed = st.number_input("Seed", min_value=0, value=42, step=1)

intro, methods, results, discussion = st.tabs(["1. Introduction", "2. Methods", "3. Results", "4. Discussion"])

with intro:
    st.markdown(r"""
**Simulated Annealing (SA)** is a single-solution optimization method. Unlike Hill Climbing,
it can sometimes accept a **worse** solution to escape local minima.

**Problem:** Find the shortest round trip that visits every selected city exactly once and returns to the start.
We minimize the **total road distance**. With $n$ cities, a route is a permutation of city indices.
""")

with methods:
    st.markdown(r"""
### How our Simulated Annealing works

**Goal:** Find the shortest round trip through the selected Austrian cities. We visit each city **exactly once** and return to the start.

**1. Start with one random route**

- A solution is a **permutation** (an ordering) of the selected cities.
- The chosen starting city always stays at position 1; the remaining cities start in a random order.
- We use the **road distances** from the provided dataset, not straight-line distances (when the official dataset is loaded).

For example, our initial route might be:

`Graz → Linz → Salzburg → Klagenfurt → Graz`

Its total distance is the sum of **all legs**, including the return to Graz:

$$
L(\pi)=\sum_{i=1}^{n}d(\pi_i,\pi_{i+1}),
\qquad\pi_{n+1}=\pi_1
$$

**2. Generate one neighbor (inversion mutation)**

- Randomly choose **two different positions**, excluding the fixed starting city.
- Reverse the section between those positions (both endpoints included).
- This keeps every city exactly once in the route.

**Example:** Reverse the positions of Linz and Salzburg:

`Graz → Linz → Salzburg → Klagenfurt → Graz`  
`Graz → Salzburg → Linz → Klagenfurt → Graz`

We evaluate **one** new candidate route per iteration.

**3. Decide whether to accept the neighbor**

First calculate the difference between the new and current route:

$$
\Delta=L_{new}-L_{current}
$$

- **If $\Delta\leq 0$:** The route is shorter or equal in length → **always accept**.
- **If $\Delta>0$:** The route is longer → **sometimes accept**, with probability:

$$
P(\mathrm{accept})=e^{-\Delta/T}
$$

**Example:** The new route is **50 km longer** and the current temperature is **100 km**:

$$
P=e^{-50/100}\approx0.607\;\;(60.7\%)
$$

So the algorithm would accept this worse route with about **61% probability**. A random number between 0 and 1 decides whether it is accepted.

**Why accept worse routes?** To sometimes escape a **local minimum**. Unlike Hill Climbing, we are allowed to temporarily move to a worse solution.

**4. Cool down over time**

We use **geometric cooling**:

$$
T_k=T_0\cdot\alpha^k
$$

- **High temperature $T$:** Longer routes are more likely to be accepted → more **exploration**.
- **Low temperature $T$:** Longer routes are rarely accepted → more **exploitation**.
- The temperature changes each iteration, regardless of whether a candidate was accepted.

**5. Save the best route and stop**

- **Current route:** The route the algorithm is using now. It may become longer after an accepted worse move.
- **Best-so-far route:** The shortest route found at any time. It can **never get worse**.
- Stop after the chosen number of iterations and return the **best-so-far route**.

### Parameters

| Setting | What it controls | Effect |
| :--- | :--- | :--- |
| **Cities** | Which cities are included | More cities = more possible tours; a harder problem. |
| **Starting city** | Which city is listed first | Kept fixed during mutations; the tour returns there. |
| **Iterations** | Number of proposed neighbors | More iterations = more search time and evaluations. |
| **Initial temperature $T_0$** | Starting willingness to accept worse routes | Higher $T_0$ = more exploration at the beginning. |
| **Cooling factor $\alpha$** | How quickly $T$ decreases | Closer to 1 = slower cooling; e.g., 0.995 cools more slowly than 0.900. |
| **Seed** | Random-number generator start value | Same seed + same settings = reproducible route search. |

**Evaluations:** We evaluate the initial route once and then one candidate per iteration:

$$
\boxed{\mathrm{evaluations}=\mathrm{iterations}+1}
$$

**Important:** We keep **one current solution**, not a population. We do **not** check every possible route, so the global optimum is not guaranteed.
""")

with results:
    if blob is None:
        st.warning("**DEMO ONLY:** Distances are straight-line estimates, not the lecturer's driving routes. "
                   "Upload the official `routes.zip` in the sidebar for the required road-distance experiment.")
    else:
        st.success("Using the provided road-route geometries to calculate tour lengths.")

    key = (hashlib.sha256(blob).hexdigest() if blob is not None else "demo",
           names, iterations, temperature, cooling, seed)
    if st.button("Run Simulated Annealing", type="primary"):
        try:
            with st.spinner("Optimizing route..."):
                tsp = _load_roads(blob, names) if blob is not None else demo_tsp(names)
                outcome = simulated_annealing(
                    tsp.distances, iterations=iterations,
                    initial_temperature=temperature, cooling_rate=cooling, seed=seed,
                )
            st.session_state["ex3_last_run"] = (key, tsp, outcome)
        except (ValueError, KeyError) as exc:
            st.error(f"Cannot run the experiment: {exc}")

    last = st.session_state.get("ex3_last_run")
    if last is None or last[0] != key:
        st.info("Click **Run Simulated Annealing** to show the results.")
    else:
        _, tsp, outcome = last
        start_km, best_km = outcome.current_km[0], outcome.best_km[-1]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Initial route", f"{start_km:,.1f} km")
        m2.metric("Best route", f"{best_km:,.1f} km", f"{-100*(start_km-best_km)/start_km:.1f}% vs. start", delta_color="inverse")
        m3.metric("Fitness evaluations", outcome.evaluations)
        m4.metric("Accepted worse moves", outcome.accepted_worse)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(range(len(outcome.best_km))), y=outcome.best_km,
                                 name="Best distance", mode="lines", line={"width": 3}))
        fig.add_trace(go.Scatter(x=list(range(len(outcome.current_km))), y=outcome.current_km,
                                 name="Current distance", mode="lines", opacity=0.6))
        fig.update_layout(title="Distance over iterations", xaxis_title="Iteration",
                          yaxis_title="Tour distance (km)", height=330, margin={"t": 50, "b": 30})
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Route replay")
        index = st.slider("Show route after iteration", min_value=0, max_value=iterations,
                          value=iterations)
        show = st.radio("Which route?", ["Best found so far", "Current route"], horizontal=True)
        tour = outcome.best_routes[index] if show == "Best found so far" else outcome.routes[index]
        length = outcome.best_km[index] if show == "Best found so far" else outcome.current_km[index]
        st.caption(f"Iteration {index} · {length:.1f} km · "
                   + " → ".join([*(tsp.names[i] for i in tour), tsp.names[tour[0]]]))
        st.plotly_chart(route_map(tsp, tour), use_container_width=True)
        st.caption(f"Computation time: {outcome.elapsed_seconds:.3f} s. "
                   "The current route can become worse; the best-so-far route never does.")

with discussion:
    st.markdown(r"""
**Exploration vs. exploitation:** At high temperature, SA sometimes accepts longer tours,
which can help escape local minima. Cooling gradually makes the search more greedy.

**Limitations:** Results depend on the seed, neighborhood, temperature and number of iterations.
SA does **not guarantee** the globally shortest route. For stronger conclusions, repeat the experiment
with different seeds and compare the final distances.

**Compared with Hill Climbing:** HC rejects worse moves; SA sometimes accepts them.
**Compared with Genetic Algorithms:** SA searches with one route rather than a population.
""")
