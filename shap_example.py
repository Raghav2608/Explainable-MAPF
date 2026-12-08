import itertools
import math
from pymapf import pymapf
from pymapf.pymapf.core.graph import ExplicitGraph, naive_partition_into_k_components

# ---------------------------------------------------------
# 1. Define 2D Obstacle Grid & Agents
#    0 = free cell, 1 = static obstacle
#    Central row (row 3) has a 1-cell choke point at (3, 3)
# ---------------------------------------------------------
GRID = pymapf.GridMap([
    [0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 1, 1, 0],
    [0, 1, 1, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0],  # Horizontal corridor + vertical choke point
    [0, 1, 1, 0, 1, 1, 0],
    [0, 1, 1, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0],
])

# Agents a0 & a1 cross paths through (3, 3); a2 operates in an isolated corner
AGENTS = [
    pymapf.Agent("a0", start=(3, 1), goal=(3, 5)),
    pymapf.Agent("a1", start=(3, 5), goal=(3, 1)),
    pymapf.Agent("a2", start=(6, 4), goal=(6, 6)),
    pymapf.Agent("a3", start=(0, 0), goal=(0, 1)),
    pymapf.Agent("a4", start=(0, 2), goal=(0, 0))
]


from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pymapf.pymapf.core.graph import Node,ExplicitGraph

def visualize_regions(
    graph: ExplicitGraph,
    regions: List[ExplicitGraph],
    ax: Optional[plt.Axes] = None,
    show_labels: bool = True,
    title: str = "Graph Partition Regions",
) -> plt.Axes:
    """Visualizes partitioned subgraph regions on an ExplicitGraph.

    Colors nodes and internal edges by region, draws cut edges between regions
    as dashed lines, and renders blocked nodes in black.

    Args:
        graph: The full parent ExplicitGraph.
        regions: List of induced subgraphs returned by partition_into_k_components.
        ax: Optional matplotlib Axes to draw onto.
        show_labels: Whether to draw node IDs inside/next to vertices.
        title: Plot title.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 7))

    # Map each free node to its region index
    node_to_region: Dict[Node, int] = {}
    for idx, sub in enumerate(regions):
        for node in sub.nodes:
            node_to_region[node] = idx

    # Use stored (y, x) positions or generate a simple force-directed layout
    if graph.positions:
        # Convert (y, x) -> (x, y) for standard matplotlib plotting
        pos: Dict[Node, Tuple[float, float]] = {
            n: (coords[1], coords[0]) for n, coords in graph.positions.items()
        }
    else:
        pos = _fallback_layout(graph)

    # Generate distinct colors for each region
    cmap = plt.get_cmap("tab20" if len(regions) <= 20 else "hsv")
    colors = [mcolors.to_hex(cmap(i / max(len(regions), 1))) for i in range(len(regions))]

    # 1. Draw all edges (distinguishing internal edges vs. cross-region cut edges)
    drawn_edges = set()
    for u, v in graph.edges:
        edge_key = (u, v) if not graph.is_undirected() else tuple(sorted((u, v), key=str))
        if edge_key in drawn_edges or u not in pos or v not in pos:
            continue
        drawn_edges.add(edge_key)

        x_vals = [pos[u][0], pos[v][0]]
        y_vals = [pos[u][1], pos[v][1]]

        r_u = node_to_region.get(u)
        r_v = node_to_region.get(v)

        if r_u is not None and r_u == r_v:
            # Intra-region edge
            ax.plot(x_vals, y_vals, color=colors[r_u], linewidth=2.0, zorder=1)
        else:
            # Cross-region transition edge (or edge touching a blocked node)
            ax.plot(
                x_vals,
                y_vals,
                color="#888888",
                linestyle="--",
                linewidth=1.0,
                alpha=0.7,
                zorder=1,
            )

    # 2. Draw nodes grouped by region
    for idx, sub in enumerate(regions):
        xs = [pos[n][0] for n in sub.nodes if n in pos]
        ys = [pos[n][1] for n in sub.nodes if n in pos]
        ax.scatter(
            xs,
            ys,
            c=colors[idx],
            s=180,
            edgecolors="black",
            linewidths=0.8,
            label=f"Region {idx} (n={len(sub)})",
            zorder=2,
        )

    # 3. Draw blocked nodes (if any) in black
    blocked_nodes = [n for n in graph.nodes if not graph.is_free(n) and n in pos]
    if blocked_nodes:
        ax.scatter(
            [pos[n][0] for n in blocked_nodes],
            [pos[n][1] for n in blocked_nodes],
            c="black",
            marker="s",
            s=160,
            label="Blocked",
            zorder=2,
        )

    # 4. Draw node labels
    if show_labels:
        for n, (x, y) in pos.items():
            ax.text(
                x,
                y,
                str(n),
                fontsize=8,
                ha="center",
                va="center",
                color="white" if n in blocked_nodes else "black",
                fontweight="bold",
                zorder=3,
            )

    # Invert y-axis if using grid coordinates (row 0 at top, matching GridMap)
    if graph.positions:
        ax.invert_yaxis()

    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    if len(regions) <= 15:
        ax.legend(loc="best", fontsize=8, framealpha=0.9)
    plt.savefig("paritions.jpeg")
    plt.tight_layout()
    return ax


def _fallback_layout(graph: ExplicitGraph, iterations: int = 50) -> Dict[Node, Tuple[float, float]]:
    """Simple Fruchterman-Reingold style layout when graph.positions is empty."""
    import math
    import random

    rng = random.Random(42)
    nodes = graph.nodes
    pos = {n: (rng.uniform(-1, 1), rng.uniform(-1, 1)) for n in nodes}
    k = math.sqrt(1.0 / max(len(nodes), 1))

    for step in range(iterations):
        disp = {n: [0.0, 0.0] for n in nodes}
        # Repulsion
        for i, u in enumerate(nodes):
            for v in nodes[i + 1 :]:
                dx = pos[u][0] - pos[v][0]
                dy = pos[u][1] - pos[v][1]
                dist = math.hypot(dx, dy) or 1e-4
                force = (k * k) / dist
                disp[u][0] += (dx / dist) * force
                disp[u][1] += (dy / dist) * force
                disp[v][0] -= (dx / dist) * force
                disp[v][1] -= (dy / dist) * force
        # Attraction
        for u, v in graph.edges:
            dx = pos[u][0] - pos[v][0]
            dy = pos[u][1] - pos[v][1]
            dist = math.hypot(dx, dy) or 1e-4
            force = (dist * dist) / k
            disp[u][0] -= (dx / dist) * force
            disp[u][1] -= (dy / dist) * force
            disp[v][0] += (dx / dist) * force
            disp[v][1] += (dy / dist) * force

        temp = 0.1 * (1.0 - step / iterations)
        for n in nodes:
            dx, dy = disp[n]
            dist = math.hypot(dx, dy) or 1e-4
            pos[n] = (
                pos[n][0] + (dx / dist) * min(dist, temp),
                pos[n][1] + (dy / dist) * min(dist, temp),
            )
    return pos
# ---------------------------------------------------------
# 2. Solver Wrapper & Cost Metrics
# ---------------------------------------------------------
from typing import List
def solve_instance(
    grid: pymapf.GridMap,
    agents: list[pymapf.Agent],
    solver_name: str = "int-cbs",
    relaxed_partitions: List[ExplicitGraph] = []
):
    """Solves a one-shot MAPF instance and returns (solution, sum_of_costs, makespan)."""
    if not agents:
        return None, 0, 0

    problem = pymapf.MAPFProblem(grid, agents)
    solution = pymapf.solve(problem, solver_name,relaxed_areas=relaxed_partitions)
    return solution, solution.sum_of_costs, solution.makespan


# ---------------------------------------------------------
# 3. Coalition Value Function v(S) & Exact Shapley Attribution
# ---------------------------------------------------------
def compute_shapley_blame(
    grid: pymapf.GridMap,
    agents: list[pymapf.Agent],
    solver_name: str = "cbs",
    k: int = 5
) -> tuple[dict[str, float], float]:
    """
    Computes exact Shapley attribution for multi-agent coordination delay:
        v(S) = SumOfCosts(Sim(S)) - sum_{i in S} SoloShortestPath(i)
    """
    graph = ExplicitGraph.from_grid(grid)
    graph_partitions = naive_partition_into_k_components(graph,k)
    n_paritions = len(graph_partitions)
    indices = list(range(n_paritions))

    # Baseline unobstructed shortest-path cost for each individual agent
    actual_cost = solve_instance(grid,agents, solver_name)[1]

    # Cache coalition values v(S) across all 2^N subsets
    v_cache: dict[tuple[int, ...], float] = {(): 0.0}
    for r in range(1, n_paritions + 1):
        for subset in itertools.combinations(indices, r):
            sub_paritions = [graph_partitions[i] for i in subset]
            _, coalition_soc, _ = solve_instance(grid,agents, solver_name,sub_paritions)
            v_cache[subset] = float(actual_cost - coalition_soc)

    # Exact Shapley formula
    shapley_scores = {i: 0.0 for i in indices}
    n_fact = math.factorial(n_paritions)

    for i in indices:
        others = [j for j in indices if j != i]
        for r in range(len(others) + 1):
            weight = (math.factorial(r) * math.factorial(n_paritions - r - 1)) / n_fact
            for subset in itertools.combinations(others, r):
                s_without = tuple(sorted(subset))
                s_with = tuple(sorted(subset + (i,)))
                marginal_delay = v_cache[s_with] - v_cache[s_without]
                shapley_scores[indices[i]] += weight * marginal_delay

    total_system_delay = v_cache[tuple(indices)]
    return shapley_scores, total_system_delay, graph_partitions


# ---------------------------------------------------------
# 4. Run Solver Comparison & Blame Attribution
# ---------------------------------------------------------
if __name__ == "__main__":
    # solvers = ["cbs", "wcbs", "prioritized", "pibt", "lacam", "lns"]
    solvers = ["int-cbs"]

    print("=== Multi-Solver Comparison ===")
    for solver in solvers:
        try:
            sol, soc, ms = solve_instance(GRID, AGENTS, solver_name=solver)
            blame, total_delay, partitions = compute_shapley_blame(GRID, AGENTS, solver_name=solver)
            print(f"\nSolver: {solver.upper()} (vali d={sol.is_valid()})")
            print(f"  Sum-of-Costs: {soc} | Makespan: {ms} | Total Coordination Delay: {total_delay}")
            for parition_number, phi in blame.items():
                print(f"Partition {parition_number} Blame (phi_{parition_number}): {phi:.2f} steps")
        except Exception as e:
            raise e
            print(f"\nSolver {solver} skipped: {e}")

    # Inspect CBS paths and optionally save a plot if pymapf[viz] is installed
    cbs_problem = pymapf.MAPFProblem(GRID, AGENTS)
    cbs_sol = pymapf.solve(cbs_problem, "cbs")
    print("\n=== CBS Trajectories ===")
    for name, path in cbs_sol.paths.items():
        print(f"  {name}: {path}")

    try:
        from pymapf.pymapf import viz
        fig = viz.animate_solution(cbs_sol, cbs_problem)
        ax = visualize_regions(ExplicitGraph.from_grid(GRID),partitions)
        fig.save("solution-movie.gif")
        # viz.save(fig, "cbs_plan.png")
        print("Saved plot to cbs_plan.png")
    except ImportError:
        pass