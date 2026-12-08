import itertools
import math
from pymapf import pymapf
from pymapf.pymapf.core.graph import ExplicitGraph, naive_partition_into_k_components, Node
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from utils.visualisation_functions import visualize_regions_as_grid,visualize_regions
from scenarios import SCENARIOS
from pymapf.pymapf import viz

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

from pathlib import Path
def shapely_experiment(solver):
    for name, scene in SCENARIOS.items():
        if name != "dual_path_bypass":
            continue
        
        GRID = scene["grid"]
        AGENTS = scene["agents"]
        sol, soc, ms = solve_instance(GRID, AGENTS, solver_name=solver)
        blame, total_delay, partitions = compute_shapley_blame(GRID, AGENTS, solver_name=solver)
    
        out_dir = Path("diagrams") / solver / name
        out_dir.mkdir(parents=True, exist_ok=True)

        grid_path = out_dir / "partition_grid.jpeg"
        gif_path = out_dir / "solution.gif"
        blame_path = out_dir / "blame.txt"

        # Format the summary and partition blame lines
        lines = [
            f"Scenario: {name}",
            f"Solver: {solver.upper()} (valid={sol.is_valid()})",
            f"  Sum-of-Costs: {soc} | Makespan: {ms} | Total Coordination Delay: {total_delay}",
        ]
        for partition_number, phi in blame.items():
            lines.append(f"  Partition {partition_number} Blame (phi_{partition_number}): {phi:.2f} steps")

        report_text = "\n".join(lines)

        # Print to console and write to text file
        print(f"\n{report_text}")
        (blame_path).write_text(report_text + "\n", encoding="utf-8")
        fig = viz.animate_solution(sol,pymapf.MAPFProblem(GRID,AGENTS))
        ax = visualize_regions_as_grid(ExplicitGraph.from_grid(GRID),partitions,save_path=grid_path)
        fig.save(gif_path)

# ---------------------------------------------------------
# 4. Run Solver Comparison & Blame Attribution
# ---------------------------------------------------------
if __name__ == "__main__":
    # solvers = ["cbs", "wcbs", "prioritized", "pibt", "lacam", "lns"]
    solvers = ["int-cbs"]
    shapely_experiment("int-cbs")
    