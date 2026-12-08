from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pymapf.pymapf.core.graph import Node,ExplicitGraph
from pathlib import Path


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

def visualize_regions(
    graph: ExplicitGraph,
    regions: List[ExplicitGraph],
    ax: Optional[plt.Axes] = None,
    show_labels: bool = True,
    title: str = "Graph Partition Regions",
    save_path: str | Path = "partitions.png"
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
    plt.savefig(save_path)
    plt.tight_layout()
    return ax


from typing import Dict, List, Optional
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


def visualize_regions_as_grid(
    graph: ExplicitGraph,
    regions: List[ExplicitGraph],
    ax: Optional[plt.Axes] = None,
    show_labels: bool = True,
    show_cut_boundaries: bool = True,
    title: str = "Partitioned Region Grid",
    save_path: str | Path = "partitions_grid.png"
) -> plt.Axes:
    """Visualizes partitioned regions as a 2D square box grid.

    Maps each node's (y, x) position to a grid cell, colors cells by region,
    renders blocked cells in black, and draws thick borders along region cuts.

    Args:
        graph: The full parent ExplicitGraph (must have (y, x) positions).
        regions: List of induced subgraphs returned by partition_into_k_components.
        ax: Optional matplotlib Axes to draw onto.
        show_labels: Whether to draw node IDs inside each grid cell.
        show_cut_boundaries: Whether to draw bold lines between different regions.
        title: Plot title.
    """
    if not graph.positions:
        raise ValueError("graph.positions is required to render a square grid.")

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 8))

    # Map each free node to its region index
    node_to_region: Dict[Node, int] = {}
    for idx, sub in enumerate(regions):
        for node in sub.nodes:
            node_to_region[node] = idx

    # Determine grid dimensions from (y, x) coordinates
    ys = [coords[0] for coords in graph.positions.values()]
    xs = [coords[1] for coords in graph.positions.values()]
    min_y, max_y = int(min(ys)), int(max(ys))
    min_x, max_x = int(min(xs)), int(max(xs))

    rows = max_y - min_y + 1
    cols = max_x - min_x + 1

    # Grid state codes:
    # -2 = empty / out-of-bounds (white)
    # -1 = blocked cell (black)
    #  0..N-1 = region index
    grid = np.full((rows, cols), fill_value=-2, dtype=int)
    pos_to_node = {}

    for node, (y, x) in graph.positions.items():
        r, c = int(y - min_y), int(x - min_x)
        pos_to_node[(r, c)] = node
        if not graph.is_free(node):
            grid[r, c] = -1
        elif node in node_to_region:
            grid[r, c] = node_to_region[node]

    # Build discrete colormap: [-2: white, -1: black, 0..N-1: region colors]
    base_cmap = plt.get_cmap("tab20" if len(regions) <= 20 else "hsv")
    region_colors = [
        mcolors.to_hex(base_cmap(i / max(len(regions), 1)))
        for i in range(len(regions))
    ]
    all_colors = ["#ffffff", "#000000"] + region_colors
    cmap = mcolors.ListedColormap(all_colors)

    # Shift values by +2 so -2 -> 0, -1 -> 1, 0 -> 2, etc.
    ax.imshow(grid + 2, cmap=cmap, vmin=0, vmax=len(all_colors) - 1, aspect="equal")

    # Draw thin grid lines around every square cell
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="#cccccc", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Draw thick black borders between cells belonging to different regions
    if show_cut_boundaries:
        for r in range(rows):
            for c in range(cols):
                curr = grid[r, c]
                if curr < 0:
                    continue
                # Check right neighbor
                if c + 1 < cols and grid[r, c + 1] >= 0 and grid[r, c + 1] != curr:
                    ax.plot([c + 0.5, c + 0.5], [r - 0.5, r + 0.5], color="black", linewidth=2.2)
                # Check bottom neighbor
                if r + 1 < rows and grid[r + 1, c] >= 0 and grid[r + 1, c] != curr:
                    ax.plot([c - 0.5, c + 0.5], [r + 0.5, r + 0.5], color="black", linewidth=2.2)

    # Draw node labels inside cells
    if show_labels:
        for (r, c), node in pos_to_node.items():
            is_blocked = grid[r, c] == -1
            ax.text(
                c,
                r,
                str(node),
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="white" if is_blocked else "black",
            )

    # Build legend matching the original function
    if len(regions) <= 15:
        handles = [
            mpatches.Patch(color=region_colors[i], label=f"Region {i} (n={len(sub)})")
            for i, sub in enumerate(regions)
        ]
        if np.any(grid == -1):
            handles.append(mpatches.Patch(color="black", label="Blocked"))
        ax.legend(
            handles=handles,
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            fontsize=8,
            framealpha=0.9,
        )

    ax.set_xticks(range(cols))
    ax.set_xticklabels(range(min_x, max_x + 1))
    ax.set_yticks(range(rows))
    ax.set_yticklabels(range(min_y, max_y + 1))
    ax.set_title(title)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    return ax