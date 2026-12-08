from pymapf import pymapf

SCENARIOS = {
    "baseline_cross": {
        "description": "Original 7x7 horizontal corridor + vertical choke point at (3, 3)",
        "grid": pymapf.GridMap([
            [0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 0, 1, 1, 0],
            [0, 1, 1, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 0, 1, 1, 0],
            [0, 1, 1, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]),
        "agents": [
            pymapf.Agent("a0", start=(3, 1), goal=(3, 5)),
            pymapf.Agent("a1", start=(3, 5), goal=(3, 1)),
            pymapf.Agent("a2", start=(6, 4), goal=(6, 6)),
            pymapf.Agent("a3", start=(0, 0), goal=(0, 1)),
            pymapf.Agent("a4", start=(0, 2), goal=(0, 0)),
        ],
    },
    "single_bridge": {
        "description": "2-vs-1 asymmetric contention across a 1-cell bridge at (3, 3) + 2 dummy agents",
        "grid": pymapf.GridMap([
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ]),
        "agents": [
            pymapf.Agent("a0", start=(2, 1), goal=(2, 5)),
            pymapf.Agent("a1", start=(4, 1), goal=(4, 5)),
            pymapf.Agent("a2", start=(3, 5), goal=(3, 1)),
            pymapf.Agent("a3", start=(0, 0), goal=(0, 2)),
            pymapf.Agent("a4", start=(6, 6), goal=(6, 4)),
        ],
    },
    "four_way_intersection": {
        "description": "Symmetric 4-way cross-traffic converging at (3, 3) + 1 stationary agent",
        "grid": pymapf.GridMap([
            [1, 1, 0, 0, 0, 1, 1],
            [1, 1, 0, 0, 0, 1, 1],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 1, 1],
            [1, 1, 0, 0, 0, 1, 1],
        ]),
        "agents": [
            pymapf.Agent("a0", start=(3, 1), goal=(3, 5)),
            pymapf.Agent("a1", start=(3, 5), goal=(3, 1)),
            pymapf.Agent("a2", start=(1, 3), goal=(5, 3)),
            pymapf.Agent("a3", start=(5, 3), goal=(1, 3)),
            pymapf.Agent("a4", start=(2, 2), goal=(2, 2)),
        ],
    },
    "tight_four_way": {
        "description": "Single-cell 4-way crossroad at (3, 3) with 4 passing alcoves + 1 stationary agent",
        "grid": pymapf.GridMap([
            [1, 1, 1, 0, 1, 1, 1],
            [1, 1, 1, 0, 1, 1, 1],
            [1, 1, 0, 0, 0, 1, 1],
            [0, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 1, 1],
            [1, 1, 1, 0, 1, 1, 1],
            [1, 1, 1, 0, 1, 1, 1],
        ]),
        "agents": [
            pymapf.Agent("a0", start=(3, 1), goal=(3, 5)),
            pymapf.Agent("a1", start=(3, 5), goal=(3, 1)),
            pymapf.Agent("a2", start=(1, 3), goal=(5, 3)),
            pymapf.Agent("a3", start=(5, 3), goal=(1, 3)),
            pymapf.Agent("a4", start=(2, 2), goal=(2, 2)),
        ],
    },
    "cascading_corridor": {
        "description": "Single-lane U-corridor with 1 passing bay at (2, 3) testing downstream blame",
        "grid": pymapf.GridMap([
            [1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 1],
            [1, 0, 1, 1, 1, 0, 1],
            [1, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1],
        ]),
        "agents": [
            pymapf.Agent("a0", start=(5, 1), goal=(1, 6)),
            pymapf.Agent("a1", start=(1, 1), goal=(5, 1)),
            pymapf.Agent("a2", start=(1, 2), goal=(5, 5)),
            pymapf.Agent("a3", start=(5, 5), goal=(1, 0)),
            pymapf.Agent("a4", start=(1, 4), goal=(1, 5)),
        ],
    },
    "dual_path_bypass": {
        "description": "Direct upper corridor vs. longer lower bypass loop + isolated island dummy",
        "grid": pymapf.GridMap([
            [1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1],
        ]),
        "agents": [
            pymapf.Agent("a0", start=(1, 1), goal=(1, 5)),
            pymapf.Agent("a1", start=(1, 5), goal=(1, 1)),
            pymapf.Agent("a2", start=(1, 2), goal=(1, 6)),
            pymapf.Agent("a3", start=(5, 1), goal=(5, 5)),
            pymapf.Agent("a4", start=(3, 2), goal=(3, 4)),
        ],
    },
}

# Example usage:
# for name, cfg in SCENARIOS.items():
#     blame, total_delay = compute_shapley_blame(cfg["grid"], cfg["agents"], solver_name="cbs")
#     print(name, total_delay, blame)