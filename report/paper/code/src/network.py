"""Topology, cells, agents, random-waypoint mobility and handover (CLAUDE.md Section 5).

Graph nodes are core routers ("core_i") and base stations ("bs_j").
Agents are NOT graph nodes: each agent is attached to the BS of the cell it is in.

Run directly for the M3 check (100-step run, handover count, grid plot):
    python -m src.network
"""

import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402


# ---------------------------------------------------------------- topology

def core_name(i):
    return f"core_{i}"


def bs_name(j):
    return f"bs_{j}"


def core_of_bs(j):
    """Core router index serving BS j (core 0 -> bs 0-2, core 1 -> bs 3-5, ...)."""
    return j // config.BS_PER_CORE


def build_topology():
    """Core routers fully connected to each other; each core connects to its BSs."""
    g = nx.Graph()
    cores = [core_name(i) for i in range(config.NUM_CORE_ROUTERS)]
    g.add_nodes_from(cores, kind="core")
    for a in range(len(cores)):
        for b in range(a + 1, len(cores)):
            g.add_edge(cores[a], cores[b])
    for j in range(config.GRID_ROWS * config.GRID_COLS):
        g.add_node(bs_name(j), kind="bs")
        g.add_edge(bs_name(j), core_name(core_of_bs(j)))
    return g


def cell_of(pos):
    """Return the BS name of the cell containing position (x, y). Cells are numbered row by row."""
    col = min(int(pos[0] // config.CELL_SIZE_M), config.GRID_COLS - 1)
    row = min(int(pos[1] // config.CELL_SIZE_M), config.GRID_ROWS - 1)
    return bs_name(row * config.GRID_COLS + col)


def bs_center(j):
    row, col = divmod(j, config.GRID_COLS)
    return ((col + 0.5) * config.CELL_SIZE_M, (row + 0.5) * config.CELL_SIZE_M)


def random_point(rng):
    return np.array([rng.uniform(0, config.AREA_WIDTH_M), rng.uniform(0, config.AREA_HEIGHT_M)])


# ---------------------------------------------------------------- agents and mobility

class Agent:
    """One agent per capability. `index` is its row in the embedding matrix."""

    def __init__(self, index, cap_id, rng):
        self.index = index
        self.cap_id = cap_id
        self.pos = random_point(rng)
        self.waypoint = random_point(rng)
        self.bs = cell_of(self.pos)

    def move(self, speed, rng):
        """Random waypoint: walk `speed` metres toward the waypoint; on arrival pick a new one."""
        delta = self.waypoint - self.pos
        dist = np.linalg.norm(delta)
        if dist <= speed:
            self.pos = self.waypoint
            self.waypoint = random_point(rng)
        else:
            self.pos = self.pos + delta / dist * speed


class MobileNetwork:
    """Topology + agents. `step()` moves every agent and reports handovers."""

    def __init__(self, cap_ids, speed, rng):
        self.graph = build_topology()
        self.speed = speed
        self.rng = rng
        self.agents = [Agent(i, cid, rng) for i, cid in enumerate(cap_ids)]
        self.total_handovers = 0

    def step(self):
        """Advance one time step. Returns a list of (agent, old_bs, new_bs) handovers."""
        handovers = []
        for agent in self.agents:
            agent.move(self.speed, self.rng)
            new_bs = cell_of(agent.pos)
            if new_bs != agent.bs:
                handovers.append((agent, agent.bs, new_bs))
                agent.bs = new_bs
        self.total_handovers += len(handovers)
        return handovers

    def agents_at(self, bs):
        return [a for a in self.agents if a.bs == bs]


# ---------------------------------------------------------------- plot

def plot_grid(net, path, title):
    """Cells, base stations, core routers (drawn above the area) and agent positions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib.patches import Rectangle

    # One color per core router; each cell is tinted by the core that serves its BS
    # (cleaner than drawing core-BS links, which would cross other cells).
    ink, muted = "#333333", "#999999"
    core_colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    w, h, c = config.AREA_WIDTH_M, config.AREA_HEIGHT_M, config.CELL_SIZE_M
    core_y = h + 0.6 * c
    n_cores = config.NUM_CORE_ROUTERS
    core_xy = {core_name(i): ((i + 0.5) * w / n_cores, core_y + (0.25 * c if i % 2 else 0))
               for i in range(n_cores)}  # middle core raised so all mesh links show
    label_box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8)

    fig, ax = plt.subplots(figsize=(6.5, 7.5))
    for j in range(config.GRID_ROWS * config.GRID_COLS):
        row, col = divmod(j, config.GRID_COLS)
        ax.add_patch(Rectangle((col * c, row * c), c, c, facecolor=core_colors[core_of_bs(j)],
                               alpha=0.12, edgecolor=muted, lw=1, zorder=0))

    # core-core links
    for u, v in net.graph.edges():
        if u.startswith("core") and v.startswith("core"):
            (x1, y1), (x2, y2) = core_xy[u], core_xy[v]
            ax.plot([x1, x2], [y1, y2], color=muted, lw=1, zorder=1)

    for j in range(config.GRID_ROWS * config.GRID_COLS):
        x, y = bs_center(j)
        ax.scatter(x, y, marker="^", s=120, color=ink, zorder=3,
                   label="Base station" if j == 0 else None)
        n = len(net.agents_at(bs_name(j)))
        ax.annotate(f"{bs_name(j)}: {n} agents", (x, y), xytext=(0, -17),
                    textcoords="offset points", ha="center", fontsize=9, color=ink,
                    bbox=label_box, zorder=5)
    for i, (name, (x, y)) in enumerate(core_xy.items()):
        ax.scatter(x, y, marker="s", s=150, color=core_colors[i], edgecolor=ink, zorder=3)
        ax.annotate(f"{name}\n(serves row {i})", (x, y), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=9, color=ink)

    xs = [a.pos[0] for a in net.agents]
    ys = [a.pos[1] for a in net.agents]
    ax.scatter(xs, ys, s=22, color="#666666", edgecolor="white", linewidth=0.8, zorder=4,
               label="Agent")

    ax.set_xlim(-10, w + 10)
    ax.set_ylim(-10, core_y + 0.25 * c + 45)
    ax.set_aspect("equal")
    ax.set_xlabel("x position (m)", fontsize=11)
    ax.set_ylabel("y position (m)", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False, fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- M3 check

if __name__ == "__main__":
    import json

    with open(config.CAPABILITIES_FILE) as f:
        cap_ids = [c["id"] for c in json.load(f)]

    rng = np.random.default_rng(config.SEEDS[0])
    net = MobileNetwork(cap_ids, config.AGENT_SPEED, rng)
    print(f"Graph: {net.graph.number_of_nodes()} nodes, {net.graph.number_of_edges()} links; "
          f"{len(net.agents)} agents; speed = {config.AGENT_SPEED} m/step")

    for _ in range(config.NUM_STEPS):
        net.step()
    print(f"Handovers in {config.NUM_STEPS} steps: {net.total_handovers}")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out = os.path.join(config.RESULTS_DIR, "grid_agents.png")
    plot_grid(net, out, f"Agent positions after {config.NUM_STEPS} steps "
                        f"(speed {config.AGENT_SPEED:g} m/step, seed {config.SEEDS[0]})")
    print(f"Saved plot: {out}")
