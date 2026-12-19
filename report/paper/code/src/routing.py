"""Proposed method: capability-based (semantic) routing (CLAUDE.md Section 7).

State kept by the network:
  - Each BS knows the exact vectors of the agents currently in its cell.
  - Each core router keeps one *summary* per neighbor (its BSs and its peer core routers):
      full summary -> all agent vectors reachable through that neighbor
      mean summary -> one normalized averaged vector per neighbor
  - Neighbor score for request vector q = max cosine similarity between q and the summary.

Updates (every vector sent is counted as control overhead):
  - Periodic (every SUMMARY_PERIOD steps): every BS sends its summary to its core router,
    and every core router sends the summary of its own agents to each peer core router.
  - Handover: the old and the new BS immediately resend their summary to their core router(s).
    Peer core routers are NOT told; they keep a stale view until the next periodic refresh.

Hop counting: only graph links (BS-core, core-core) count. Handing the request to an agent
inside the cell is not a hop (same rule as the baseline).
"""

import numpy as np

import config
from src.network import bs_name, core_name, core_of_bs


class SemanticRouter:
    name = "semantic"
    overhead_unit = "vectors"
    unit_bytes = config.VECTOR_BYTES

    def __init__(self, net, cap_vecs, summary_type=config.SUMMARY_TYPE):
        assert summary_type in ("full", "mean")
        self.net = net
        self.vecs = cap_vecs
        self.summary_type = summary_type
        self.overhead = 0       # control overhead, in vectors sent
        # tables[core][neighbor] = summary matrix (k x d), k may be 0
        self.tables = {core_name(i): {} for i in range(config.NUM_CORE_ROUTERS)}
        self.snapshot_core = {}         # agent -> core router it was under at the last refresh
        self.periodic_update()          # initial setup (counted, like the baseline's registrations)

    # ------------------------------------------------------------ summaries

    def _summary(self, agent_indices):
        """Summary of a set of agents: all their vectors (full) or one mean vector (mean)."""
        if len(agent_indices) == 0:
            return np.zeros((0, self.vecs.shape[1]), dtype=self.vecs.dtype)
        v = self.vecs[agent_indices]
        if self.summary_type == "mean":
            m = v.mean(axis=0)
            return (m / np.linalg.norm(m))[None, :]
        return v

    def _bs_agents(self, bs):
        return [a.index for a in self.net.agents_at(bs)]

    def _send_bs_summary(self, bs):
        """BS -> its core router. Updates the core's entry for this BS."""
        s = self._summary(self._bs_agents(bs))
        self.tables[core_name(core_of_bs(int(bs.split("_")[1])))][bs] = s
        self.overhead += len(s)

    def periodic_update(self):
        """Full refresh of all summaries (BS -> core, then core -> every peer core)."""
        n_bs = config.GRID_ROWS * config.GRID_COLS
        self.snapshot_core = {a.index: core_of_bs(int(a.bs.split("_")[1])) for a in self.net.agents}
        for j in range(n_bs):
            self._send_bs_summary(bs_name(j))
        for i in range(config.NUM_CORE_ROUTERS):
            own = [a for j in range(n_bs) if core_of_bs(j) == i for a in self._bs_agents(bs_name(j))]
            s = self._summary(own)
            for p in range(config.NUM_CORE_ROUTERS):
                if p != i:
                    self.tables[core_name(p)][core_name(i)] = s
                    self.overhead += len(s)

    def on_handover(self, handovers, t):
        """Only the old BS, the new BS and their core router(s) update immediately."""
        changed = {bs for _, old, new in handovers for bs in (old, new)}
        for bs in sorted(changed):
            self._send_bs_summary(bs)

    def on_step(self, t):
        if t > 0 and t % config.SUMMARY_PERIOD == 0:
            self.periodic_update()

    def is_stale(self, agent_index):
        """True if peer core routers have an outdated view of this agent: it moved to another
        core router's area since the last periodic refresh (peers only learn at refreshes)."""
        now = core_of_bs(int(self.net.agents[agent_index].bs.split("_")[1]))
        return now != self.snapshot_core[agent_index]

    # ------------------------------------------------------------ forwarding

    def _best_local(self, bs, q):
        """Best agent physically in this BS's cell (BS knows its agents exactly)."""
        idx = self._bs_agents(bs)
        if not idx:
            return None, -1.0
        sims = self.vecs[idx] @ q
        k = int(np.argmax(sims))
        return idx[k], float(sims[k])

    def _rank_neighbors(self, core, q, visited):
        """Non-visited neighbors with a non-empty summary, best score first."""
        scored = [(float(np.max(s @ q)), nb) for nb, s in self.tables[core].items()
                  if nb not in visited and len(s) > 0]
        return sorted(scored, reverse=True)

    def route(self, q, src_bs, trace=None):
        """Forward a request carrying vector q from src_bs.

        Returns (agent_index or None, hops, fail_reason or None). If `trace` is a list, hop-by-hop text is appended.
        """
        log = trace.append if trace is not None else (lambda s: None)

        # 1) Ingress BS: deliver locally only if the match is good enough.
        agent, sim = self._best_local(src_bs, q)
        log(f"  {src_bs}: best local sim = {sim:.3f} (threshold {config.MATCH_THRESHOLD})")
        if agent is not None and sim >= config.MATCH_THRESHOLD:
            log(f"  -> deliver locally to agent {self.net.agents[agent].cap_id}")
            return agent, 0, None

        # 2) Go up to the core router, then follow the best summaries.
        #    The ingress BS is NOT marked visited: its core router may still pick it (and the
        #    request comes back down) if it holds the best-scoring agent, even below threshold.
        node = core_name(core_of_bs(int(src_bs.split("_")[1])))
        hops, visited = 1, {node}
        log(f"  {src_bs} -> {node}")
        prev_core, prev_options = None, []      # for the single "second-best" retry
        retried = False

        while hops <= config.TTL:
            if node.startswith("core"):
                ranked = self._rank_neighbors(node, q, visited)
                if trace is not None:
                    log(f"  {node}: scores " + ", ".join(f"{nb}={s:.3f}" for s, nb in ranked))
                if not ranked:
                    stuck = True
                else:
                    stuck = False
                    prev_core, prev_options = node, [nb for _, nb in ranked[1:]]
                    node = ranked[0][1]
                    hops += 1
                    visited.add(node)
                    log(f"  -> {node}")
                    continue
            else:
                # A BS chosen by the core routers: deliver to its best local agent.
                agent, sim = self._best_local(node, q)
                if agent is not None:
                    log(f"  {node}: deliver to agent {self.net.agents[agent].cap_id} "
                        f"(sim {sim:.3f})")
                    return agent, hops, None
                stuck = True
                log(f"  {node}: no agents here")

            # Stuck: go back once to the previous core and try its second-best neighbor.
            if stuck and not retried and prev_options:
                retried = True
                node = prev_options[0]
                hops += 2                       # one hop back to prev_core, one hop forward
                visited.add(node)
                log(f"  stuck -> back to {prev_core}, try second-best {node}")
                continue
            log("  FAIL: no neighbor left")
            return None, hops, "no_neighbor"

        log(f"  FAIL: TTL ({config.TTL}) exceeded")
        return None, hops, "ttl_exceeded"
