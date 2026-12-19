"""Baseline: central registry (DNS-like) + shortest-path routing (CLAUDE.md Section 8).

- A registry at REGISTRY_NODE (core_0) maps capability id -> BS where the agent is registered.
- Resolution: the registry picks the most similar capability text (same embeddings as the
  proposed method), so both methods "understand" requests identically.
- Request flow: requester BS -> registry -> requester BS (round trip, both directions counted),
  then shortest path to the registered BS. If the agent is no longer there, the request fails.
- On handover the agent sends a registration message to core_0; the registry applies it
  REGISTRY_UPDATE_DELAY steps later. Overhead = 1 unit per registration message.
"""

import networkx as nx
import numpy as np

import config


class RegistryRouter:
    name = "baseline"
    overhead_unit = "messages"
    unit_bytes = config.REGISTRATION_BYTES

    def __init__(self, net, cap_vecs):
        self.net = net
        self.vecs = cap_vecs
        self.dist = dict(nx.all_pairs_shortest_path_length(net.graph))
        self.paths = dict(nx.all_pairs_shortest_path(net.graph))
        # Initial registration of every agent (one message each).
        self.registry = {a.index: a.bs for a in net.agents}
        self.overhead = len(net.agents)   # control overhead, in registry messages
        self.pending = []                 # (apply_at_step, agent_index, new_bs)

    def on_handover(self, handovers, t):
        """Handover at step t -> registration message, applied at step t + REGISTRY_UPDATE_DELAY."""
        for agent, _, new_bs in handovers:
            self.pending.append((t + config.REGISTRY_UPDATE_DELAY, agent.index, new_bs))
            self.overhead += 1

    def on_step(self, t):
        """Apply registrations whose delay has elapsed (in the order they were sent)."""
        due = [p for p in self.pending if p[0] <= t]
        self.pending = [p for p in self.pending if p[0] > t]
        for _, idx, bs in due:
            self.registry[idx] = bs

    def is_stale(self, agent_index):
        """True if the registry still points to a BS the agent has left."""
        return self.registry[agent_index] != self.net.agents[agent_index].bs

    def route(self, q, src_bs, trace=None):
        log = trace.append if trace is not None else (lambda s: None)

        # 1) Round trip to the registry.
        to_reg = self.dist[src_bs][config.REGISTRY_NODE]
        hops = 2 * to_reg
        agent = int(np.argmax(self.vecs @ q))
        dst_bs = self.registry[agent]
        log(f"  {src_bs} -> {config.REGISTRY_NODE} -> {src_bs}: {2 * to_reg} hops; "
            f"registry resolves to {self.net.agents[agent].cap_id} at {dst_bs}")

        # 2) Shortest path to the registered BS.
        hops += self.dist[src_bs][dst_bs]
        log(f"  path {' -> '.join(self.paths[src_bs][dst_bs])} ({self.dist[src_bs][dst_bs]} hops)")
        if hops > config.TTL:
            log(f"  FAIL: TTL ({config.TTL}) exceeded")
            return None, hops, "ttl_exceeded"
        if self.net.agents[agent].bs != dst_bs:
            log(f"  {dst_bs}: agent has moved to {self.net.agents[agent].bs} "
                f"(registry stale) -> FAIL")
            return None, hops, "agent_moved"
        log(f"  {dst_bs}: deliver to agent {self.net.agents[agent].cap_id}")
        return agent, hops, None
