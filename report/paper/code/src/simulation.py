"""Run one simulation and return its metrics (CLAUDE.md Sections 5.4 and 9).

Each time step:
  1. agents move; handovers are reported to the router (immediate updates),
  2. periodic summary refresh if it is due,
  3. REQUESTS_PER_STEP requests are injected at random requester BSs and routed.

Mobility, requests and radio draws use separate RNG streams derived from the seed, so every
method sees exactly the same agent movement, requests and radio randomness (fairness, Section 8).

With use_radio (M8), the two access links (requester -> ingress BS, delivering BS -> agent) go
through src/radio.py: a packet lost after all retransmissions fails with reason radio_loss, and
every retransmission adds RADIO_RETX_DELAY_MS to the delay.

Usage (runs both methods on the same mobility and requests, prints metrics side by side):
    python -m src.simulation --speed 0 --steps 20 --verbose
    python -m src.simulation --radio
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from src.embedding import load_embeddings  # noqa: E402
from src import radio  # noqa: E402
from src.network import MobileNetwork, bs_center, cell_of, random_point  # noqa: E402
from src.baseline import RegistryRouter  # noqa: E402
from src.routing import SemanticRouter  # noqa: E402


# Failure reasons, checked in this order (same rules for both methods):
#   radio_loss                 : an access-link packet was lost after all retransmissions (radio on)
#   ttl_exceeded / no_neighbor : reported by the router itself
#   embedding_mismatch         : the most similar capability over ALL agents is not the target,
#                                so no router could succeed (limit of the embedding model)
#   stale_location             : the router's view of the target agent is out of date
#                                (proposed: peer summaries stale; baseline: registry stale)
#   wrong_agent_ingress        : delivered to a wrong agent at the ingress BS (0 hops): a local agent
#                                scored >= MATCH_THRESHOLD although it is not the target
#   wrong_agent_core           : delivered to a wrong agent after the core routers chose the BS
#                                (e.g. mean summary approximation), although the view was up to date
FAILURE_REASONS = ["embedding_mismatch", "stale_location", "wrong_agent_ingress",
                   "wrong_agent_core", "ttl_exceeded", "no_neighbor", "radio_loss"]


def classify_failure(router, fail_reason, best_idx, target_idx, hops):
    if fail_reason in ("ttl_exceeded", "no_neighbor"):
        return fail_reason
    if best_idx != target_idx:
        return "embedding_mismatch"
    if router.is_stale(target_idx):
        return "stale_location"
    return "wrong_agent_ingress" if hops == 0 else "wrong_agent_core"


def generate_requests(seed, num_steps, num_requests):
    """Per step: list of (request_index, requester_position, (uniforms, shadow_db)).
    Same for every method.

    uniforms[link, attempt]: one uniform number per access link (0 = uplink, 1 = downlink) and per
    transmission attempt; shadow_db[link]: one shadow fading value per link. Both come from their
    own stream, so radio-off runs are unchanged.
    """
    rng = np.random.default_rng([seed, 1])
    rng_radio = np.random.default_rng([seed, 2])
    return [[(int(rng.integers(num_requests)), random_point(rng),
              (rng_radio.random((2, config.RADIO_MAX_RETX + 1)),
               rng_radio.normal(0.0, config.RADIO_SHADOW_STD_DB, 2)))
             for _ in range(config.REQUESTS_PER_STEP)]
            for _ in range(num_steps)]


def _bs_distance(pos, bs):
    return float(np.linalg.norm(np.asarray(pos) - bs_center(int(bs.split("_")[1]))))


def run_simulation(make_router, seed, speed=config.AGENT_SPEED, num_steps=config.NUM_STEPS,
                   verbose=False, emb=None, use_radio=config.USE_RADIO):
    """Simulate `num_steps` steps with the router built by make_router(net, cap_vecs).

    Returns a dict of metrics.
    """
    emb = emb if emb is not None else load_embeddings()
    cap_ids = list(emb["cap_ids"])
    net = MobileNetwork(cap_ids, speed, np.random.default_rng(seed))
    router = make_router(net, emb["cap_vecs"])
    requests = generate_requests(seed, num_steps, len(emb["req_targets"]))
    best_cap = np.argmax(emb["req_vecs"] @ emb["cap_vecs"].T, axis=1)   # for failure analysis
    failures = {r: 0 for r in FAILURE_REASONS}

    n_req = n_ok = 0
    ok_hops, ok_delay, ok_retx = [], [], []
    traced = 0
    for t in range(num_steps):
        if t > 0:                                 # step 0: initial positions, no movement yet
            router.on_handover(net.step(), t)
        router.on_step(t)
        for r, pos, (u, shadow) in requests[t]:
            src_bs = cell_of(pos)
            trace = [] if verbose and traced < config.VERBOSE_TRACES else None
            target_idx = cap_ids.index(emb["req_targets"][r])
            n_req += 1
            hops, retx, radio_lost = 0, 0, False

            if use_radio:                                     # uplink: requester -> ingress BS
                sent, retx = radio.transmit(_bs_distance(pos, src_bs), router.name, u[0], shadow[0])
                radio_lost = not sent
                if trace is not None:
                    trace.append(f"  radio uplink to {src_bs}: {'ok' if sent else 'LOST'}, "
                                 f"{retx} retransmissions")
            if not radio_lost:
                agent, hops, fail_reason = router.route(emb["req_vecs"][r], src_bs, trace)
                if use_radio and agent is not None:           # downlink: BS -> delivered agent
                    a = net.agents[agent]
                    sent, k = radio.transmit(_bs_distance(a.pos, a.bs), router.name, u[1],
                                             shadow[1])
                    retx += k
                    radio_lost = not sent
                    if trace is not None:
                        trace.append(f"  radio downlink {a.bs} -> agent: "
                                     f"{'ok' if sent else 'LOST'}, {k} retransmissions")

            ok = not radio_lost and agent == target_idx
            if ok:
                n_ok += 1
                ok_hops.append(hops)
                ok_retx.append(retx)
                ok_delay.append(hops * config.HOP_DELAY_MS + retx * config.RADIO_RETX_DELAY_MS)
            elif radio_lost:
                failures["radio_loss"] += 1
            else:
                failures[classify_failure(router, fail_reason, best_cap[r], target_idx, hops)] += 1
            if trace is not None:
                traced += 1
                print(f"\n[t={t}] request: \"{emb['req_texts'][r]}\" "
                      f"(target {emb['req_targets'][r]}) from {src_bs}")
                print("\n".join(trace))
                print(f"  => {'SUCCESS' if ok else 'FAILURE'}, {hops} hops, {retx} retransmissions")

    mean = lambda x: float(np.mean(x)) if x else float("nan")  # noqa: E731
    return {
        "method": router.name,
        "seed": seed,
        "speed": speed,
        "radio": use_radio,
        "requests": n_req,
        "success_rate": 100.0 * n_ok / n_req,
        "avg_hops": mean(ok_hops),
        "avg_delay_ms": mean(ok_delay),
        "avg_retx": mean(ok_retx),
        "overhead_native_per_step": router.overhead / num_steps,
        "overhead_unit": router.overhead_unit,
        "overhead_bytes_per_step": router.overhead * router.unit_bytes / num_steps,
        "handovers": net.total_handovers,
        **{f"fail_{k}": v for k, v in failures.items()},
    }


def print_metrics(m):
    print(f"{m['method']:>10}: success {m['success_rate']:5.1f}% | "
          f"hops {m['avg_hops']:.2f} | delay {m['avg_delay_ms']:.2f} ms | "
          f"retx {m['avg_retx']:.3f} | "
          f"overhead {m['overhead_native_per_step']:.1f} {m['overhead_unit']}/step "
          f"= {m['overhead_bytes_per_step'] / 1000:.2f} kB/step | "
          f"({m['requests']} requests, {m['handovers']} handovers)")
    fails = ", ".join(f"{k}={m['fail_' + k]}" for k in FAILURE_REASONS if m["fail_" + k])
    print(f"{'':>12}failures: {fails or 'none'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=config.AGENT_SPEED)
    ap.add_argument("--steps", type=int, default=config.NUM_STEPS)
    ap.add_argument("--seed", type=int, default=config.SEEDS[0])
    ap.add_argument("--summary", choices=["full", "mean"], default=config.SUMMARY_TYPE)
    ap.add_argument("--verbose", action="store_true", help="trace a few requests hop by hop")
    ap.add_argument("--radio", action="store_true", default=config.USE_RADIO,
                    help="model the access links with the Sionna-based radio table")
    args = ap.parse_args()

    emb = load_embeddings()
    routers = [("semantic", lambda net, vecs: SemanticRouter(net, vecs, args.summary)),
               ("baseline", RegistryRouter)]
    results = []
    for name, make_router in routers:
        if args.verbose:
            print(f"\n========== traces: {name} ==========")
        results.append(run_simulation(make_router, args.seed, args.speed, args.steps,
                                      args.verbose, emb, args.radio))
    print(f"\nseed {args.seed}, speed {args.speed:g} m/step, {args.steps} steps, "
          f"summary = {args.summary}, radio = {'on' if args.radio else 'off'}")
    for m in results:
        print_metrics(m)
