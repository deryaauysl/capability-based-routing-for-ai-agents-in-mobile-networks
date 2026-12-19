# Capability-Based Routing for AI Agents in Mobile Networks

**Reach agents by what they can do, not by where they are.**

CSE 476/575 Term Project, Fall 2026 · Derya Uysal

Today's Internet reaches a host by *where* it is: a name is resolved by DNS to an IP address, and
packets are routed to that address. AI agents usually look for a *capability* ("translate this Turkish
contract into English"), not for a specific host. This project redesigns **Network Layer addressing and
routing** for AI agents:

- each agent is addressed by the **embedding vector of its capability description**
  (pre-trained `all-MiniLM-L6-v2`, 384 dimensions; no model is trained);
- a request packet carries the embedding `q` of the request sentence instead of a destination address;
- routers forward the request **hop by hop toward the most similar agent**, using summaries of the
  vectors reachable through each neighbor.

The method is compared with a conventional **central registry (DNS-like) + shortest-path** baseline in a
discrete-time simulation of a **mobile network** where agents move between cells (handover), with and
without a **5G NR access-link radio model** built offline with NVIDIA Sionna.

---

## Key results

All values are means over 5 seeds (standard deviations are in the CSV files in [`results/`](results/)).
Default setting: agent speed 1 m/step, full summaries, radio off.

| Metric | Proposed (capability routing) | Baseline (registry + shortest path) |
|---|---:|---:|
| Success rate | 92.20 % | 92.53 % |
| Hops per successful request | **2.56** | 5.83 |
| End-to-end delay | **5.11 ms** | 11.66 ms |
| Success at 10 m/step (high mobility) | **80.53 %** | 74.40 % |
| Control overhead | 32,087 B/step | **16.64 B/step** |
| Radio resources per request (5G NR, MCS 14) | 6,470 REs | **719 REs** |

- **Fewer hops, half the delay, same success:** resolution and routing happen in one pass inside the
  network, so there is no round trip to a registry.
- **More robust under mobility:** most handovers are repaired locally by the base stations and their core
  router, while every handover makes the central registry stale for a while.
- **The price is large:** about **1,900× more control traffic** (routers exchange 1,536-byte vectors) and
  about **9× more radio resources** per request (the request carries its vector). Mean summaries cut the
  control traffic about 8× but drop success to 61.47 %.
- **With the radio model** both methods lose 2.2–3.4 points of success and the ranking is unchanged.

<p align="center">
  <img src="results/exp1_default.png" alt="Experiment 1: success, hops and delay" width="85%"><br>
  <img src="results/exp2_speed.png" alt="Experiment 2: success rate vs agent speed" width="55%">
</p>

---

## System model

```
        core_0 ─────── core_1            3 core routers, full mesh
           \            /                each core router serves one row of 3 cells
            \          /
             core_2
   ┌───────┬───────┬───────┐
   │ bs_0  │ bs_1  │ bs_2  │  ← core_0      9 base stations, 3 × 3 grid over 300 × 300 m
   ├───────┼───────┼───────┤                (100 × 100 m cells)
   │ bs_3  │ bs_4  │ bs_5  │  ← core_1
   ├───────┼───────┼───────┤                48 agents (one per capability) move with the
   │ bs_6  │ bs_7  │ bs_8  │  ← core_2      random waypoint model; crossing a border = handover
   └───────┴───────┴───────┘
```

- **Delay:** 2 ms per graph hop (BS–core, core–core); delivery inside a cell is 0 hops.
- **Requests:** 3 per step, a random request sentence injected at the base station of a random requester.
  A request succeeds if it reaches the agent with the correct capability.
- **Dataset:** 48 capabilities in 8 categories × 6 ([`data/capabilities.json`](data/capabilities.json)) and
  3 paraphrased requests per capability, 144 in total ([`data/requests.json`](data/requests.json)).
  Without any network, the most similar capability is correct for 137 / 144 requests (95.14 %): the upper
  bound for both methods.

### Proposed method: capability-based routing

1. **Address** = normalized embedding of the capability text (cosine similarity = dot product).
2. **Summaries:** each base station knows its local agents' vectors; each core router keeps, per
   neighbor, the vectors reachable through it. Score of a neighbor = max cosine similarity to `q`.
3. **Updates:** periodic refresh every 10 steps; on a handover the old and new base stations update their
   core router(s) immediately. Every vector sent counts as control overhead.
4. **Forwarding:** at the ingress base station, deliver locally if an agent scores ≥ 0.5; otherwise core
   routers forward greedily to the best-scoring unvisited neighbor (TTL + visited list, one retry).

### Baseline: central registry + shortest path

A registry at `core_0` maps each capability to its agent's current base station and resolves a request
with the same embeddings. Requester BS → registry → requester BS (round trip), then shortest path to the
registered BS. A handover is registered 2 steps later; requests in between go to the old cell and fail.

Both methods use the same embeddings, requests, seeds, mobility and radio randomness; they differ only
in routing.

### Access-link radio model (optional)

Distance → 3GPP TR 38.901 UMi-Street Canyon NLOS path loss + log-normal shadow fading (σ = 7.82 dB) →
SNR (23 dBm, 20 MHz at 3.5 GHz, 9 dB noise figure) → transport-block error rate from a table built once
with Sionna SYS `PHYAbstraction` (5G NR, MCS 14) → up to 3 retransmissions (2 ms each) → otherwise
*radio loss*. Only the requester ↔ BS and BS ↔ agent links are modeled. The simulation reads the
pre-built table [`data/radio_table.npz`](data/radio_table.npz) and never imports Sionna.

---

## Repository layout

| Path | Content |
|---|---|
| [`config.py`](config.py) | all parameters (topology, mobility, routing, radio, seeds) |
| [`src/embedding.py`](src/embedding.py) | text → normalized vectors, cached in `data/embeddings.npz` |
| [`src/network.py`](src/network.py) | topology, cells, agents, random waypoint mobility, handover |
| [`src/routing.py`](src/routing.py) | proposed capability-based routing |
| [`src/baseline.py`](src/baseline.py) | central registry + shortest-path routing |
| [`src/radio.py`](src/radio.py) | access-link radio model (reads `data/radio_table.npz`) |
| [`src/simulation.py`](src/simulation.py) | runs one simulation and returns the metrics |
| [`experiments.py`](experiments.py) | Experiments 1–3, radio on/off, failure breakdown → `results/` |
| [`scripts/build_radio_table.py`](scripts/build_radio_table.py) | offline Sionna run → SNR → TBLER table |
| [`data/`](data/) | capabilities, requests, cached embeddings, radio table |
| [`results/`](results/) | all CSV results and plots |
| [`report/paper/`](report/paper/) | IEEE conference paper (LaTeX) |
| [`presentation/`](presentation/) | project presentation slides |

---

## How to run

Requires Python 3.10+.

```bash
pip install -r requirements.txt

python -m src.embedding      # embedding cache + no-network upper bound
python -m src.network        # 100-step mobility run, grid plot of cells and agents
python experiments.py        # all experiments: CSV files and plots in results/
```

`experiments.py` finishes in a few minutes on a laptop. All runs use fixed seeds (0–4), so the results
are reproducible.

The radio table is already included. To rebuild it with Sionna (optional, separate environment):

```bash
python -m venv .venv-sionna
.venv-sionna/bin/pip install -r requirements-sionna.txt
.venv-sionna/bin/python scripts/build_radio_table.py
```

### Experiments

| # | What changes | Output |
|---|---|---|
| 1 | default setting, radio off / on | `exp1.csv`, `exp1_radio.csv`, `exp1_default.png` |
| 2 | agent speed 0, 1, 2, 5, 10 m/step, radio off / on | `exp2.csv`, `exp2_radio.csv`, `exp2_speed.png`, `exp2_failures.png` |
| 3 | full vs mean summaries (proposed method) | `exp3.csv`, `exp3_summary.png` |
| – | failure reasons, upper bound, radio BLER curve | `failures.csv`, `upper_bound.csv`, `radio_bler.png` |

---

## Paper

[`report/paper/`](report/paper/) contains the IEEE conference paper in LaTeX (compiles with pdfLaTeX +
BibTeX, e.g. on Overleaf):

- `main.tex`: paper with the full source code as an appendix (`code/` holds the copies it includes);
- `main_nocode.tex`: the same paper without the appendix, linking to this repository.

Every number in the paper comes from the CSV files in `results/`.

## Limitations

This is a deliberately simple simulation: hop-based delay without queues or congestion, a small topology
(3 core routers, at most 3 hops per path), a small hand-written dataset, fixed update parameters, no
caching in the baseline, and a simplified radio model (AWGN-equivalent link abstraction, no spatial
correlation of shadow fading, fixed MCS, no scheduling). See the paper for the full discussion.

## Built with

[NetworkX](https://networkx.org/) · [NumPy](https://numpy.org/) ·
[sentence-transformers](https://www.sbert.net/) · [Matplotlib](https://matplotlib.org/) ·
[pandas](https://pandas.pydata.org/) · [NVIDIA Sionna](https://nvlabs.github.io/sionna/) (offline only)
