# Capability-Based Routing for AI Agents in Mobile Networks

CSE 476/575 term project (Fall 2026) — Derya Uysal

AI agents usually look for a *capability* ("translate legal text"), not a specific host. This project
addresses each agent at the Network Layer by the embedding vector of its capability description
(`all-MiniLM-L6-v2`) and forwards requests hop by hop toward the most similar agent. It is compared with
a central registry (DNS-like) + shortest-path baseline in a discrete-time simulation of a mobile network
(3 core routers, 9 base stations, 48 moving agents with handover), with and without a 5G NR access-link
radio model built offline with Sionna.

## Run

```bash
pip install -r requirements.txt
python -m src.embedding      # embedding cache + no-network upper bound
python -m src.network        # grid plot of cells and agents
python experiments.py        # all CSV files and plots in results/
```

Optional, offline (separate environment; rebuilds `data/radio_table.npz`, which is already included):

```bash
python -m venv .venv-sionna && .venv-sionna/bin/pip install -r requirements-sionna.txt
.venv-sionna/bin/python scripts/build_radio_table.py
```

## Layout

| Path | Content |
|---|---|
| `config.py` | all parameters |
| `src/` | embeddings, network + mobility, proposed routing, baseline, radio model, simulation |
| `experiments.py` | Experiments 1–3 (5 seeds each), radio on/off |
| `scripts/build_radio_table.py` | Sionna SYS `PHYAbstraction` → SNR→TBLER table |
| `data/` | capabilities, requests, cached embeddings, radio table |
| `results/` | CSV results and plots used in the paper |
| `report/paper/` | IEEE conference paper (LaTeX): `main.tex` with code appendix, `main_nocode.tex` without |
