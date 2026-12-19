"""Run all three experiments (CLAUDE.md Section 10) and write CSVs + plots to results/.

  Exp 1: default setting, both methods          -> exp1.csv, exp1_default.png
  Exp 2: agent speed sweep, both methods        -> exp2.csv, exp2_speed.png, exp2_failures.png
  Exp 3: full vs mean summary, proposed only    -> exp3.csv, exp3_summary.png
  Exp 1 + 2 again with the radio access link on -> exp1_radio.csv, exp2_radio.csv (M8)
  Failure breakdown for all runs                -> failures.csv
  No-network upper-bound accuracy               -> upper_bound.csv
  Sionna SNR -> BLER table (both packet sizes)  -> radio_bler.png

Every setting runs with all seeds in config.SEEDS; CSVs hold mean and std over seeds.
Usage:  python experiments.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from src.baseline import RegistryRouter  # noqa: E402
from src import radio  # noqa: E402
from src.embedding import load_embeddings, upper_bound_accuracy  # noqa: E402
from src.routing import SemanticRouter  # noqa: E402
from src.simulation import FAILURE_REASONS, run_simulation  # noqa: E402

# Fixed colors per entity (categorical palette, slots in fixed order).
METHOD_COLORS = {"semantic": "#2a78d6", "baseline": "#eb6834"}
METHOD_LABELS = {"semantic": "Capability-based (proposed)", "baseline": "Registry + shortest path"}
REASON_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
REASON_LABELS = {"embedding_mismatch": "Embedding mismatch", "stale_location": "Stale location",
                 "wrong_agent_ingress": "Wrong agent (ingress delivery)",
                 "wrong_agent_core": "Wrong agent (core routing)",
                 "ttl_exceeded": "TTL exceeded", "no_neighbor": "No neighbor left",
                 "radio_loss": "Radio loss"}

# CSV column names carry their units.
METRICS = {"success_rate": "success_rate_pct", "avg_hops": "avg_hops",
           "avg_delay_ms": "avg_delay_ms", "avg_retx": "avg_retransmissions",
           "overhead_bytes_per_step": "overhead_bytes_per_step"}

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def make_router(method, summary_type=config.SUMMARY_TYPE):
    if method == "semantic":
        return lambda net, vecs: SemanticRouter(net, vecs, summary_type)
    return RegistryRouter


def run_setting(emb, method, speed, summary_type=config.SUMMARY_TYPE, use_radio=False):
    """Run one setting for every seed; return list of per-seed metric dicts."""
    runs = []
    for seed in config.SEEDS:
        m = run_simulation(make_router(method, summary_type), seed, speed, emb=emb,
                           use_radio=use_radio)
        m["summary_type"] = summary_type if method == "semantic" else "-"
        runs.append(m)
    return runs


def aggregate(runs, **keys):
    """Mean and std over seeds -> one CSV row, columns named with units."""
    df = pd.DataFrame(runs)
    row = dict(keys)
    row["radio"] = "on" if runs[0]["radio"] else "off"
    for src, col in METRICS.items():
        row[f"{col}_mean"] = df[src].mean()
        row[f"{col}_std"] = df[src].std(ddof=0)
    native = df["overhead_native_per_step"]
    unit = runs[0]["overhead_unit"]
    col = "overhead_vectors_per_step" if unit == "vectors" else "overhead_registry_msgs_per_step"
    for c in ("overhead_vectors_per_step", "overhead_registry_msgs_per_step"):
        row[f"{c}_mean"] = native.mean() if c == col else np.nan
        row[f"{c}_std"] = native.std(ddof=0) if c == col else np.nan
    if runs[0]["radio"]:      # airtime is not modelled; report radio resources per request instead
        re = radio.resource_elements(runs[0]["method"])
        row["resource_elements_per_request"] = re
        row["fraction_of_slot"] = re / config.RADIO_DATA_RE_PER_SLOT
        row["fits_in_one_slot"] = re <= config.RADIO_DATA_RE_PER_SLOT
    row["handovers_mean"] = df["handovers"].mean()
    row["requests_per_seed"] = int(df["requests"].iloc[0])
    return row


def failure_rows(runs, experiment, **keys):
    """Failure counts by reason (mean/std over seeds, and % of all requests)."""
    df = pd.DataFrame(runs)
    rows = []
    for r in FAILURE_REASONS:
        c = df[f"fail_{r}"]
        rows.append({"experiment": experiment, **keys, "reason": r,
                     "failures_mean": c.mean(), "failures_std": c.std(ddof=0),
                     "pct_of_requests_mean": 100.0 * (c / df["requests"]).mean()})
    return rows


def save(fig, name, rect=(0, 0, 1, 1)):
    path = os.path.join(config.RESULTS_DIR, name)
    fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path}")


# ---------------------------------------------------------------- experiments

def experiment1(emb, fail_rows, use_radio=False):
    tag = "exp1_radio" if use_radio else "exp1"
    rows = []
    for method in ("semantic", "baseline"):
        runs = run_setting(emb, method, config.AGENT_SPEED, use_radio=use_radio)
        rows.append(aggregate(runs, method=method, speed_m_per_step=config.AGENT_SPEED,
                              summary_type=runs[0]["summary_type"]))
        fail_rows += failure_rows(runs, tag, method=method, speed_m_per_step=config.AGENT_SPEED,
                                  summary_type=runs[0]["summary_type"])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(config.RESULTS_DIR, f"{tag}.csv"), index=False)
    if use_radio:
        return df          # radio-on results: CSV only (no extra plots)

    panels = [("success_rate_pct", "Success rate (%)"), ("avg_hops", "Average hops"),
              ("avg_delay_ms", "Average delay (ms)")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, (col, label) in zip(axes, panels):
        for i, row in df.iterrows():
            ax.bar(i, row[f"{col}_mean"], yerr=row[f"{col}_std"], width=0.6, capsize=4,
                   color=METHOD_COLORS[row["method"]], label=METHOD_LABELS[row["method"]])
            ax.annotate(f"{row[f'{col}_mean']:.1f}", (i, row[f"{col}_mean"]), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=10)
        ax.set_xticks([])
        ax.set_ylabel(label)
    axes[0].set_ylim(0, 105)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"Experiment 1: default setting (speed {config.AGENT_SPEED:g} m/step, "
                 f"mean ± std over {len(config.SEEDS)} seeds)")
    save(fig, "exp1_default.png", rect=(0, 0.08, 1, 1))
    return df


def experiment2(emb, fail_rows, use_radio=False):
    tag = "exp2_radio" if use_radio else "exp2"
    rows = []
    for speed in config.EXP2_SPEEDS:
        for method in ("semantic", "baseline"):
            runs = run_setting(emb, method, speed, use_radio=use_radio)
            rows.append(aggregate(runs, method=method, speed_m_per_step=speed,
                                  summary_type=runs[0]["summary_type"]))
            fail_rows += failure_rows(runs, tag, method=method, speed_m_per_step=speed,
                                      summary_type=runs[0]["summary_type"])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(config.RESULTS_DIR, f"{tag}.csv"), index=False)
    if use_radio:
        return df          # radio-on results: CSV only (no extra plots)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for method in ("semantic", "baseline"):
        d = df[df["method"] == method]
        ax.errorbar(d["speed_m_per_step"], d["success_rate_pct_mean"],
                    yerr=d["success_rate_pct_std"], color=METHOD_COLORS[method], lw=2,
                    marker="o", markersize=7, capsize=4, label=METHOD_LABELS[method])
    ax.set_xlabel("Agent speed (m/step)")
    ax.set_ylabel("Success rate (%)")
    ax.set_xticks(config.EXP2_SPEEDS)
    ax.grid(axis="y", color="#e0e0e0")
    ax.legend(frameon=False)
    ax.set_title(f"Experiment 2: success rate vs agent speed\n"
                 f"(mean ± std over {len(config.SEEDS)} seeds)")
    save(fig, "exp2_speed.png")
    return df


def plot_exp2_failures(fail_df):
    """Stacked bars: failures by reason (% of requests), two bars per speed."""
    d = fail_df[fail_df["experiment"] == "exp2"]
    speeds = config.EXP2_SPEEDS
    x = np.arange(len(speeds))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for k, method in enumerate(("semantic", "baseline")):
        xs = x + (k - 0.5) * width
        bottom = np.zeros(len(speeds))
        for color, reason in zip(REASON_COLORS, FAILURE_REASONS):
            vals = np.array([d[(d["method"] == method) & (d["speed_m_per_step"] == s)
                               & (d["reason"] == reason)]["pct_of_requests_mean"].iloc[0]
                             for s in speeds])
            ax.bar(xs, vals, width * 0.95, bottom=bottom, color=color, edgecolor="white",
                   linewidth=1, label=REASON_LABELS[reason] if k == 0 else None)
            bottom += vals
        for xi in xs:
            ax.annotate("P" if method == "semantic" else "B", (xi, 0), xytext=(0, -14),
                        textcoords="offset points", ha="center", fontsize=9)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels([f"\n{s:g}" for s in speeds])
    ax.set_xlabel("Agent speed (m/step)   [P = proposed, B = baseline]")
    ax.set_ylabel("Failed requests (% of all requests)")
    ax.grid(axis="y", color="#e0e0e0")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"Experiment 2: failures by reason (mean over {len(config.SEEDS)} seeds)")
    save(fig, "exp2_failures.png")


def experiment3(emb, fail_rows):
    rows = []
    for summary_type in config.EXP3_SUMMARY_TYPES:
        runs = run_setting(emb, "semantic", config.AGENT_SPEED, summary_type)
        rows.append(aggregate(runs, method="semantic", speed_m_per_step=config.AGENT_SPEED,
                              summary_type=summary_type))
        fail_rows += failure_rows(runs, "exp3", method="semantic",
                                  speed_m_per_step=config.AGENT_SPEED, summary_type=summary_type)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(config.RESULTS_DIR, "exp3.csv"), index=False)

    # Two separate panels (different units) instead of a dual axis.
    panels = [("success_rate_pct", "Success rate (%)", 1),
              ("overhead_bytes_per_step", "Control overhead (kB/step)", 1000)]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4))
    for ax, (col, label, scale) in zip(axes, panels):
        for i, row in df.iterrows():
            m, s = row[f"{col}_mean"] / scale, row[f"{col}_std"] / scale
            ax.bar(i, m, yerr=s, width=0.6, capsize=4, color=METHOD_COLORS["semantic"])
            ax.annotate(f"{m:.1f}", (i, m), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=10)
        ax.set_xticks(range(len(df)))
        ax.set_xticklabels([f"{t} summary" for t in df["summary_type"]])
        ax.set_ylabel(label)
    axes[0].set_ylim(0, 105)
    fig.suptitle(f"Experiment 3: full vs mean summary, proposed method\n"
                 f"(speed {config.AGENT_SPEED:g} m/step, mean ± std over {len(config.SEEDS)} seeds)")
    save(fig, "exp3_summary.png")
    return df


def plot_radio_bler():
    """Sionna TBLER vs SNR for both request sizes (from data/radio_table.npz)."""
    t = dict(np.load(config.RADIO_TABLE_FILE))
    floor = 1e-4                                  # log axis: show values below as the floor
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for method in ("baseline", "semantic"):
        ax.semilogy(t["snr_db"], np.maximum(t[f"tbler_{method}"], floor), lw=2,
                    color=METHOD_COLORS[method],
                    label=f"{METHOD_LABELS[method]} request ({int(t[f'bytes_{method}'])} B)")
    corner, design = float(t["corner_snr_db"]), float(t["design_snr_db"])
    for x, text in ((corner, "cell corner"), (design, "design SNR\n(corner - 1 sigma)")):
        ax.axvline(x, color="#666666", ls="--", lw=1)
        ax.annotate(f"{text}\n({x:.1f} dB)", (x, 1e-3), xytext=(6, 0),
                    textcoords="offset points", ha="left", fontsize=10, color="#333333")
    margin = config.RADIO_MCS_FADE_MARGIN_DB / 2     # show a little beyond both marker lines
    ax.set_xlim(design - margin, corner + margin)
    ax.set_ylim(floor, 1.5)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Transport block error rate (BLER)")
    ax.grid(color="#e0e0e0", which="major")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title(f"Sionna PHY abstraction: BLER vs SNR\n(5G NR MCS {int(t['mcs_index'])}, "
                 f"table {int(t['mcs_table'])}, Sionna {t['sionna_version']})")
    save(fig, "radio_bler.png")


if __name__ == "__main__":
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    emb = load_embeddings()
    acc, _, _ = upper_bound_accuracy(emb)       # no-network upper bound (Section 6)
    n = len(emb["req_targets"])
    pd.DataFrame([{"requests": n, "correct": int(round(acc * n)), "accuracy_pct": 100 * acc}]) \
        .to_csv(os.path.join(config.RESULTS_DIR, "upper_bound.csv"), index=False)
    fail_rows = []
    print("Experiment 1 ...")
    experiment1(emb, fail_rows)
    print("Experiment 2 ...")
    experiment2(emb, fail_rows)
    print("Experiment 3 ...")
    experiment3(emb, fail_rows)
    print("Experiments 1 and 2 with the radio access link ...")
    experiment1(emb, fail_rows, use_radio=True)
    experiment2(emb, fail_rows, use_radio=True)

    fail_df = pd.DataFrame(fail_rows)
    fail_df.to_csv(os.path.join(config.RESULTS_DIR, "failures.csv"), index=False)
    print(f"  saved {os.path.join(config.RESULTS_DIR, 'failures.csv')}")
    plot_exp2_failures(fail_df)
    plot_radio_bler()
    print("Done.")
