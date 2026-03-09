#!/usr/bin/env python3
"""
Analyze and visualize planner experiment results.

Reads the JSON output from run_experiment.py and produces:
  1. Fitness trajectory comparison (per-task line chart)
  2. Success heatmap (task x variant)
  3. Token efficiency bar chart
  4. Code bloat comparison
  5. Gate decision analysis
  6. Pass@k curves
  7. Critique ablation comparison

Usage:
    python experiments/analyze_results.py experiments/results/
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_summaries(results_dir: str) -> List[Dict[str, Any]]:
    """Load all_summaries.json from the results directory."""
    path = os.path.join(results_dir, "all_summaries.json")
    with open(path) as f:
        return json.load(f)


def load_records(results_dir: str, experiment_name: str) -> List[Dict[str, Any]]:
    """Load per-iteration records for a single experiment run."""
    path = os.path.join(results_dir, "raw_data", f"{experiment_name}_records.jsonl")
    records = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    return records


def group_summaries(
    summaries: List[Dict[str, Any]],
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """Group summaries by task -> variant -> [runs]."""
    grouped = defaultdict(lambda: defaultdict(list))
    for s in summaries:
        grouped[s["task_name"]][s["config_variant"]].append(s)
    return grouped


# ---------------------------------------------------------------------------
# 1. Fitness trajectory comparison
# ---------------------------------------------------------------------------

def plot_fitness_trajectories(results_dir: str, summaries: List[Dict[str, Any]], out_dir: str):
    """Plot fitness over iterations for each (task, variant), averaged across runs."""
    grouped = group_summaries(summaries)

    for task_name, variants in grouped.items():
        fig, ax = plt.subplots(figsize=(10, 6))

        for variant_name, runs in sorted(variants.items()):
            # Load records for each run and compute running-best fitness
            all_trajectories = []
            for run in runs:
                records = load_records(results_dir, run["experiment_name"])
                if not records:
                    continue
                running_best = []
                best_so_far = float("-inf")
                for rec in records:
                    best_so_far = max(best_so_far, rec["fitness"])
                    running_best.append(best_so_far)
                all_trajectories.append(running_best)

            if not all_trajectories:
                continue

            # Align trajectories to same length (pad with last value)
            max_len = max(len(t) for t in all_trajectories)
            aligned = []
            for t in all_trajectories:
                padded = t + [t[-1]] * (max_len - len(t))
                aligned.append(padded)

            mean_traj = np.mean(aligned, axis=0)
            std_traj = np.std(aligned, axis=0)
            x = np.arange(len(mean_traj))

            ax.plot(x, mean_traj, label=variant_name, linewidth=2)
            ax.fill_between(x, mean_traj - std_traj, mean_traj + std_traj, alpha=0.15)

        ax.set_xlabel("Iteration")
        ax.set_ylabel("Best Fitness (running max)")
        ax.set_title(f"Fitness Trajectory — {task_name}")
        ax.legend()
        ax.grid(True, alpha=0.3)

        path = os.path.join(out_dir, f"fitness_trajectory_{task_name}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# 2. Success heatmap
# ---------------------------------------------------------------------------

def plot_success_heatmap(summaries: List[Dict[str, Any]], out_dir: str):
    """Heatmap: tasks (rows) x variants (columns), cell = avg generations to threshold."""
    grouped = group_summaries(summaries)
    tasks = sorted(grouped.keys())
    variants = sorted({s["config_variant"] for s in summaries})

    data = np.full((len(tasks), len(variants)), np.nan)
    for i, task in enumerate(tasks):
        for j, variant in enumerate(variants):
            runs = grouped[task].get(variant, [])
            if runs:
                gens = [
                    r["generations_to_threshold"]
                    for r in runs
                    if r["generations_to_threshold"] is not None
                ]
                if gens:
                    data[i, j] = np.mean(gens)
                else:
                    data[i, j] = -1  # never reached threshold

    fig, ax = plt.subplots(figsize=(max(8, len(variants) * 2), max(4, len(tasks) * 1.2)))

    # Custom colormap: lower is better (fewer generations)
    cmap = plt.cm.RdYlGn_r
    masked = np.ma.masked_where(data == -1, data)

    im = ax.imshow(masked, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels(variants, rotation=30, ha="right")
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels(tasks)

    # Annotate cells
    for i in range(len(tasks)):
        for j in range(len(variants)):
            val = data[i, j]
            if val == -1:
                text = "FAIL"
                color = "red"
            elif np.isnan(val):
                text = "N/A"
                color = "gray"
            else:
                text = f"{val:.0f}"
                color = "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=11, color=color, fontweight="bold")

    ax.set_title("Generations to Success Threshold")
    fig.colorbar(im, ax=ax, label="Generations (lower is better)")

    path = os.path.join(out_dir, "success_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# 3. Token efficiency
# ---------------------------------------------------------------------------

def plot_token_efficiency(summaries: List[Dict[str, Any]], out_dir: str):
    """Bar chart: LLM calls per unit of fitness improvement, grouped by variant."""
    grouped = group_summaries(summaries)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: total LLM calls
    # Right: LLM calls per improvement event
    for ax_idx, (metric_label, metric_fn) in enumerate([
        ("Total LLM Calls", lambda r: r["total_llm_calls"]),
        ("LLM Calls / Improvement", lambda r: r["total_llm_calls"] / max(1, r["improvement_count"])),
    ]):
        ax = axes[ax_idx]
        tasks = sorted(grouped.keys())
        variants = sorted({s["config_variant"] for s in summaries})
        x = np.arange(len(tasks))
        width = 0.8 / len(variants)

        for i, variant in enumerate(variants):
            values = []
            for task in tasks:
                runs = grouped[task].get(variant, [])
                if runs:
                    values.append(np.mean([metric_fn(r) for r in runs]))
                else:
                    values.append(0)
            offset = (i - len(variants) / 2 + 0.5) * width
            ax.bar(x + offset, values, width, label=variant)

        ax.set_xticks(x)
        ax.set_xticklabels(tasks, rotation=20, ha="right")
        ax.set_ylabel(metric_label)
        ax.set_title(metric_label)
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Token Efficiency Comparison", fontsize=14)
    path = os.path.join(out_dir, "token_efficiency.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# 4. Code bloat
# ---------------------------------------------------------------------------

def plot_code_bloat(summaries: List[Dict[str, Any]], out_dir: str):
    """Compare code length growth across variants."""
    grouped = group_summaries(summaries)
    variants = sorted({s["config_variant"] for s in summaries})

    fig, ax = plt.subplots(figsize=(10, 6))
    tasks = sorted(grouped.keys())
    x = np.arange(len(tasks))
    width = 0.8 / len(variants)

    for i, variant in enumerate(variants):
        ratios = []
        for task in tasks:
            runs = grouped[task].get(variant, [])
            if runs:
                # Code bloat ratio: final / initial
                avg_ratio = np.mean([
                    r["final_code_length"] / max(1, r["initial_code_length"])
                    for r in runs
                ])
                ratios.append(avg_ratio)
            else:
                ratios.append(1.0)
        offset = (i - len(variants) / 2 + 0.5) * width
        ax.bar(x + offset, ratios, width, label=variant)

    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, label="No change")
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, rotation=20, ha="right")
    ax.set_ylabel("Code Length Ratio (final / initial)")
    ax.set_title("Code Bloat Comparison")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    path = os.path.join(out_dir, "code_bloat.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# 5. Gate decision analysis
# ---------------------------------------------------------------------------

def plot_gate_analysis(results_dir: str, summaries: List[Dict[str, Any]], out_dir: str):
    """Analyze when the planner gate fires: iteration distribution and trigger reasons."""
    # Only for gated variants
    gated_summaries = [s for s in summaries if s["config_variant"] == "gated_planning"]
    if not gated_summaries:
        print("  Skipping gate analysis (no gated_planning runs found)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: histogram of planner trigger iterations
    all_trigger_iters = []
    all_reasons = defaultdict(int)
    for s in gated_summaries:
        records = load_records(results_dir, s["experiment_name"])
        for rec in records:
            if rec["planner_triggered"]:
                all_trigger_iters.append(rec["iteration"])
                for reason in rec["planner_trigger_reasons"]:
                    # Extract the reason type (first word before ":")
                    reason_type = reason.split(":")[0].strip()
                    all_reasons[reason_type] += 1

    ax = axes[0]
    if all_trigger_iters:
        ax.hist(all_trigger_iters, bins=20, edgecolor="black", alpha=0.7)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Planner Trigger Count")
    ax.set_title("When Does the Gate Fire?")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    if all_reasons:
        reasons = sorted(all_reasons.items(), key=lambda x: -x[1])
        labels, counts = zip(*reasons)
        ax.barh(range(len(labels)), counts)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Count")
    ax.set_title("Trigger Reason Distribution")
    ax.grid(True, axis="x", alpha=0.3)

    fig.suptitle("Planner Gate Analysis", fontsize=14)
    path = os.path.join(out_dir, "gate_analysis.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# 6. Critique ablation
# ---------------------------------------------------------------------------

def plot_critique_ablation(summaries: List[Dict[str, Any]], out_dir: str):
    """Compare gated_planning (with critique) vs no_critique (without critique)."""
    grouped = group_summaries(summaries)

    comparison_variants = ["gated_planning", "no_critique"]
    available = {s["config_variant"] for s in summaries}
    if not all(v in available for v in comparison_variants):
        print("  Skipping critique ablation (need both gated_planning and no_critique)")
        return

    tasks = sorted(grouped.keys())

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    metrics_to_compare = [
        ("Best Fitness", lambda r: r["best_fitness"]),
        ("Improvements", lambda r: r["improvement_count"]),
        ("Failure Rate", lambda r: r["failure_rate"]),
    ]

    for ax, (label, fn) in zip(axes, metrics_to_compare):
        x = np.arange(len(tasks))
        width = 0.35

        for i, variant in enumerate(comparison_variants):
            values = []
            for task in tasks:
                runs = grouped[task].get(variant, [])
                if runs:
                    values.append(np.mean([fn(r) for r in runs]))
                else:
                    values.append(0)
            offset = (i - 0.5) * width
            ax.bar(x + offset, values, width, label=variant)

        ax.set_xticks(x)
        ax.set_xticklabels(tasks, rotation=20, ha="right")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Critique Ablation: With vs Without Critique Stage", fontsize=14)
    path = os.path.join(out_dir, "critique_ablation.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# 7. Summary table (text)
# ---------------------------------------------------------------------------

def print_summary_table(summaries: List[Dict[str, Any]], out_dir: str):
    """Print and save a markdown summary table."""
    grouped = group_summaries(summaries)
    tasks = sorted(grouped.keys())
    variants = sorted({s["config_variant"] for s in summaries})

    lines = []
    header = "| Task | Variant | Best Fitness | Gen→Threshold | LLM Calls | Tokens | Planner Calls | Failure Rate | Code Bloat |"
    sep = "|------|---------|-------------|--------------|-----------|--------|--------------|-------------|-----------|"
    lines.append(header)
    lines.append(sep)

    def _fmt_tokens(n: float) -> str:
        if n >= 1e6:
            return f"{n/1e6:.1f}M"
        if n >= 1e3:
            return f"{n/1e3:.0f}K"
        return f"{n:.0f}"

    for task in tasks:
        for variant in variants:
            runs = grouped[task].get(variant, [])
            if not runs:
                continue
            avg = lambda fn: np.mean([fn(r) for r in runs])
            gen_thresh = [r["generations_to_threshold"] for r in runs if r["generations_to_threshold"] is not None]
            gen_str = f"{np.mean(gen_thresh):.0f}" if gen_thresh else "FAIL"
            bloat = avg(lambda r: r["final_code_length"] / max(1, r["initial_code_length"]))
            tokens = avg(lambda r: r.get("total_tokens", 0))

            lines.append(
                f"| {task} | {variant} | "
                f"{avg(lambda r: r['best_fitness']):.4f} | "
                f"{gen_str} | "
                f"{avg(lambda r: r['total_llm_calls']):.0f} | "
                f"{_fmt_tokens(tokens)} | "
                f"{avg(lambda r: r['total_planner_calls']):.0f} | "
                f"{avg(lambda r: r['failure_rate']):.2%} | "
                f"{bloat:.2f}x |"
            )

    table_text = "\n".join(lines)
    print("\n" + table_text + "\n")

    path = os.path.join(out_dir, "summary_table.md")
    with open(path, "w") as f:
        f.write(table_text + "\n")
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# 7. Performance vs tokens consumed
# ---------------------------------------------------------------------------

def plot_fitness_vs_tokens(results_dir: str, summaries: List[Dict[str, Any]], out_dir: str):
    """Plot best fitness (y) vs cumulative tokens consumed (x) for each (task, variant)."""
    grouped = group_summaries(summaries)

    for task_name, variants in grouped.items():
        fig, ax = plt.subplots(figsize=(10, 6))

        for variant_name, runs in sorted(variants.items()):
            all_x, all_y = [], []
            for run in runs:
                records = load_records(results_dir, run["experiment_name"])
                if not records:
                    continue
                cum_tokens = 0
                best_so_far = float("-inf")
                xs, ys = [], []
                for rec in records:
                    cum_tokens += rec.get("total_tokens", 0)
                    best_so_far = max(best_so_far, rec["fitness"])
                    xs.append(cum_tokens)
                    ys.append(best_so_far)
                all_x.append(xs)
                all_y.append(ys)

            if not all_x:
                continue

            # If token data is all zeros, skip this variant
            if all(x[-1] == 0 for x in all_x):
                continue

            # Align trajectories by interpolating to common x grid
            max_tokens = max(x[-1] for x in all_x if x[-1] > 0)
            grid = np.linspace(0, max_tokens, 200)
            aligned_y = []
            for xs, ys in zip(all_x, all_y):
                if xs[-1] == 0:
                    continue
                aligned_y.append(np.interp(grid, xs, ys))

            if not aligned_y:
                continue

            mean_y = np.mean(aligned_y, axis=0)
            std_y = np.std(aligned_y, axis=0)

            ax.plot(grid, mean_y, label=variant_name, linewidth=2)
            ax.fill_between(grid, mean_y - std_y, mean_y + std_y, alpha=0.15)

        ax.set_xlabel("Cumulative Tokens Consumed")
        ax.set_ylabel("Best Fitness (running max)")
        ax.set_title(f"Performance vs Token Budget — {task_name}")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Format x-axis with K/M suffixes
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6 else f"{x/1e3:.0f}K" if x >= 1e3 else f"{x:.0f}"
        ))

        path = os.path.join(out_dir, f"fitness_vs_tokens_{task_name}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Analyze planner experiment results")
    parser.add_argument("results_dir", help="Directory containing experiment results")
    parser.add_argument("--output", default=None, help="Output dir for plots (defaults to results_dir/plots)")
    args = parser.parse_args()

    out_dir = args.output or os.path.join(args.results_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading results from {args.results_dir}...")
    summaries = load_summaries(args.results_dir)
    print(f"Loaded {len(summaries)} experiment runs\n")

    print("Generating visualizations...")
    plot_fitness_trajectories(args.results_dir, summaries, out_dir)
    plot_fitness_vs_tokens(args.results_dir, summaries, out_dir)
    plot_success_heatmap(summaries, out_dir)
    plot_token_efficiency(summaries, out_dir)
    plot_code_bloat(summaries, out_dir)
    plot_gate_analysis(args.results_dir, summaries, out_dir)
    plot_critique_ablation(summaries, out_dir)
    print_summary_table(summaries, out_dir)

    print(f"\nAll plots saved to {out_dir}/")


if __name__ == "__main__":
    main()
