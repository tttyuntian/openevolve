#!/usr/bin/env python3
"""
Plot per-iteration metrics from OpenEvolve experiment results.

Produces three plots:
  1. sum_radii vs iteration  (running best, mean +/- std across runs)
  2. target_ratio vs iteration
  3. cumulative tokens vs iteration

Data sources:
  - Per-iteration metrics: parsed from each run's log file
  - Token usage: loaded from program JSON files in the latest checkpoint

Usage:
    python experiments/plot_results.py experiments/results/cicle_packing_iter0_50_r5
    python experiments/plot_results.py experiments/results/cicle_packing_iter0_50_r5 --output plots/
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

# Matches log lines like:
# Metrics: validity=1.0000, sum_radii=1.6815, target_ratio=0.6382, combined_score=0.6382, eval_time=10.7484
# Also handles error lines: Metrics: validity=0.0000, combined_score=0.0000, error=...
_ITER_RE = re.compile(
    r"Iteration (\d+): Program .+ completed"
)
_METRICS_RE = re.compile(
    r"Metrics: (.+)"
)


def _parse_metrics_str(s: str) -> Dict[str, float]:
    """Parse 'key=val, key=val, ...' into a dict of floats."""
    result = {}
    for part in s.split(", "):
        if "=" not in part:
            continue
        key, val = part.split("=", 1)
        key = key.strip()
        try:
            result[key] = float(val)
        except ValueError:
            pass  # skip non-numeric values like error messages
    return result


def parse_log(log_path: str) -> List[Dict[str, Any]]:
    """
    Parse an OpenEvolve log file into per-iteration records.

    Returns list of dicts sorted by iteration, each with:
      iteration, sum_radii (or None), target_ratio (or None), combined_score, validity
    """
    records = {}  # iteration -> metrics dict
    pending_iteration = None

    with open(log_path) as f:
        for line in f:
            # Look for iteration line
            m = _ITER_RE.search(line)
            if m:
                pending_iteration = int(m.group(1))
                continue

            # Look for metrics line (immediately follows iteration line)
            if pending_iteration is not None:
                m = _METRICS_RE.search(line)
                if m:
                    metrics = _parse_metrics_str(m.group(1))
                    metrics["iteration"] = pending_iteration
                    records[pending_iteration] = metrics
                    pending_iteration = None

    return [records[k] for k in sorted(records)]


def load_token_data(run_dir: str) -> List[Tuple[int, int]]:
    """
    Load per-program token usage from ALL checkpoints (union by program ID).

    Programs that were evicted from the MAP-Elites population only exist in
    earlier checkpoints, so scanning all of them gives the true total token
    consumption rather than just the survivors in the final checkpoint.

    Returns list of (iteration_found, total_tokens) sorted by iteration.
    """
    checkpoints_dir = os.path.join(run_dir, "checkpoints")
    if not os.path.isdir(checkpoints_dir):
        return []

    ckpts = sorted(
        glob.glob(os.path.join(checkpoints_dir, "checkpoint_*")),
        key=lambda p: int(os.path.basename(p).split("_")[-1])
            if os.path.basename(p).split("_")[-1].isdigit() else 0,
    )
    if not ckpts:
        return []

    # Deduplicate by program ID across all checkpoints
    seen: Dict[str, Tuple[int, int]] = {}  # program_id -> (iteration, tokens)
    for ckpt in ckpts:
        programs_dir = os.path.join(ckpt, "programs")
        if not os.path.isdir(programs_dir):
            continue
        for pf in glob.glob(os.path.join(programs_dir, "*.json")):
            prog_id = os.path.splitext(os.path.basename(pf))[0]
            if prog_id in seen:
                continue
            with open(pf) as f:
                prog = json.load(f)
            iteration = prog.get("iteration_found", 0)
            tokens = prog.get("metadata", {}).get("token_usage", {}).get("total_tokens", 0)
            seen[prog_id] = (iteration, tokens)

    entries = sorted(seen.values(), key=lambda x: x[0])
    return entries


def find_log_file(run_dir: str) -> Optional[str]:
    """Find the OpenEvolve log file in a run directory."""
    logs_dir = os.path.join(run_dir, "logs")
    if not os.path.isdir(logs_dir):
        return None
    logs = glob.glob(os.path.join(logs_dir, "openevolve_*.log"))
    return logs[0] if logs else None


# ---------------------------------------------------------------------------
# Discover runs
# ---------------------------------------------------------------------------

def discover_runs(results_dir: str) -> Dict[str, List[str]]:
    """
    Discover run directories grouped by variant.

    Expects directory names like: circle_packing_base_phase_2_run0
    Returns: { variant_name: [run_dir, ...] }
    """
    grouped = defaultdict(list)
    for entry in sorted(os.listdir(results_dir)):
        full = os.path.join(results_dir, entry)
        if not os.path.isdir(full):
            continue
        # Only include directories that have a checkpoints/ subdirectory
        if not os.path.isdir(os.path.join(full, "checkpoints")):
            continue

        # Extract variant name from directory name
        # Pattern: {task}_{variant}_{phase}_run{N} or {task}_{variant}_run{N}
        # We group by variant
        parts = entry.rsplit("_run", 1)
        if len(parts) == 2:
            variant_key = parts[0]  # e.g., circle_packing_base_phase_2
            grouped[variant_key].append(full)

    return dict(grouped)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]


def _align_trajectories(trajectories: List[List[float]], fill_value: float = None) -> np.ndarray:
    """Pad trajectories to the same length. Fill with last value if fill_value is None."""
    if not trajectories:
        return np.array([])
    max_len = max(len(t) for t in trajectories)
    aligned = []
    for t in trajectories:
        pad_val = t[-1] if fill_value is None else fill_value
        aligned.append(t + [pad_val] * (max_len - len(t)))
    return np.array(aligned)


def _running_best(values: List[Optional[float]]) -> List[float]:
    """Compute running maximum, skipping None values."""
    best = float("-inf")
    result = []
    for v in values:
        if v is not None:
            best = max(best, v)
        result.append(best if best > float("-inf") else 0.0)
    return result


# ---------------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------------

def plot_metric_vs_iteration(
    variant_runs: Dict[str, List[str]],
    metric_key: str,
    ylabel: str,
    title: str,
    out_path: str,
    running_max: bool = True,
):
    """Plot a metric vs iteration for each variant, averaged across runs."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for ci, (variant, run_dirs) in enumerate(sorted(variant_runs.items())):
        all_trajectories = []
        for rd in run_dirs:
            log_file = find_log_file(rd)
            if not log_file:
                continue
            records = parse_log(log_file)
            if not records:
                continue

            values = [r.get(metric_key) for r in records]
            if running_max:
                values = _running_best(values)
            else:
                # Replace None with 0
                values = [v if v is not None else 0.0 for v in values]
            all_trajectories.append(values)

        if not all_trajectories:
            continue

        aligned = _align_trajectories(all_trajectories)
        mean = np.mean(aligned, axis=0)
        std = np.std(aligned, axis=0)
        x = np.arange(1, len(mean) + 1)

        color = COLORS[ci % len(COLORS)]
        # Use a shorter label: extract variant from the key
        label = _short_variant_label(variant)
        ax.plot(x, mean, label=label, linewidth=2, color=color)
        ax.fill_between(x, mean - std, mean + std, alpha=0.15, color=color)

    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def plot_cumulative_tokens(
    variant_runs: Dict[str, List[str]],
    title: str,
    out_path: str,
):
    """Plot cumulative token usage vs iteration for each variant."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for ci, (variant, run_dirs) in enumerate(sorted(variant_runs.items())):
        all_trajectories = []
        for rd in run_dirs:
            token_data = load_token_data(rd)
            if not token_data:
                continue

            # Build cumulative tokens indexed by iteration
            max_iter = max(it for it, _ in token_data)
            cum_tokens = [0] * (max_iter + 1)
            for it, tok in token_data:
                if it < len(cum_tokens):
                    cum_tokens[it] += tok
            # Convert to cumulative
            for i in range(1, len(cum_tokens)):
                cum_tokens[i] += cum_tokens[i - 1]

            # Skip iteration 0 (initial program, no tokens)
            all_trajectories.append(cum_tokens[1:] if len(cum_tokens) > 1 else cum_tokens)

        if not all_trajectories:
            continue

        aligned = _align_trajectories(all_trajectories)
        mean = np.mean(aligned, axis=0)
        std = np.std(aligned, axis=0)
        x = np.arange(1, len(mean) + 1)

        color = COLORS[ci % len(COLORS)]
        label = _short_variant_label(variant)
        ax.plot(x, mean, label=label, linewidth=2, color=color)
        ax.fill_between(x, mean - std, mean + std, alpha=0.15, color=color)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Cumulative Tokens")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Format y-axis with K/M suffixes
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda val, _: f"{val/1e6:.1f}M" if val >= 1e6 else f"{val/1e3:.0f}K" if val >= 1e3 else f"{val:.0f}"
    ))

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def _short_variant_label(variant_key: str) -> str:
    """Extract a short label from a variant key like 'circle_packing_base_phase_2'."""
    # Remove common task prefix — find the variant name between task and phase/run
    # Try to extract just the variant portion
    parts = variant_key.split("_")
    # Look for known variant names
    known = ["base", "fixed", "gated", "no"]
    for i, p in enumerate(parts):
        if p in known:
            # Return from this point, dropping trailing phase info
            rest = "_".join(parts[i:])
            # Remove _phase_N suffix if present
            rest = re.sub(r"_phase_\d+$", "", rest)
            return rest
    return variant_key


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Plot per-iteration metrics from experiment results")
    parser.add_argument("results_dir", help="Directory containing experiment run directories")
    parser.add_argument("--output", default=None, help="Output dir for plots (defaults to results_dir/plots)")
    args = parser.parse_args()

    out_dir = args.output or os.path.join(args.results_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Scanning {args.results_dir} for runs...")
    variant_runs = discover_runs(args.results_dir)
    if not variant_runs:
        print("No runs found. Expected directories like: circle_packing_base_phase_2_run0/")
        return

    total_runs = sum(len(v) for v in variant_runs.values())
    print(f"Found {total_runs} runs across {len(variant_runs)} variants:")
    for variant, dirs in sorted(variant_runs.items()):
        print(f"  {_short_variant_label(variant)}: {len(dirs)} runs")
    print()

    print("Generating plots...")

    plot_metric_vs_iteration(
        variant_runs,
        metric_key="sum_radii",
        ylabel="Sum of Radii (running best)",
        title="Sum of Radii vs Iteration",
        out_path=os.path.join(out_dir, "sum_radii_vs_iteration.png"),
        running_max=True,
    )

    plot_metric_vs_iteration(
        variant_runs,
        metric_key="target_ratio",
        ylabel="Target Ratio (running best)",
        title="Target Ratio vs Iteration",
        out_path=os.path.join(out_dir, "target_ratio_vs_iteration.png"),
        running_max=True,
    )

    plot_cumulative_tokens(
        variant_runs,
        title="Cumulative Token Usage vs Iteration",
        out_path=os.path.join(out_dir, "tokens_vs_iteration.png"),
    )

    print(f"\nAll plots saved to {out_dir}/")


if __name__ == "__main__":
    main()
