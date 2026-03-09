#!/usr/bin/env python3
"""
Planner evaluation experiment runner.

Runs the same task under multiple configurations and collects metrics
for comparative analysis.  Each OpenEvolve run is launched as a subprocess
so that all stdout/stderr is captured to log files, keeping the terminal clean.

Usage:
    python experiments/run_experiment.py \
        --task circle_packing \
        --phase-iterations 0 50 \
        --runs 5 \
        --parallel 5 \
        --run-name circle_packing_iter0_50_r5

Configurations tested:
    A) base            – standard OpenEvolve, no planner
    B) fixed_planning  – planner forced on every iteration
    C) gated_planning  – planner with gate logic (default thresholds)
    D) no_critique     – planner with critique stage bypassed (ablation)
"""

import argparse
import atexit
import copy
import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

# Root of the openevolve project
PROJECT_ROOT = Path(__file__).resolve().parent.parent

_print_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Child process tracking — ensures subprocesses are killed on Ctrl+C / exit
# ---------------------------------------------------------------------------
_active_procs: List[subprocess.Popen] = []
_procs_lock = threading.Lock()


def _register_proc(proc: subprocess.Popen) -> None:
    with _procs_lock:
        _active_procs.append(proc)


def _unregister_proc(proc: subprocess.Popen) -> None:
    with _procs_lock:
        try:
            _active_procs.remove(proc)
        except ValueError:
            pass


def _kill_all_children() -> None:
    """Terminate all tracked child processes and their process groups."""
    with _procs_lock:
        procs = list(_active_procs)
    for proc in procs:
        try:
            # Kill the entire process group so grandchildren are also cleaned up
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, OSError):
            pass
    # Give them a moment, then force kill
    time.sleep(0.5)
    for proc in procs:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass


def _signal_handler(_signum, _frame):
    """Handle Ctrl+C: kill all children, then exit."""
    print("\n\nInterrupted — killing all running subprocesses...")
    _kill_all_children()
    sys.exit(1)


signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)
atexit.register(_kill_all_children)


def _tprint(msg: str) -> None:
    """Thread-safe print."""
    with _print_lock:
        print(msg, flush=True)


# ---------------------------------------------------------------------------
# Configuration variants
# ---------------------------------------------------------------------------

VARIANTS = {
    "base": {
        "description": "Standard OpenEvolve — no planner",
        "planner": {"enabled": False},
    },
    "fixed_planning": {
        "description": "Planner forced on every iteration",
        "planner": {
            "enabled": True,
            # Gate always fires: set thresholds to trigger on everything
            "stagnation_threshold": 0,
            "failure_rate_threshold": 0.0,
            "complexity_threshold": 0,
            "gate_probability": 1.0,
            "num_plan_proposals": 3,
            "num_critique_rounds": 1,
        },
    },
    "gated_planning": {
        "description": "Planner with gate logic (triggers on stagnation/failure/complexity)",
        "planner": {
            "enabled": True,
            "stagnation_threshold": 3,
            "failure_rate_threshold": 0.5,
            "failure_rate_window": 10,
            "complexity_threshold": 5000,
            "gate_probability": 0.0,
            "num_plan_proposals": 3,
            "num_critique_rounds": 1,
        },
    },
    "no_critique": {
        "description": "Planner with critique bypassed (ablation study)",
        "planner": {
            "enabled": True,
            "stagnation_threshold": 3,
            "failure_rate_threshold": 0.5,
            "failure_rate_window": 10,
            "complexity_threshold": 5000,
            "gate_probability": 0.0,
            "num_plan_proposals": 3,
            "num_critique_rounds": 0,  # Skip critique
        },
    },
}

# ---------------------------------------------------------------------------
# Benchmark tasks registry
# ---------------------------------------------------------------------------

# Per-task overrides for target thresholds and difficulty labels.
# Tasks not listed here use defaults (target_threshold=0.8, difficulty="medium").
TASK_OVERRIDES = {
    "function_minimization": {"target_threshold": 0.9, "difficulty": "medium"},
    "tsp_tour_minimization": {"target_threshold": 0.8, "difficulty": "hard"},
    "symbolic_regression": {"target_threshold": 0.85, "difficulty": "medium"},
    "circle_packing": {
        "target_threshold": 0.7,
        "difficulty": "hard",
        "phases": [
            {
                "name": "phase_1",
                "description": "Initial exploration",
                "config": "examples/circle_packing/config_phase_1_openai.yaml",
                "initial_program": "examples/circle_packing/initial_program.py",
                "iterations": 100,
            },
            {
                "name": "phase_2",
                "description": "Breaking through the plateau",
                "config": "examples/circle_packing/config_phase_2_openai.yaml",
                "initial_program": None,  # Uses best program from phase 1
                "iterations": 100,
            },
        ],
    },
    "circle_packing_with_artifacts": {"target_threshold": 0.7, "difficulty": "hard"},
    "attention_optimization": {"target_threshold": 0.8, "difficulty": "hard"},
    "arc_benchmark": {"target_threshold": 0.5, "difficulty": "hard"},
}


def _discover_tasks() -> Dict[str, Dict[str, Any]]:
    """
    Auto-discover benchmark tasks from the examples/ directory.

    A valid task must have initial_program.py and evaluator.py.
    Config resolution order (first match wins):
      1. config_phase_1_openai.yaml  (OpenAI-specific)
      2. config_openai.yaml
      3. config.yaml                 (generic default)
      4. config_phase_1.yaml
      5. any config*.yaml
    """
    examples_dir = PROJECT_ROOT / "examples"
    tasks = {}

    if not examples_dir.exists():
        return tasks

    # Preference order for config files
    config_candidates = [
        "config_phase_1_openai.yaml",
        "config_openai.yaml",
        "config.yaml",
        "config_phase_1.yaml",
    ]

    for task_dir in sorted(examples_dir.iterdir()):
        if not task_dir.is_dir():
            continue
        initial = task_dir / "initial_program.py"
        evaluator = task_dir / "evaluator.py"
        if not initial.exists() or not evaluator.exists():
            continue

        # Find config file by preference order
        config_path = None
        for candidate in config_candidates:
            if (task_dir / candidate).exists():
                config_path = str(task_dir / candidate)
                break
        if config_path is None:
            configs = list(task_dir.glob("config*.yaml"))
            if configs:
                config_path = str(configs[0])

        if config_path is None:
            continue

        name = task_dir.name
        overrides = TASK_OVERRIDES.get(name, {})
        tasks[name] = {
            "initial_program": str(initial.relative_to(PROJECT_ROOT)),
            "evaluator": str(evaluator.relative_to(PROJECT_ROOT)),
            "config": str(Path(config_path).relative_to(PROJECT_ROOT)),
            "target_threshold": overrides.get("target_threshold", 0.8),
            "difficulty": overrides.get("difficulty", "medium"),
        }

    return tasks


TASKS = _discover_tasks()

BASE_SEED = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_run_config(
    base_config_path: str,
    variant_name: str,
    variant_overrides: Dict[str, Any],
    seed: int,
    output_dir: Path,
) -> Path:
    """Load a base YAML config, apply variant planner overrides + seed, write to output_dir."""
    with open(base_config_path) as f:
        cfg = yaml.safe_load(f) or {}

    # Inject planner overrides
    planner = variant_overrides.get("planner", {})
    if planner:
        cfg["planner"] = {**(cfg.get("planner") or {}), **planner}

    # Set random seed
    cfg["random_seed"] = seed

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"config_{variant_name}.yaml"
    with open(out_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    return out_path


def _find_latest_checkpoint(output_dir: Path) -> Optional[str]:
    """Find the latest checkpoint directory inside an output dir."""
    checkpoint_dir = output_dir / "checkpoints"
    if not checkpoint_dir.exists():
        return None
    checkpoints = sorted(
        [d for d in checkpoint_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint_")],
        key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else 0,
    )
    return str(checkpoints[-1]) if checkpoints else None


# ---------------------------------------------------------------------------
# Single phase / single run
# ---------------------------------------------------------------------------

def _run_single_phase(
    config_path: Path,
    output_dir: Path,
    initial_program: str,
    evaluator: str,
    iterations: Optional[int] = None,
    checkpoint: Optional[str] = None,
) -> dict:
    """
    Run a single OpenEvolve phase as a subprocess.

    Returns metadata dict with status, elapsed_seconds, stdout_log, etc.
    """
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "openevolve-run.py"),
        str(initial_program),
        str(evaluator),
        "--config", str(config_path),
        "--output", str(output_dir),
    ]
    if iterations is not None:
        cmd.extend(["--iterations", str(iterations)])
    if checkpoint is not None:
        cmd.extend(["--checkpoint", checkpoint])

    output_dir.mkdir(parents=True, exist_ok=True)
    stdout_log = output_dir / "stdout.log"
    stderr_log = output_dir / "stderr.log"

    start_time = time.time()
    try:
        with open(stdout_log, "w") as out_f, open(stderr_log, "w") as err_f:
            proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=out_f,
                stderr=err_f,
                text=True,
                start_new_session=True,  # own process group for clean kill
            )
            _register_proc(proc)
            try:
                proc.wait(timeout=7200)  # 2 hour timeout per phase
            finally:
                _unregister_proc(proc)

        elapsed = time.time() - start_time

        meta = {
            "status": "success" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "elapsed_seconds": elapsed,
            "output_dir": str(output_dir),
            "stdout_log": str(stdout_log),
        }

        if proc.returncode != 0:
            try:
                meta["stderr_tail"] = stderr_log.read_text()[-2000:]
            except Exception:
                meta["stderr_tail"] = ""

        return meta

    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass
        return {"status": "timeout", "elapsed_seconds": time.time() - start_time,
                "stdout_log": str(stdout_log)}
    except Exception as e:
        return {"status": "error", "error": str(e), "stdout_log": str(stdout_log)}


def run_single(
    task_name: str,
    variant_name: str,
    config_path: str,
    initial_program: str,
    evaluator: str,
    iterations: int,
    output_dir: Path,
    run_index: int = 0,
    phases: Optional[List[Dict[str, Any]]] = None,
    label: str = "",
    print_fn: Callable[[str], None] = print,
) -> dict:
    """
    Execute one OpenEvolve run (possibly multi-phase) as subprocess(es).

    Returns metadata dict with status, elapsed, phase results.
    """
    seed = BASE_SEED + run_index
    variant = VARIANTS[variant_name]

    if not phases:
        # Single-phase run
        run_dir = output_dir / f"{task_name}_{variant_name}_run{run_index}"
        seeded_config = _make_run_config(config_path, variant_name, variant, seed, run_dir)
        print_fn(f"  [{label}] Starting...")
        meta = _run_single_phase(
            config_path=seeded_config,
            output_dir=run_dir,
            initial_program=initial_program,
            evaluator=evaluator,
            iterations=iterations,
        )
        if meta.get("stdout_log"):
            print_fn(f"  [{label}] Logs: tail -f {meta['stdout_log']}")
        return {"task": task_name, "variant": variant_name, "run_index": run_index,
                "label": label, **meta}

    # Multi-phase run: execute phases sequentially, chaining via checkpoints
    total_elapsed = 0
    phase_results = []
    prev_checkpoint = None

    for phase in phases:
        phase_name = phase["name"]
        phase_iters = phase.get("iterations", iterations)

        # Skip phases with 0 iterations
        if phase_iters == 0:
            print_fn(f"  [{label}] Skipping {phase_name} (0 iterations)")
            continue

        # Resolve phase config
        phase_config_path = phase.get("config")
        if phase_config_path:
            base_cfg = str(PROJECT_ROOT / phase_config_path)
        else:
            base_cfg = config_path

        phase_dir = output_dir / f"{task_name}_{variant_name}_{phase_name}_run{run_index}"
        seeded_config = _make_run_config(base_cfg, variant_name, variant, seed, phase_dir)

        print_fn(f"  [{label}] Starting {phase_name}...")

        meta = _run_single_phase(
            config_path=seeded_config,
            output_dir=phase_dir,
            initial_program=initial_program,
            evaluator=evaluator,
            iterations=phase_iters,
            checkpoint=prev_checkpoint,
        )
        phase_results.append(meta)
        total_elapsed += meta.get("elapsed_seconds", 0)

        if meta.get("stdout_log"):
            print_fn(f"  [{label}/{phase_name}] Logs: tail -f {meta['stdout_log']}")

        if meta.get("status") != "success":
            print_fn(f"  [{label}] {phase_name} failed — skipping remaining phases")
            break

        # Find latest checkpoint for next phase
        prev_checkpoint = _find_latest_checkpoint(phase_dir)
        if prev_checkpoint is None:
            print_fn(f"  [{label}] No checkpoint found after {phase_name} — skipping remaining phases")
            break

    # Determine overall status
    statuses = [p.get("status") for p in phase_results]
    if all(s == "success" for s in statuses):
        overall_status = "success"
    elif "timeout" in statuses:
        overall_status = "timeout"
    else:
        overall_status = "failed"

    return {
        "status": overall_status,
        "elapsed_seconds": total_elapsed,
        "task": task_name,
        "variant": variant_name,
        "run_index": run_index,
        "label": label,
        "phases": phase_results,
    }


# ---------------------------------------------------------------------------
# Full experiment
# ---------------------------------------------------------------------------

def run_experiment(
    task_names: List[str],
    variant_names: List[str],
    iterations: int,
    runs: int,
    output_dir: str,
    base_config_path: Optional[str] = None,
    dry_run: bool = False,
    phase_iterations: Optional[List[int]] = None,
    parallel: int = 1,
    run_name: Optional[str] = None,
) -> None:
    """
    Run the full A/B/C/D experiment matrix.

    For each (task, variant, run), launches OpenEvolve as a subprocess.
    If dry_run=True, prints the execution plan without running anything.
    """
    # Resolve run name and output directory
    if run_name is None:
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output_dir = os.path.join(output_dir, run_name)

    # Build execution plan
    plan: List[Dict[str, Any]] = []

    for task_name in task_names:
        if task_name not in TASKS:
            print(f"WARNING: Unknown task '{task_name}', skipping")
            continue

        task = TASKS[task_name]
        overrides = TASK_OVERRIDES.get(task_name, {})
        initial_program = str(PROJECT_ROOT / task["initial_program"])
        evaluator = str(PROJECT_ROOT / task["evaluator"])
        config_path = base_config_path or str(PROJECT_ROOT / task["config"])
        phases = overrides.get("phases", None)

        # Apply --phase-iterations overrides
        if phases and phase_iterations:
            phases = copy.deepcopy(phases)
            for i, phase in enumerate(phases):
                if i < len(phase_iterations):
                    phase["iterations"] = phase_iterations[i]

        if not os.path.exists(initial_program):
            print(f"WARNING: Initial program not found: {initial_program}, skipping task")
            continue

        for variant_name in variant_names:
            if variant_name not in VARIANTS:
                print(f"WARNING: Unknown variant '{variant_name}', skipping")
                continue

            for run_idx in range(runs):
                plan.append({
                    "task_name": task_name,
                    "variant_name": variant_name,
                    "run_index": run_idx,
                    "initial_program": initial_program,
                    "evaluator": evaluator,
                    "config_path": config_path,
                    "difficulty": task["difficulty"],
                    "phases": phases,
                })

    # --- Dry run: print plan and exit ---
    if dry_run:
        total_runs = len(plan)
        total_iters = total_runs * iterations

        # Estimate LLM calls per variant
        variant_call_estimates = {
            "base": 1,             # 1 LLM call per iteration
            "fixed_planning": 6,   # 3 proposals + 1 critique + 1 implement + 1 buffer
            "gated_planning": 2,   # ~30% planning trigger rate estimate
            "no_critique": 5,      # 3 proposals + 0 critique + 1 implement + 1 buffer
        }

        print("\n" + "=" * 72)
        print("  EXPERIMENT DRY RUN — Execution Plan")
        print("=" * 72)
        print(f"\n  Run name:         {run_name}")
        print(f"  Total runs:       {total_runs}")
        print(f"  Iterations/run:   {iterations}")
        print(f"  Total iterations: {total_iters}")
        print(f"  Parallelism:      {parallel} concurrent run(s)")
        print(f"  Output dir:       {output_dir}")
        print()

        # Group by task for display
        by_task: Dict[str, List[Dict]] = {}
        for p in plan:
            by_task.setdefault(p["task_name"], []).append(p)

        est_total_calls = 0
        for task_name, task_runs in by_task.items():
            task_info = TASKS[task_name]
            phases = task_runs[0].get("phases", None)
            variants_in_task = sorted(set(r["variant_name"] for r in task_runs))
            runs_count = len(task_runs) // len(variants_in_task)
            print(f"  Task: {task_name}")
            print(f"    Difficulty:        {task_info['difficulty']}")
            print(f"    Target threshold:  {task_info['target_threshold']}")
            print(f"    Config:            {task_info['config']}")
            print(f"    Initial program:   {task_info['initial_program']}")
            print(f"    Runs:              {runs_count}")

            if phases:
                total_phase_iters = sum(p.get("iterations", iterations) for p in phases)
                print(f"    Phases:            {len(phases)} (total {total_phase_iters} iterations)")
                for pi, phase in enumerate(phases):
                    p_iters = phase.get("iterations", iterations)
                    p_init = phase.get("initial_program", "← best from previous phase")
                    print(f"      Phase {pi+1}: {phase['name']} — {phase.get('description', '')}")
                    print(f"        Config:          {phase.get('config', 'inherited')}")
                    print(f"        Initial program:  {p_init}")
                    print(f"        Iterations:       {p_iters}")
            else:
                total_phase_iters = iterations

            print(f"    Variants:")
            for v in variants_in_task:
                desc = VARIANTS[v]["description"]
                planner_cfg = VARIANTS[v]["planner"]
                enabled = planner_cfg.get("enabled", False)

                est_calls = variant_call_estimates.get(v, 1) * total_phase_iters * runs_count
                est_total_calls += est_calls

                print(f"      - {v:20s}  planner={'ON' if enabled else 'OFF':3s}  "
                      f"~{est_calls:,} LLM calls  ({desc})")

                if enabled:
                    gate_prob = planner_cfg.get("gate_probability", 0)
                    stag = planner_cfg.get("stagnation_threshold", "N/A")
                    fail = planner_cfg.get("failure_rate_threshold", "N/A")
                    crit = planner_cfg.get("num_critique_rounds", 1)
                    props = planner_cfg.get("num_plan_proposals", 3)
                    print(f"        gate_probability={gate_prob}, stagnation_threshold={stag}, "
                          f"failure_rate_threshold={fail}")
                    print(f"        num_proposals={props}, critique_rounds={crit}")
            print()

        print(f"  Estimated total LLM calls: ~{est_total_calls:,}")
        print()

        # Run schedule table
        print("  Run Schedule:")
        print(f"  {'#':>4s}  {'Task':25s} {'Variant':20s} {'Phase':15s} {'Run':>6s} {'Iters':>6s}")
        print(f"  {'—'*4}  {'—'*25} {'—'*20} {'—'*15} {'—'*6} {'—'*6}")
        row = 0
        for p in plan:
            if p.get("phases"):
                for phase in p["phases"]:
                    row += 1
                    p_iters = phase.get("iterations", iterations)
                    print(f"  {row:4d}  {p['task_name']:25s} {p['variant_name']:20s} "
                          f"{phase['name']:15s} {p['run_index']:6d} {p_iters:6d}")
            else:
                row += 1
                print(f"  {row:4d}  {p['task_name']:25s} {p['variant_name']:20s} "
                      f"{'single':15s} {p['run_index']:6d} {iterations:6d}")

        print("\n" + "=" * 72)
        print(f"  To execute, remove the --dry-run flag.")
        print("=" * 72 + "\n")
        return

    # --- Actual execution ---
    os.makedirs(output_dir, exist_ok=True)

    # Save run metadata for reproducibility
    run_meta = {
        "run_name": run_name,
        "task_names": task_names,
        "variant_names": variant_names,
        "iterations": iterations,
        "runs": runs,
        "parallel": parallel,
        "phase_iterations": phase_iterations,
        "base_config_path": base_config_path,
        "started_at": datetime.now().isoformat(),
        "num_plan_entries": len(plan),
    }
    meta_path = os.path.join(output_dir, "run_meta.json")
    with open(meta_path, "w") as f:
        json.dump(run_meta, f, indent=2)

    # Print clean header
    total = len(plan)
    print(f"=== Planner Evaluation Experiment ===")
    print(f"Run name: {run_name}")
    print(f"Results:  {os.path.abspath(output_dir)}")
    print(f"Tasks: {task_names}")
    print(f"Variants: {variant_names}")
    print(f"Runs per combination: {runs}")
    print(f"Total experiments: {total}")
    print(f"Parallelism: {parallel}")
    print()

    all_results = []
    results_lock = threading.Lock()
    completed_count = [0]  # mutable counter for threads

    def _run_entry(entry: Dict[str, Any], label: str) -> None:
        result = run_single(
            task_name=entry["task_name"],
            variant_name=entry["variant_name"],
            config_path=entry["config_path"],
            initial_program=entry["initial_program"],
            evaluator=entry["evaluator"],
            iterations=iterations,
            output_dir=Path(output_dir),
            run_index=entry["run_index"],
            phases=entry.get("phases"),
            label=label,
            print_fn=_tprint,
        )

        with results_lock:
            all_results.append(result)
            completed_count[0] += 1
            done = completed_count[0]

        status = result.get("status", "?")
        elapsed = result.get("elapsed_seconds", 0)
        icon = {"success": "OK", "failed": "FAIL", "timeout": "TIMEOUT"}.get(status, "?")
        _tprint(f"[{done}/{total} done] {label} -- [{icon}] {elapsed:.1f}s")

    print(f"Launching {total} experiments with up to {parallel} in parallel...")

    if parallel <= 1:
        for idx, entry in enumerate(plan, 1):
            label = f"{entry['task_name']}/{entry['variant_name']}/run_{entry['run_index'] + 1}"
            print(f"  [{idx}/{total}] Submitted: {label}")
            _run_entry(entry, label)
    else:
        with ThreadPoolExecutor(max_workers=parallel) as executor:
            futures = {}
            for idx, entry in enumerate(plan, 1):
                label = f"{entry['task_name']}/{entry['variant_name']}/run_{entry['run_index'] + 1}"
                print(f"  [{idx}/{total}] Submitted: {label}")
                future = executor.submit(_run_entry, entry, label)
                futures[future] = idx

            print(f"\nAll {total} jobs submitted. Waiting for results...\n")

            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    _tprint(f"  ERROR: job failed with {e}")

    # Save experiment summary
    summary_path = os.path.join(output_dir, "experiment_summary.json")
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_name": run_name,
        "tasks": task_names,
        "variants": variant_names,
        "runs_per_combination": runs,
        "parallel": parallel,
        "phase_iterations": phase_iterations,
        "results": all_results,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Quick summary
    print(f"\n{'='*60}")
    print("Quick Summary:")
    for r in sorted(
        all_results,
        key=lambda x: (x.get("task", ""), x.get("variant", ""), x.get("run_index", 0)),
    ):
        icon = {"success": "OK", "failed": "FAIL", "timeout": "TIMEOUT"}.get(
            r.get("status"), "?"
        )
        print(f"  [{icon}] {r.get('label', '?')} - {r.get('elapsed_seconds', 0):.1f}s")

    print(f"\nResults saved to: {summary_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run planner evaluation experiments")
    parser.add_argument(
        "--task",
        nargs="+",
        default=["function_minimization"],
        help=f"Task(s) to benchmark. Discovered: {', '.join(sorted(TASKS.keys()))}",
    )
    parser.add_argument(
        "--variant",
        nargs="+",
        default=list(VARIANTS.keys()),
        help=f"Config variant(s) to test. Available: {', '.join(sorted(VARIANTS.keys()))}",
    )
    parser.add_argument(
        "--iterations", type=int, default=50, help="Iterations per run"
    )
    parser.add_argument(
        "--runs", type=int, default=3, help="Runs per (task, variant) pair"
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Name for this experiment run. Creates a subdirectory under --output "
             "(e.g. --run-name my_exp → experiments/results/my_exp/). "
             "Auto-generated from timestamp if not provided.",
    )
    parser.add_argument(
        "--output",
        default="experiments/results",
        help="Base output directory for results",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Override base config YAML (uses task default if not set)",
    )
    parser.add_argument(
        "--phase-iterations",
        nargs="+",
        type=int,
        default=None,
        help="Override iterations per phase (e.g. --phase-iterations 50 100 for phase1=50, phase2=100). "
             "Falls back to --iterations for any unspecified phases.",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of experiment runs to execute concurrently (default: 1 = sequential). "
             "Each run already uses parallel workers internally, so set this conservatively.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print execution plan without running anything",
    )
    args = parser.parse_args()

    run_experiment(
        task_names=args.task,
        variant_names=args.variant,
        iterations=args.iterations,
        runs=args.runs,
        output_dir=args.output,
        base_config_path=args.config,
        dry_run=args.dry_run,
        phase_iterations=args.phase_iterations,
        parallel=args.parallel,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
