# Planner Stage — Design & Implementation Guide

## Overview

The planner is a meta-planning layer added on top of OpenEvolve's standard evolutionary loop. When triggered, it generates high-level algorithm sketches (not implementation code), critiques them, selects the best one, and converts it into an implementation prompt that replaces the standard evolution prompt for that iteration.

**Core idea**: Instead of blind mutation, strategically plan what to change when the evolution is struggling (stagnating, failing, or growing too complex).

## Workflow

```
Sample parent program from database
        |
        v
    Gate check: should we plan?
        |
   NO --+-- YES
   |         |
   v         v
Standard   1. Generate N proposals (parallel LLM calls)
evolution  2. Critique & rank proposals (M rounds)
prompt     3. Select best plan + refine pseudocode
   |       4. Build implementation prompt from plan
   |         |
   +----+----+
        |
        v
   Call LLM with chosen prompt
        |
        v
   Parse response -> evaluate child -> store in database
```

## Files

| File | What it does |
|------|-------------|
| `openevolve/planner.py` | Main `Planner` class — gate logic, proposal generation, critique, implementation prompt building |
| `openevolve/config.py` (lines 387-413) | `PlannerConfig` dataclass with all parameters |
| `openevolve/process_parallel.py` | Worker process integration — lazily initializes planner, calls it before LLM generation |
| `openevolve/iteration.py` | Shared-database worker integration (same pattern) |
| `openevolve/prompts/defaults/planner_system.txt` | System prompt for planner LLM calls |
| `openevolve/prompts/defaults/planner_propose.txt` | Template for generating algorithm proposals |
| `openevolve/prompts/defaults/planner_critique.txt` | Template for critiquing and ranking proposals |
| `openevolve/prompts/defaults/planner_implement.txt` | Template for diff-based implementation |
| `openevolve/prompts/defaults/planner_implement_full.txt` | Template for full-rewrite implementation |
| `experiments/run_experiment.py` | Experiment variants (base, fixed_planning, gated_planning, no_critique) |

## Parameters

All parameters live in `PlannerConfig` (`openevolve/config.py`):

### Enable/Disable

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enabled` | bool | `False` | Master switch. When False, planner is never initialized or called. |

### Gate Thresholds

The gate checks four independent signals. Any one triggering is enough to activate planning. Multiple can fire simultaneously.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `stagnation_threshold` | int | `3` | Number of consecutive iterations where fitness is unchanged (delta < 1e-6) before triggering. Looks at the parent's lineage history. |
| `failure_rate_threshold` | float | `0.5` | Fraction of recent programs with near-zero fitness (< 1e-6) that triggers planning. Range: 0.0-1.0. |
| `failure_rate_window` | int | `10` | Number of recent programs to examine for failure rate calculation. |
| `complexity_threshold` | int | `5000` | Code length in characters. If parent code exceeds this, planning triggers. Set to 0 to always trigger on complexity. |
| `gate_probability` | float | `0.0` | Random trigger probability. Checked only if no other signal fired. Set to 1.0 to force planning every iteration. |

### Planning Stages

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `num_plan_proposals` | int | `3` | Number of independent algorithm sketches to generate (in parallel). More proposals = more diversity but higher token cost. |
| `num_critique_rounds` | int | `1` | Number of critique refinement passes. Round 1 critiques all proposals. Round N>1 reviews the previous critique. Set to 0 to skip critique entirely. |

### LLM Settings

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `planner_temperature` | float | `None` | Temperature for planner LLM calls. Falls back to the ensemble's default if None. |
| `planner_max_tokens` | int | `2048` | Max output tokens for planner LLM calls (proposals, critique, implementation). |

### Metadata

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `log_plans` | bool | `True` | Store plan text in child program metadata for traceability. Saved as `metadata.planner` in program JSON files. |

## Gate Logic Detail

In `planner.py`, `should_plan()` runs these checks in order:

1. **Stagnation** (`_check_stagnation`): Walks backward through the parent's `previous_programs` lineage. Counts consecutive programs with identical fitness (within 1e-6). Triggers if count >= `stagnation_threshold`.

2. **Failure rate** (`_check_failure_rate`): Examines the last `failure_rate_window` programs. Counts those with fitness < 1e-6 as failures. Triggers if failure rate >= `failure_rate_threshold`.

3. **Complexity** (`_check_complexity`): Checks `len(parent_code)` against `complexity_threshold`. Triggers if exceeded.

4. **Random gate**: Only checked if none of the above triggered. Fires with probability `gate_probability`.

Each check that fires appends a human-readable reason string. These reasons are stored in program metadata and logged.

## Proposal Generation

`_generate_proposals()` makes `num_plan_proposals` parallel LLM calls using `planner_propose.txt`. Each call receives:
- Current program code
- Current fitness score and feature coordinates
- Trigger signals (why planning was activated)
- Evolution context

Each proposal must follow a structured format:
1. **What Should Change** — specific algorithmic/structural change
2. **Why It Might Help** — expected benefit
3. **Invariants That Must Be Preserved** — correctness contracts
4. **Expected Tradeoffs and Risks** — complexity, memory, edge cases
5. **Pseudocode Sketch** — algorithm-level, not implementation code

## Critique Stage

`_critique_proposals()` evaluates each proposal on:
- **Correctness Risk**: High / Medium / Low
- **Complexity Impact**: Better / Neutral / Worse
- **Likely Failure Modes**: compile errors, wrong output, timeout
- **Compatibility**: respects constraints and interfaces

Output:
1. **Ranking**: Plans ordered best-to-worst
2. **Selected Plan**: Which plan to implement
3. **Refined Pseudocode**: Corrected version incorporating critique feedback

Multi-round critique feeds previous critique back as context: "Review your previous critique. Are there any risks you missed?"

## Implementation Prompt

`build_implementation_prompt()` converts the winning plan into code instructions. Two modes based on `config.diff_based_evolution`:
- **Diff-based** (`planner_implement.txt`): SEARCH/REPLACE format for targeted edits
- **Full rewrite** (`planner_implement_full.txt`): Complete program rewrite

## Experiment Variants

Defined in `experiments/run_experiment.py` `VARIANTS` dict:

### A) `base` — No planner
```yaml
planner:
  enabled: false
```
Standard OpenEvolve. Control group.

### B) `fixed_planning` — Plan every iteration
```yaml
planner:
  enabled: true
  stagnation_threshold: 0
  failure_rate_threshold: 0.0
  complexity_threshold: 0
  gate_probability: 1.0
  num_plan_proposals: 3
  num_critique_rounds: 1
```
Forces planning on every single iteration. Measures maximum planner impact and token overhead.

### C) `gated_planning` — Plan only when needed
```yaml
planner:
  enabled: true
  stagnation_threshold: 3
  failure_rate_threshold: 0.5
  failure_rate_window: 10
  complexity_threshold: 5000
  gate_probability: 0.0
  num_plan_proposals: 3
  num_critique_rounds: 1
```
Planning activates only when evolution is struggling. The intended production configuration.

### D) `no_critique` — Ablation: skip critique
```yaml
planner:
  enabled: true
  stagnation_threshold: 3
  failure_rate_threshold: 0.5
  failure_rate_window: 10
  complexity_threshold: 5000
  gate_probability: 0.0
  num_plan_proposals: 3
  num_critique_rounds: 0    # <-- key difference
```
Same gate as `gated_planning` but skips critique entirely. Uses the first proposal directly. Tests whether critique adds value.

## Token Cost Estimate

Per planning-triggered iteration (with defaults):
- **Proposals**: 3 LLM calls (parallel)
- **Critique**: 1 LLM call
- **Implementation**: 1 LLM call (replaces the standard evolution call)
- **Total**: ~5 LLM calls vs 1 for standard evolution

With `fixed_planning`, every iteration costs ~5x. With `gated_planning`, only triggered iterations pay the overhead.

## Metadata Stored Per Program

When planner triggers, the child program's metadata includes:
```json
{
  "planner": {
    "triggered": true,
    "trigger_reasons": ["Lineage stagnation: fitness unchanged (0.5250) for 3 attempts"],
    "num_proposals": 3,
    "selected_plan": "<refined pseudocode, truncated to 2000 chars>"
  }
}
```

## Fallback Behavior

If planning fails (LLM error, timeout, etc.), the iteration falls back to the standard evolution prompt and logs a warning. Individual failures don't crash the evolution.
