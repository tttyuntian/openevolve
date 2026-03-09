"""
Metrics collector for planner evaluation experiments.

Wraps an OpenEvolve run and collects per-iteration telemetry for later analysis:
  - fitness trajectory
  - planner gate decisions
  - token/LLM call counts
  - code length (bloat tracking)
  - wall-clock time per iteration
"""

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class IterationRecord:
    """One row in the experiment log."""

    iteration: int = 0
    wall_time_s: float = 0.0
    fitness: float = 0.0
    metrics: Dict[str, float] = field(default_factory=dict)
    parent_id: str = ""
    child_id: str = ""
    code_length: int = 0
    generation: int = 0
    island: int = 0

    # Planner-specific
    planner_triggered: bool = False
    planner_trigger_reasons: List[str] = field(default_factory=list)
    planner_num_proposals: int = 0

    # Token usage
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    # Outcome classification
    is_improvement: bool = False
    is_failure: bool = False  # fitness ~ 0


@dataclass
class ExperimentSummary:
    """Aggregated summary of a single experimental run."""

    experiment_name: str = ""
    config_variant: str = ""  # "base", "fixed_planning", "gated_planning", "no_critique"
    task_name: str = ""
    total_iterations: int = 0
    total_wall_time_s: float = 0.0

    # Quality
    best_fitness: float = 0.0
    best_iteration: int = 0
    final_fitness: float = 0.0

    # Efficiency
    generations_to_threshold: Optional[int] = None  # first iter to hit target
    total_llm_calls: int = 0  # includes planner calls
    total_planner_calls: int = 0  # planner-only calls
    improvement_count: int = 0
    failure_count: int = 0

    # Robustness
    failure_rate: float = 0.0
    stagnation_longest_streak: int = 0

    # Code bloat
    initial_code_length: int = 0
    final_code_length: int = 0
    max_code_length: int = 0

    # Token usage
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0

    # Pass@k (populated during analysis)
    pass_at_k: Dict[int, float] = field(default_factory=dict)


class MetricsCollector:
    """
    Collects per-iteration metrics from an OpenEvolve run.

    Usage:
        collector = MetricsCollector("exp_base_sorting", "base", "sorting")

        # After each iteration result is processed in the controller/parallel loop:
        collector.record_iteration(iteration, child_program, parent_program, elapsed)

        # At the end:
        collector.finalize(target_threshold=0.95)
        collector.save("experiments/results/")
    """

    def __init__(self, experiment_name: str, config_variant: str, task_name: str):
        self.experiment_name = experiment_name
        self.config_variant = config_variant
        self.task_name = task_name

        self.records: List[IterationRecord] = []
        self.start_time = time.time()
        self._best_fitness = float("-inf")
        self._best_iteration = 0
        self._stagnation_counter = 0
        self._max_stagnation = 0
        self._initial_code_length: Optional[int] = None

    def record_iteration(
        self,
        iteration: int,
        child_program,  # Program dataclass
        parent_program,  # Program dataclass or None
        elapsed_s: float,
        feature_dimensions: Optional[List[str]] = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        """Record metrics from a completed iteration."""
        from openevolve.utils.metrics_utils import get_fitness_score

        feature_dims = feature_dimensions or []
        fitness = get_fitness_score(child_program.metrics, feature_dims)

        is_improvement = fitness > self._best_fitness
        is_failure = fitness < 1e-6

        if is_improvement:
            self._best_fitness = fitness
            self._best_iteration = iteration
            self._stagnation_counter = 0
        else:
            self._stagnation_counter += 1
            self._max_stagnation = max(self._max_stagnation, self._stagnation_counter)

        if self._initial_code_length is None:
            self._initial_code_length = len(child_program.code)

        # Extract planner metadata
        planner_meta = child_program.metadata.get("planner", {})

        rec = IterationRecord(
            iteration=iteration,
            wall_time_s=elapsed_s,
            fitness=fitness,
            metrics=dict(child_program.metrics),
            parent_id=child_program.parent_id or "",
            child_id=child_program.id,
            code_length=len(child_program.code),
            generation=child_program.generation,
            island=child_program.metadata.get("island", 0),
            planner_triggered=planner_meta.get("triggered", False),
            planner_trigger_reasons=planner_meta.get("trigger_reasons", []),
            planner_num_proposals=planner_meta.get("num_proposals", 0),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            is_improvement=is_improvement,
            is_failure=is_failure,
        )
        self.records.append(rec)

    def finalize(self, target_threshold: Optional[float] = None) -> ExperimentSummary:
        """Compute aggregate summary after all iterations."""
        total_time = time.time() - self.start_time

        # Generations to threshold
        gen_to_threshold = None
        if target_threshold is not None:
            for rec in self.records:
                if rec.fitness >= target_threshold:
                    gen_to_threshold = rec.iteration
                    break

        improvement_count = sum(1 for r in self.records if r.is_improvement)
        failure_count = sum(1 for r in self.records if r.is_failure)
        planner_calls = sum(1 for r in self.records if r.planner_triggered)

        # Estimate total LLM calls:
        #   - 1 call per normal iteration
        #   - For planner iterations: num_proposals + 1 critique + 1 implementation = N+2
        total_llm = 0
        for r in self.records:
            if r.planner_triggered:
                total_llm += r.planner_num_proposals + 2  # proposals + critique + implement
            else:
                total_llm += 1

        # Pass@k: probability of at least one success in first k attempts
        pass_at_k = {}
        for k in [1, 5, 10, 25, 50, 100]:
            if k <= len(self.records):
                first_k = self.records[:k]
                any_success = any(
                    r.fitness >= (target_threshold or 0.5) for r in first_k
                )
                pass_at_k[k] = 1.0 if any_success else 0.0
            # For proper pass@k estimation across multiple runs, the analysis
            # script will compute the empirical probability.

        final_code_length = self.records[-1].code_length if self.records else 0
        max_code_length = max((r.code_length for r in self.records), default=0)

        # Aggregate token usage
        total_prompt_tokens = sum(r.prompt_tokens for r in self.records)
        total_completion_tokens = sum(r.completion_tokens for r in self.records)

        self.summary = ExperimentSummary(
            experiment_name=self.experiment_name,
            config_variant=self.config_variant,
            task_name=self.task_name,
            total_iterations=len(self.records),
            total_wall_time_s=total_time,
            best_fitness=self._best_fitness,
            best_iteration=self._best_iteration,
            final_fitness=self.records[-1].fitness if self.records else 0.0,
            generations_to_threshold=gen_to_threshold,
            total_llm_calls=total_llm,
            total_planner_calls=planner_calls,
            improvement_count=improvement_count,
            failure_count=failure_count,
            failure_rate=failure_count / max(1, len(self.records)),
            stagnation_longest_streak=self._max_stagnation,
            initial_code_length=self._initial_code_length or 0,
            final_code_length=final_code_length,
            max_code_length=max_code_length,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_tokens=total_prompt_tokens + total_completion_tokens,
            pass_at_k=pass_at_k,
        )
        return self.summary

    def save(self, output_dir: str) -> None:
        """Save raw iteration records and summary to JSON files."""
        os.makedirs(output_dir, exist_ok=True)

        records_path = os.path.join(output_dir, f"{self.experiment_name}_records.jsonl")
        with open(records_path, "w") as f:
            for rec in self.records:
                f.write(json.dumps(asdict(rec)) + "\n")

        if hasattr(self, "summary"):
            summary_path = os.path.join(output_dir, f"{self.experiment_name}_summary.json")
            with open(summary_path, "w") as f:
                json.dump(asdict(self.summary), f, indent=2)

        logger.info(f"Saved {len(self.records)} records to {records_path}")
