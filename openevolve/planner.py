"""
Planning stage for OpenEvolve — gate, propose, critique, implement.

When triggered, replaces the standard direct-mutation LLM call with a
multi-step planning pipeline:

  1. Gate          – decide whether this iteration needs planning
  2. Propose       – generate N algorithm sketches via LLM
  3. Critique      – have an LLM critique and rank the proposals
  4. Implement     – convert the winning plan into executable code
"""

import asyncio
import logging
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from openevolve.config import PlannerConfig
from openevolve.llm.ensemble import LLMEnsemble
from openevolve.prompt.templates import TemplateManager
from openevolve.utils.metrics_utils import get_fitness_score, format_feature_coordinates

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PlanProposal:
    """A single algorithm-sketch proposal returned by the planner LLM."""
    index: int
    text: str


@dataclass
class PlanResult:
    """The full output of the planning pipeline."""
    triggered: bool = False
    trigger_reasons: List[str] = field(default_factory=list)
    proposals: List[PlanProposal] = field(default_factory=list)
    critique: str = ""
    selected_plan: str = ""
    implementation_prompt: Dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Gate signals
# ---------------------------------------------------------------------------

def _check_stagnation(
    parent_metrics: Dict[str, float],
    previous_programs: List[Dict[str, Any]],
    feature_dimensions: List[str],
    threshold: int,
) -> Optional[str]:
    """Return a trigger reason if the lineage has stagnated."""
    if not previous_programs or threshold <= 0:
        return None

    current_fitness = get_fitness_score(parent_metrics, feature_dimensions)
    stagnant_count = 0
    for prog in reversed(previous_programs):
        prev_fitness = get_fitness_score(prog.get("metrics", {}), feature_dimensions)
        if abs(current_fitness - prev_fitness) < 1e-6:
            stagnant_count += 1
        else:
            break

    if stagnant_count >= threshold:
        return (
            f"Lineage stagnation: fitness has been unchanged ({current_fitness:.4f}) "
            f"for the last {stagnant_count} attempts (threshold: {threshold})"
        )
    return None


def _check_failure_rate(
    previous_programs: List[Dict[str, Any]],
    feature_dimensions: List[str],
    rate_threshold: float,
    window: int,
) -> Optional[str]:
    """Return a trigger reason if recent failure rate is high."""
    if not previous_programs or window <= 0:
        return None

    recent = previous_programs[-window:]
    failures = 0
    for prog in recent:
        metrics = prog.get("metrics", {})
        fitness = get_fitness_score(metrics, feature_dimensions)
        # A program with zero or near-zero fitness is treated as a failure
        if fitness < 1e-6:
            failures += 1

    rate = failures / len(recent)
    if rate >= rate_threshold:
        return (
            f"High failure rate: {failures}/{len(recent)} recent attempts "
            f"({rate:.0%}) scored near-zero (threshold: {rate_threshold:.0%})"
        )
    return None


def _check_complexity(code: str, threshold: int) -> Optional[str]:
    """Return a trigger reason if code is very long."""
    if threshold <= 0:
        return None
    if len(code) > threshold:
        return (
            f"High code complexity: {len(code)} chars "
            f"(threshold: {threshold}). A strategic rethink may help."
        )
    return None


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

class Planner:
    """
    Orchestrates the planning pipeline: gate → propose → critique → implement.

    The planner uses the same LLMEnsemble as evolution, but with dedicated
    prompt templates loaded from the ``prompts/defaults/planner_*.txt`` files.
    """

    def __init__(
        self,
        config: PlannerConfig,
        llm_ensemble: LLMEnsemble,
        template_manager: TemplateManager,
    ):
        self.config = config
        self.llm = llm_ensemble
        self.tm = template_manager

    # ------------------------------------------------------------------
    # 1. Gate
    # ------------------------------------------------------------------

    def should_plan(
        self,
        parent_code: str,
        parent_metrics: Dict[str, float],
        previous_programs: List[Dict[str, Any]],
        feature_dimensions: List[str],
        artifacts: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, List[str]]:
        """
        Decide whether this iteration should go through the planning stage.

        Returns ``(should_trigger, list_of_reason_strings)``.
        """
        if not self.config.enabled:
            return False, []

        reasons: List[str] = []

        # Stagnation check
        reason = _check_stagnation(
            parent_metrics, previous_programs, feature_dimensions,
            self.config.stagnation_threshold,
        )
        if reason:
            reasons.append(reason)

        # Failure-rate check
        reason = _check_failure_rate(
            previous_programs, feature_dimensions,
            self.config.failure_rate_threshold,
            self.config.failure_rate_window,
        )
        if reason:
            reasons.append(reason)

        # Complexity check
        reason = _check_complexity(parent_code, self.config.complexity_threshold)
        if reason:
            reasons.append(reason)

        # Random gate (for exploration)
        if not reasons and self.config.gate_probability > 0:
            if random.random() < self.config.gate_probability:
                reasons.append(
                    f"Random planning trigger (probability: {self.config.gate_probability:.2f})"
                )

        return bool(reasons), reasons

    # ------------------------------------------------------------------
    # 2. Propose
    # ------------------------------------------------------------------

    async def _generate_proposals(
        self,
        parent_code: str,
        parent_metrics: Dict[str, float],
        feature_dimensions: List[str],
        trigger_reasons: List[str],
        evolution_context: str,
        artifacts_section: str,
        language: str,
    ) -> List[PlanProposal]:
        """Call the LLM ``num_plan_proposals`` times to get algorithm sketches."""
        system_msg = self.tm.get_template("planner_system")
        propose_template = self.tm.get_template("planner_propose")

        fitness_score = get_fitness_score(parent_metrics, feature_dimensions)
        feature_coords = format_feature_coordinates(parent_metrics, feature_dimensions)
        trigger_signals = "\n".join(f"- {r}" for r in trigger_reasons)

        user_msg = propose_template.format(
            fitness_score=f"{fitness_score:.4f}",
            feature_coords=feature_coords,
            language=language,
            trigger_signals=trigger_signals,
            current_program=parent_code,
            evolution_context=evolution_context,
            artifacts=artifacts_section,
        )

        proposals: List[PlanProposal] = []
        tasks = []
        for i in range(self.config.num_plan_proposals):
            tasks.append(
                self.llm.generate_with_context(
                    system_message=system_msg,
                    messages=[{"role": "user", "content": user_msg}],
                )
            )

        responses = await asyncio.gather(*tasks, return_exceptions=True)
        for i, resp in enumerate(responses):
            if isinstance(resp, Exception):
                logger.warning(f"Plan proposal {i+1} failed: {resp}")
                continue
            if resp:
                proposals.append(PlanProposal(index=i + 1, text=resp))

        return proposals

    # ------------------------------------------------------------------
    # 3. Critique
    # ------------------------------------------------------------------

    async def _critique_proposals(
        self,
        proposals: List[PlanProposal],
        parent_code: str,
        parent_metrics: Dict[str, float],
        feature_dimensions: List[str],
        language: str,
    ) -> str:
        """Have the LLM critique and rank the proposals. Returns the critique text."""
        if not proposals:
            return ""

        system_msg = self.tm.get_template("planner_system")
        critique_template = self.tm.get_template("planner_critique")

        fitness_score = get_fitness_score(parent_metrics, feature_dimensions)

        plans_text_parts = []
        for p in proposals:
            plans_text_parts.append(f"## Plan {p.index}\n\n{p.text}")
        plans_text = "\n\n---\n\n".join(plans_text_parts)

        user_msg = critique_template.format(
            language=language,
            current_program=parent_code,
            fitness_score=f"{fitness_score:.4f}",
            plans_text=plans_text,
        )

        # Run critique rounds (each round sees the accumulated critique so far)
        full_critique = ""
        for round_idx in range(self.config.num_critique_rounds):
            messages = [{"role": "user", "content": user_msg}]
            if full_critique:
                # Feed previous critique as context for the next round
                messages = [
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": full_critique},
                    {
                        "role": "user",
                        "content": (
                            "Review your previous critique. Are there any risks you missed? "
                            "Update your ranking and refined pseudocode if needed."
                        ),
                    },
                ]
            try:
                response = await self.llm.generate_with_context(
                    system_message=system_msg, messages=messages,
                )
                if response:
                    full_critique = response
            except Exception as e:
                logger.warning(f"Critique round {round_idx+1} failed: {e}")

        return full_critique

    # ------------------------------------------------------------------
    # 4. Build implementation prompt
    # ------------------------------------------------------------------

    def build_implementation_prompt(
        self,
        selected_plan: str,
        parent_code: str,
        language: str,
        diff_based: bool = True,
    ) -> Dict[str, str]:
        """
        Build the final prompt that tells the coder LLM to implement the plan.

        Returns the same ``{"system": ..., "user": ...}`` dict format
        that the normal evolution prompt uses.
        """
        system_msg = self.tm.get_template("planner_system")

        template_key = "planner_implement" if diff_based else "planner_implement_full"
        implement_template = self.tm.get_template(template_key)

        user_msg = implement_template.format(
            selected_plan=selected_plan,
            language=language,
            current_program=parent_code,
        )
        return {"system": system_msg, "user": user_msg}

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    async def run(
        self,
        parent_code: str,
        parent_metrics: Dict[str, float],
        feature_dimensions: List[str],
        trigger_reasons: List[str],
        evolution_context: str,
        artifacts_section: str,
        language: str,
        diff_based: bool = True,
    ) -> PlanResult:
        """
        Execute the full planning pipeline: propose → critique → select → build prompt.

        Returns a ``PlanResult`` whose ``implementation_prompt`` field contains
        the ``{"system": ..., "user": ...}`` dict ready to be sent to the
        coder LLM (replacing the normal evolution prompt).
        """
        result = PlanResult(triggered=True, trigger_reasons=trigger_reasons)

        # --- Propose ---
        logger.info(
            f"Planner: generating {self.config.num_plan_proposals} proposals "
            f"(triggers: {', '.join(trigger_reasons)})"
        )
        proposals = await self._generate_proposals(
            parent_code=parent_code,
            parent_metrics=parent_metrics,
            feature_dimensions=feature_dimensions,
            trigger_reasons=trigger_reasons,
            evolution_context=evolution_context,
            artifacts_section=artifacts_section,
            language=language,
        )
        result.proposals = proposals

        if not proposals:
            logger.warning("Planner: no proposals generated, falling back to direct mutation")
            result.triggered = False
            return result

        logger.info(f"Planner: got {len(proposals)} proposals, starting critique")

        # --- Critique ---
        critique = await self._critique_proposals(
            proposals=proposals,
            parent_code=parent_code,
            parent_metrics=parent_metrics,
            feature_dimensions=feature_dimensions,
            language=language,
        )
        result.critique = critique

        # --- Select the winning plan ---
        # The critique text should end with a "Selected Plan" + "Refined Pseudocode"
        # section.  We combine it with the best raw proposal as the selected plan
        # so the coder LLM has maximum context.
        if critique:
            selected_plan = critique
        else:
            # No critique — just use the first proposal
            selected_plan = proposals[0].text
        result.selected_plan = selected_plan

        # --- Build implementation prompt ---
        result.implementation_prompt = self.build_implementation_prompt(
            selected_plan=selected_plan,
            parent_code=parent_code,
            language=language,
            diff_based=diff_based,
        )

        logger.info("Planner: pipeline complete, implementation prompt ready")
        return result
