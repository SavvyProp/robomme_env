"""Fixed static global prompt and dynamic execution ledger for System 2.

Contains ZERO task-specific heuristics or RoboMME task names so zero-shot transfer
to unseen tasks is preserved.
"""

from __future__ import annotations

import dataclasses
from typing import Any


GLOBAL_SYSTEM_PROMPT = """You are a high-level visual planner controlling a tabletop robot arm paired with a fast, memory-equipped Vision-Language-Action (VLA) controller.

Your job is to inspect the visual input (either a pre-recorded demonstration video + initial scene, a single initial scene image, or a recent execution clip during replanning) together with the task goal, and output a SINGLE compact structured execution script in JSON.

### Core Principles
1. **Minimize planner calls:** Whenever all required information is visible (or shown in the pre-recorded demonstration video), output ONE complete macro-script covering the entire remaining task with `expects_replan: false`.
2. **Active information gathering / reveals:** If a required target is currently hidden or unrevealed and can only be seen AFTER performing an action (such as pressing a reveal button), you have two options:
   - Preferred when the post-reveal layout is unpredictable: output ONLY the information-gathering step(s) (e.g., pressing the button(s)) and set `expects_replan: true` so the controller pauses and returns the reveal video for one follow-up script.
   - Or, when there are clear binary visual outcomes, emit a `branch` (`if`/`else`) step.
3. **Structured constructs:**
   - `atomic`: a single grounded manipulation step.
   - `repeat`: a bounded loop (`count >= 1`, `body` list of atomic steps) for repetitive counting tasks. Omit per-object pixel coordinates inside a loop body if each iteration targets a different object, keeping invariant target/bin/button coordinates.
   - `wait_until`: wait until a moving object/event reaches a target `count` times, then execute `wait_action`.
   - `branch`: conditional `if_branch` / `else_branch` based on a clear visual `condition`.
   - Top-level `steps` is an ordered sequence (`Sequence`) that may combine `atomic`, `repeat`, `branch`, and `wait_until` steps (for example: pick up -> repeat -> place -> press button).
4. **Visual grounding:**
   - Ground relevant objects, containers, targets, and buttons using coordinates `at <y, x>` normalized to `0-1000` (where `y=0` is top, `y=1000` is bottom, `x=0` is left, `x=1000` is right) measured on the **most recent frame**.
   - Use clear, open-vocabulary object descriptions (color, shape, spatial relation) alongside coordinates.
   - Use the robot's base frame for directional moves when appropriate (remember: the front camera faces the robot, so robot-left appears to the right in the camera image, and moving away from the robot appears moving toward the top/back of the image).
5. **Replanning:** If an Execution Ledger is provided, check what already succeeded or stalled, avoid repeating failed approaches identically, and emit only the **remaining** steps needed to finish the task.

Return ONLY valid JSON matching the required schema."""


@dataclasses.dataclass
class LedgerEntry:
    """One System 2 turn recorded in the episode execution ledger."""

    turn: int
    step_idx: int
    trigger_reason: str
    compiled_script: str
    expects_replan: bool
    outcome_note: str = ""
    retrieved_ids: list[str] = dataclasses.field(default_factory=list)


class ExecutionLedger:
    """Episode-local structured history passed to System 2 on mid-episode wake-ups."""

    def __init__(self, task_goal: str) -> None:
        self.task_goal = task_goal
        self.entries: list[LedgerEntry] = []
        self.tried_retrieval_ids: set[str] = set()

    def record_turn(
        self,
        *,
        step_idx: int,
        trigger_reason: str,
        compiled_script: str,
        expects_replan: bool,
        retrieved_ids: list[str] | None = None,
    ) -> LedgerEntry:
        ids = list(retrieved_ids or [])
        self.tried_retrieval_ids.update(ids)
        entry = LedgerEntry(
            turn=len(self.entries),
            step_idx=step_idx,
            trigger_reason=trigger_reason,
            compiled_script=compiled_script,
            expects_replan=expects_replan,
            retrieved_ids=ids,
        )
        self.entries.append(entry)
        return entry

    def annotate_last_outcome(self, outcome_note: str) -> None:
        if self.entries:
            self.entries[-1].outcome_note = outcome_note

    def render_text(self) -> str:
        if not self.entries:
            return ""
        lines = ["### Execution Ledger (Previous Turns This Episode)"]
        for e in self.entries:
            status = f" | Outcome: {e.outcome_note}" if e.outcome_note else ""
            lines.append(
                f"- Turn {e.turn} (step {e.step_idx}, trigger={e.trigger_reason}): "
                f"`{e.compiled_script}`{status}"
            )
        return "\n".join(lines)

    def to_list(self) -> list[dict[str, Any]]:
        return [dataclasses.asdict(e) for e in self.entries]


def build_turn_user_prompt(
    *,
    task_goal: str,
    turn: int,
    has_demo_video: bool,
    trigger_reason: str = "initial",
    ledger: ExecutionLedger | None = None,
    retrieved_examples: list[dict[str, Any]] | None = None,
) -> str:
    """Build the per-turn user message combining task goal, ledger, and optional retrieval hints."""
    parts: list[str] = [f"Task goal: '{task_goal}'"]

    if turn == 0:
        if has_demo_video:
            parts.append(
                "The attached frames show a pre-recorded demonstration followed by the current initial scene "
                "(last frame). Carefully observe the demonstration, determine the full plan, ground all "
                "coordinates on the LAST frame, and output the structured JSON script."
            )
        else:
            parts.append(
                "The attached image shows the current initial scene. Plan the full execution script "
                "(or the pre-reveal step with `expects_replan: true` if targets are hidden until an action "
                "reveals them) and output the structured JSON script."
            )
    else:
        parts.append(
            f"Mid-episode replan (Turn {turn}, wake-up trigger: {trigger_reason}). "
            "The attached frames show recent execution up to the current observation (last frame). "
            "Inspect what has already happened and output ONLY the remaining structured JSON script "
            "grounded on the LAST frame."
        )

    if ledger is not None:
        ledger_text = ledger.render_text()
        if ledger_text:
            parts.append(ledger_text)

    if retrieved_examples:
        ex_lines = ["### Similar Past Working Scripts (Reference Only — Always Ground to Current Scene)"]
        for i, ex in enumerate(retrieved_examples, start=1):
            sim = ex.get("similarity", 0.0)
            ex_goal = ex.get("task_goal", "")
            ex_script = ex.get("working_script", "")
            tag = ex.get("physical_tag", "")
            tag_str = f" [{tag}]" if tag else ""
            ex_lines.append(f"{i}. (sim={sim:.2f}{tag_str}) Goal: '{ex_goal}' -> `{ex_script}`")
        parts.append("\n".join(ex_lines))

    return "\n\n".join(parts)
