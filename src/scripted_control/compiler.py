"""Deterministic AST -> canonical semantic pseudo-code compiler and coordinate utilities.

Both offline dataset compression (`data/compress_robomme.py`) and online System 2
(`planner.py`) MUST pass through `compile_script()` so System 1 sees 100% consistent
syntax, casing, spacing, and coordinate formatting across training and inference.

Canonical Grammar:
  - Single Atomic:      `do: <action>`
  - Sequence:           `do: [<step_1> -> <step_2> -> ...]`
  - Repeat (standalone):`repeat <N>: [<body>]`
  - Repeat + suffix:    `repeat <N>: [<body>] then: [<end_step_1> -> ...]`
  - Nested Repeat:      `do: [<prefix> -> repeat <N>: [<body>] -> <suffix>]`
  - Branch:             `if [<cue>]: [<branch_A>] else: [<branch_B>]`
  - WaitUntil:          `wait until [<event>, count=<N>]: [<action>]`

Note on casing: RoboMME's existing dataset lowercases all prompts and subgoals
(`task_goal.lower()`, `grounded_subgoal.lower()`). `compile_script()` supports
`lowercase=True` (default) or uppercase keywords so training and eval stay strictly aligned.
"""

from __future__ import annotations

import copy
import random
import re
from typing import Callable

from scripted_control.schema import (
    AtomicAction,
    AtomicStep,
    BranchStep,
    MacroScript,
    Point2D,
    RepeatStep,
    StepNode,
    WaitUntilStep,
)

# Matches RoboMME's grounded point notation: `<y, x>` (with flexible internal spacing).
POINT_PATTERN = re.compile(r"<\s*(\d+)\s*,\s*(\d+)\s*>")


def _clean_text(text: str, lowercase: bool = True) -> str:
    cleaned = " ".join(str(text).strip().replace("_", " ").replace("\n", " ").split())
    # Canonicalize `<y,x>` spacing to `<y, x>`
    cleaned = POINT_PATTERN.sub(lambda m: f"<{int(m.group(1))}, {int(m.group(2))}>", cleaned)
    return cleaned.lower() if lowercase else cleaned


def _render_atomic(action: str, points: list[Point2D], lowercase: bool = True) -> str:
    text = _clean_text(action, lowercase=lowercase)
    # If coordinates were supplied in `points` but omitted from `action`, append them cleanly.
    if points and not POINT_PATTERN.search(text):
        coords = ", ".join(f"<{p.y}, {p.x}>" for p in points)
        text = f"{text} at {coords}"
    return text


def _render_action_list(actions: list[AtomicAction], lowercase: bool = True) -> str:
    return " -> ".join(_render_atomic(a.action, a.points, lowercase=lowercase) for a in actions)


def _render_step(step: StepNode, lowercase: bool = True, uppercase_keywords: bool = True) -> str:
    kw_repeat = "REPEAT" if uppercase_keywords else "repeat"
    kw_if = "IF" if uppercase_keywords else "if"
    kw_else = "ELSE" if uppercase_keywords else "else"
    kw_wait = "WAIT UNTIL" if uppercase_keywords else "wait until"

    if isinstance(step, AtomicStep):
        return _render_atomic(step.action, step.points, lowercase=lowercase)
    if isinstance(step, RepeatStep):
        body_str = _render_action_list(step.body, lowercase=lowercase)
        return f"{kw_repeat} {step.count}: [{body_str}]"
    if isinstance(step, BranchStep):
        cond = _clean_text(step.condition, lowercase=lowercase)
        a_str = _render_action_list(step.if_branch, lowercase=lowercase)
        b_str = _render_action_list(step.else_branch, lowercase=lowercase)
        return f"{kw_if} [{cond}]: [{a_str}] {kw_else}: [{b_str}]"
    if isinstance(step, WaitUntilStep):
        ev = _clean_text(step.event, lowercase=lowercase)
        act = _render_atomic(step.action.action, step.action.points, lowercase=lowercase)
        return f"{kw_wait} [{ev}, count={step.count}]: [{act}]"
    raise TypeError(f"Unsupported StepNode: {type(step)}")


def compile_script(
    script: MacroScript,
    *,
    lowercase_body: bool = True,
    uppercase_keywords: bool = True,
) -> str:
    """Deterministically compile a MacroScript AST into canonical pseudo-code."""
    kw_do = "DO" if uppercase_keywords else "do"
    kw_then = "THEN" if uppercase_keywords else "then"

    steps = script.steps
    if len(steps) == 1:
        only = steps[0]
        if isinstance(only, AtomicStep):
            return f"{kw_do}: {_render_step(only, lowercase=lowercase_body, uppercase_keywords=uppercase_keywords)}"
        # Standalone Repeat / Branch / WaitUntil renders directly without extra DO wrapper.
        return _render_step(only, lowercase=lowercase_body, uppercase_keywords=uppercase_keywords)

    # Canonical `REPEAT <N>: [<body>] THEN: [<end_steps>]` form when Repeat starts the script.
    if isinstance(steps[0], RepeatStep) and all(isinstance(s, AtomicStep) for s in steps[1:]):
        rep_str = _render_step(steps[0], lowercase=lowercase_body, uppercase_keywords=uppercase_keywords)
        tail_str = " -> ".join(
            _render_step(s, lowercase=lowercase_body, uppercase_keywords=uppercase_keywords) for s in steps[1:]
        )
        return f"{rep_str} {kw_then}: [{tail_str}]"

    # General Sequence (may contain nested Repeat / Branch / WaitUntil steps, e.g., SwingXtimes or StopCube).
    rendered = [
        _render_step(s, lowercase=lowercase_body, uppercase_keywords=uppercase_keywords)
        for s in steps
    ]
    return f"{kw_do}: [{' -> '.join(rendered)}]"


def format_vla_prompt(task_goal: str, compiled_script: str) -> str:
    """Canonical System 1 prompt string used identically in SFT training and online eval.

    Paired with `PaligemmaTokenizer.tokenize(prompt, state=None)` in `mme_vla_suite`,
    which encodes the text directly into `tokenized_prompt` while `FrameSamp+Modul`
    remains active.
    """
    clean_goal = _clean_text(task_goal, lowercase=True)
    clean_script = " ".join(compiled_script.strip().split())
    return f"Task: {clean_goal}; Script: {clean_script}"


# ---------------------------------------------------------------------------
# Coordinate extraction, [0, 1000] -> image_size scaling, and SFT jitter
# ---------------------------------------------------------------------------


def extract_points(text: str) -> list[tuple[int, int]]:
    """Extract all `(y, x)` point tuples from `<y, x>` markers in text."""
    return [(int(m.group(1)), int(m.group(2))) for m in POINT_PATTERN.finditer(text)]


def _scale_point(
    y: int,
    x: int,
    image_size: tuple[int, int] = (256, 256),
    source_scale: int = 1000,
) -> tuple[int, int]:
    """Convert normalized [0, 1000] `(y, x)` to image pixel coordinates `(y, x)`."""
    h, w = image_size
    new_y = max(0, min(h - 1, int(round(y * h / source_scale))))
    new_x = max(0, min(w - 1, int(round(x * w / source_scale))))
    return new_y, new_x


def normalize_points_in_text(
    text: str,
    image_size: tuple[int, int] = (256, 256),
    source_scale: int = 1000,
) -> str:
    """Scale every `<y, x>` point in a string from `[0, source_scale]` to `image_size`."""

    def _repl(match: re.Match[str]) -> str:
        ny, nx = _scale_point(int(match.group(1)), int(match.group(2)), image_size, source_scale)
        return f"<{ny}, {nx}>"

    return POINT_PATTERN.sub(_repl, text)


def normalize_points_in_script(
    script: MacroScript,
    image_size: tuple[int, int] = (256, 256),
    source_scale: int = 1000,
) -> MacroScript:
    """Return a copy of `script` with all inline and structured coordinates scaled to `image_size`."""
    out = copy.deepcopy(script)

    def _scale_pts(pts: list[Point2D]) -> list[Point2D]:
        scaled = []
        for p in pts:
            ny, nx = _scale_point(p.y, p.x, image_size, source_scale)
            scaled.append(Point2D(y=ny, x=nx))
        return scaled

    def _scale_atomic_action(act: AtomicAction) -> None:
        act.action = normalize_points_in_text(act.action, image_size, source_scale)
        act.points = _scale_pts(act.points)

    for step in out.steps:
        if isinstance(step, AtomicStep):
            step.action = normalize_points_in_text(step.action, image_size, source_scale)
            step.points = _scale_pts(step.points)
        elif isinstance(step, RepeatStep):
            for act in step.body:
                _scale_atomic_action(act)
        elif isinstance(step, BranchStep):
            step.condition = normalize_points_in_text(step.condition, image_size, source_scale)
            for act in step.if_branch:
                _scale_atomic_action(act)
            for act in step.else_branch:
                _scale_atomic_action(act)
        elif isinstance(step, WaitUntilStep):
            step.event = normalize_points_in_text(step.event, image_size, source_scale)
            _scale_atomic_action(step.action)
    return out


def _truncated_gaussian_int(max_val: int, rng: random.Random) -> int:
    std = max_val / 2.5
    val = rng.gauss(0.0, std)
    val = max(-max_val, min(max_val, val))
    return int(round(val))


def jitter_points_in_text(
    text: str,
    *,
    noise_range: int = 8,
    image_size: tuple[int, int] = (256, 256),
    rng: random.Random | None = None,
    noise_fn: Callable[[int], int] | None = None,
) -> str:
    """Apply independent truncated Gaussian jitter to EVERY `<y, x>` coordinate in `text`.

    Fixes RoboMME's original `add_grounding_augmentation()` which skipped augmentation
    whenever `len(matches) > 1` (common in multi-step macro-scripts).
    """
    if not text or noise_range <= 0:
        return text

    gen = rng if rng is not None else random
    h, w = image_size

    def _sample() -> int:
        if noise_fn is not None:
            return noise_fn(noise_range)
        return _truncated_gaussian_int(noise_range, gen)  # type: ignore[arg-type]

    def _repl(match: re.Match[str]) -> str:
        y = int(match.group(1))
        x = int(match.group(2))
        ny = max(0, min(h - 1, y + _sample()))
        nx = max(0, min(w - 1, x + _sample()))
        return f"<{ny}, {nx}>"

    return POINT_PATTERN.sub(_repl, text)
