"""Scripted Hierarchical Control shared modules (System 2 planner, AST compiler, triggers, data tools).

Kept free of heavy JAX/PyTorch imports at module top-level so it can be imported cleanly
from both the `uv` JAX training/serving environment and the `robomme` ManiSkill eval environment.
"""

from scripted_control.compiler import (
    compile_script,
    extract_points,
    format_vla_prompt,
    jitter_points_in_text,
    normalize_points_in_script,
    normalize_points_in_text,
)
from scripted_control.schema import (
    AtomicAction,
    AtomicStep,
    BranchStep,
    MacroScript,
    Point2D,
    RepeatStep,
    SCRIPT_JSON_SCHEMA,
    StepNode,
    WaitUntilStep,
    parse_macro_script,
)

__all__ = [
    "AtomicAction",
    "AtomicStep",
    "BranchStep",
    "MacroScript",
    "Point2D",
    "RepeatStep",
    "SCRIPT_JSON_SCHEMA",
    "StepNode",
    "WaitUntilStep",
    "compile_script",
    "extract_points",
    "format_vla_prompt",
    "jitter_points_in_text",
    "normalize_points_in_script",
    "normalize_points_in_text",
    "parse_macro_script",
]
