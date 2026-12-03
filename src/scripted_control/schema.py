"""Typed bounded-depth AST schema for compiled semantic robot scripts.

Designed for 100% compatibility with BOTH:
  - Gemini (`google-genai`) structured JSON `response_schema`
  - OpenAI Structured Outputs (`strict: true` JSON Schema)

A MacroScript consists of a top-level ordered list of StepNodes (`Sequence` when len > 1,
`Atomic` when len == 1). Each StepNode has a tagged `kind` in:
  {"atomic", "repeat", "branch", "wait_until"}
Bounding recursion to 2 levels (MacroScript -> StepNode -> AtomicAction) covers all 16
RoboMME tasks (including prefix + Repeat + suffix like SwingXtimes, WaitUntil in StopCube,
and reveal splits/branches in ButtonUnmask/PickHighlight) while avoiding recursive JSON
Schema rejections in Gemini and OpenAI APIs.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Literal, Union

try:
    from pydantic import BaseModel, ConfigDict, Field

    HAS_PYDANTIC = True
except ImportError:  # pragma: no cover - local CPU fallback when pydantic is not installed
    HAS_PYDANTIC = False
    BaseModel = object  # type: ignore[misc,assignment]


# ---------------------------------------------------------------------------
# Pure-Python canonical dataclasses (always available, zero third-party deps)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Point2D:
    """2D image coordinate as (y, x).

    System 2 outputs coordinates normalized in [0, 1000]; before compiling for
    System 1, they are scaled to pixel space (e.g., [0, 255] for 256x256 RGB).
    """

    y: int
    x: int

    def __post_init__(self) -> None:
        self.y = int(round(self.y))
        self.x = int(round(self.x))
        if self.y < 0 or self.x < 0:
            raise ValueError(f"Point2D coordinates must be non-negative, got ({self.y}, {self.x})")

    def to_dict(self) -> dict[str, int]:
        return {"y": self.y, "x": self.x}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Point2D":
        return cls(y=int(data["y"]), x=int(data["x"]))


@dataclasses.dataclass
class AtomicAction:
    """Single visually grounded manipulation step."""

    action: str
    points: list[Point2D] = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        self.action = " ".join(str(self.action).strip().split())
        if not self.action:
            raise ValueError("AtomicAction.action must be non-empty")
        self.points = [p if isinstance(p, Point2D) else Point2D.from_dict(p) for p in self.points]

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "points": [p.to_dict() for p in self.points]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AtomicAction":
        return cls(
            action=data["action"],
            points=[Point2D.from_dict(p) for p in data.get("points", [])],
        )


@dataclasses.dataclass
class AtomicStep:
    """A single atomic step inside a MacroScript sequence."""

    action: str
    points: list[Point2D] = dataclasses.field(default_factory=list)
    kind: Literal["atomic"] = "atomic"

    def __post_init__(self) -> None:
        self.action = " ".join(str(self.action).strip().split())
        if not self.action:
            raise ValueError("AtomicStep.action must be non-empty")
        self.points = [p if isinstance(p, Point2D) else Point2D.from_dict(p) for p in self.points]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "atomic",
            "action": self.action,
            "points": [p.to_dict() for p in self.points],
        }


@dataclasses.dataclass
class RepeatStep:
    """Bounded loop repeating a sequence of atomic steps `count` times."""

    count: int
    body: list[AtomicAction]
    kind: Literal["repeat"] = "repeat"

    def __post_init__(self) -> None:
        self.count = int(self.count)
        if self.count < 1:
            raise ValueError(f"RepeatStep.count must be >= 1, got {self.count}")
        self.body = [b if isinstance(b, AtomicAction) else AtomicAction.from_dict(b) for b in self.body]
        if not self.body:
            raise ValueError("RepeatStep.body must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "repeat",
            "count": self.count,
            "body": [b.to_dict() for b in self.body],
        }


@dataclasses.dataclass
class BranchStep:
    """Conditional visual branching executed locally by System 1."""

    condition: str
    if_branch: list[AtomicAction]
    else_branch: list[AtomicAction]
    kind: Literal["branch"] = "branch"

    def __post_init__(self) -> None:
        self.condition = " ".join(str(self.condition).strip().split())
        if not self.condition:
            raise ValueError("BranchStep.condition must be non-empty")
        self.if_branch = [a if isinstance(a, AtomicAction) else AtomicAction.from_dict(a) for a in self.if_branch]
        self.else_branch = [a if isinstance(a, AtomicAction) else AtomicAction.from_dict(a) for a in self.else_branch]
        if not self.if_branch or not self.else_branch:
            raise ValueError("BranchStep requires non-empty if_branch and else_branch")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "branch",
            "condition": self.condition,
            "if_branch": [a.to_dict() for a in self.if_branch],
            "else_branch": [a.to_dict() for a in self.else_branch],
        }


@dataclasses.dataclass
class WaitUntilStep:
    """Hold/wait until a visual event occurs `count` times, then execute `action`."""

    event: str
    count: int
    action: AtomicAction
    kind: Literal["wait_until"] = "wait_until"

    def __post_init__(self) -> None:
        self.event = " ".join(str(self.event).strip().split())
        if not self.event:
            raise ValueError("WaitUntilStep.event must be non-empty")
        self.count = int(self.count)
        if self.count < 1:
            raise ValueError(f"WaitUntilStep.count must be >= 1, got {self.count}")
        if not isinstance(self.action, AtomicAction):
            self.action = AtomicAction.from_dict(self.action)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "wait_until",
            "event": self.event,
            "count": self.count,
            "action": self.action.to_dict(),
        }


StepNode = Union[AtomicStep, RepeatStep, BranchStep, WaitUntilStep]


@dataclasses.dataclass
class MacroScript:
    """Top-level structured script returned by System 2 or produced by offline compression.

    - `steps`: ordered sequence of StepNodes (1 AtomicStep -> Atomic; >1 -> Sequence).
    - `expects_replan`: True when the script intentionally ends at an information-gathering
      checkpoint (e.g., pressing a reveal button) and System 2 should be woken once done_head fires.
    - `reasoning`: optional concise visual reasoning trace (not passed to System 1).
    """

    steps: list[StepNode]
    expects_replan: bool = False
    reasoning: str = ""

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("MacroScript.steps must be non-empty")
        parsed_steps: list[StepNode] = []
        for s in self.steps:
            if isinstance(s, (AtomicStep, RepeatStep, BranchStep, WaitUntilStep)):
                parsed_steps.append(s)
            elif isinstance(s, dict):
                parsed_steps.append(_parse_step_dict(s))
            else:
                raise TypeError(f"Unsupported step type: {type(s)}")
        self.steps = parsed_steps
        self.expects_replan = bool(self.expects_replan)
        self.reasoning = str(self.reasoning or "").strip()

    @property
    def has_wait_until(self) -> bool:
        return any(isinstance(s, WaitUntilStep) for s in self.steps)

    @property
    def primary_construct(self) -> str:
        if any(isinstance(s, BranchStep) for s in self.steps):
            return "Branch"
        if any(isinstance(s, WaitUntilStep) for s in self.steps):
            return "WaitUntil"
        if any(isinstance(s, RepeatStep) for s in self.steps):
            return "Repeat"
        if len(self.steps) == 1 and isinstance(self.steps[0], AtomicStep):
            return "Atomic"
        return "Sequence"

    def to_dict(self) -> dict[str, Any]:
        return {
            "reasoning": self.reasoning,
            "expects_replan": self.expects_replan,
            "steps": [s.to_dict() for s in self.steps],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MacroScript":
        return cls(
            reasoning=data.get("reasoning", ""),
            expects_replan=bool(data.get("expects_replan", False)),
            steps=[_parse_step_dict(s) for s in data["steps"]],
        )

    @classmethod
    def from_json(cls, raw_json: str) -> "MacroScript":
        return cls.from_dict(json.loads(raw_json))


def _parse_step_dict(data: dict[str, Any]) -> StepNode:
    """Parse either a tagged union dict or a flat wire-format dict into a StepNode."""
    kind = str(data.get("kind", "")).strip().lower()
    if kind == "atomic":
        return AtomicStep(
            action=data["action"],
            points=[Point2D.from_dict(p) for p in (data.get("points") or [])],
        )
    if kind == "repeat":
        return RepeatStep(
            count=int(data["count"]),
            body=[AtomicAction.from_dict(b) for b in (data.get("body") or [])],
        )
    if kind == "branch":
        return BranchStep(
            condition=data["condition"],
            if_branch=[AtomicAction.from_dict(a) for a in (data.get("if_branch") or [])],
            else_branch=[AtomicAction.from_dict(a) for a in (data.get("else_branch") or [])],
        )
    if kind == "wait_until":
        raw_action = data.get("wait_action") or data.get("action")
        if isinstance(raw_action, str):
            raw_action = {
                "action": raw_action,
                "points": data.get("points") or [],
            }
        if not isinstance(raw_action, dict):
            raise ValueError(f"WaitUntil step requires an action object, got: {raw_action!r}")
        return WaitUntilStep(
            event=data["event"],
            count=int(data.get("count", 1)),
            action=AtomicAction.from_dict(raw_action),
        )
    raise ValueError(f"Unknown step kind: {kind!r}")


def parse_macro_script(payload: Union[str, dict[str, Any], MacroScript]) -> MacroScript:
    """Parse a MacroScript from a JSON string, wire dict, or existing MacroScript.

    Also strips markdown ```json ... ``` fences if a model emits them despite JSON mode.
    """
    if isinstance(payload, MacroScript):
        return payload
    if isinstance(payload, dict):
        return MacroScript.from_dict(payload)
    if isinstance(payload, str):
        text = payload.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        return MacroScript.from_json(text)
    raise TypeError(f"Cannot parse MacroScript from {type(payload)}")


# ---------------------------------------------------------------------------
# Flat strict JSON Schema compatible with BOTH OpenAI strict mode & Gemini
# ---------------------------------------------------------------------------
# Why flat StepWireObject instead of anyOf/discriminator?
# OpenAI strict mode rejects `discriminator`, requires every key in `required`,
# and Gemini `response_schema` can fail on nested `$defs` unions. A flat typed
# wire object with nullable unused fields passes BOTH APIs reliably 100% of the time.

_POINT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "y": {"type": "integer", "description": "Vertical coordinate normalized to 0-1000 (top=0, bottom=1000)."},
        "x": {"type": "integer", "description": "Horizontal coordinate normalized to 0-1000 (left=0, right=1000)."},
    },
    "required": ["y", "x"],
    "additionalProperties": False,
}

_ATOMIC_ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "description": "Concise, visually grounded manipulation command (include 'at <y, x>' if grounded).",
        },
        "points": {
            "type": "array",
            "items": _POINT_SCHEMA,
            "description": "Optional list of [y, x] coordinates (0-1000) referenced in this action.",
        },
    },
    "required": ["action", "points"],
    "additionalProperties": False,
}

_STEP_WIRE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "kind": {
            "type": "string",
            "enum": ["atomic", "repeat", "branch", "wait_until"],
            "description": "Construct type for this step.",
        },
        "action": {
            "type": ["string", "null"],
            "description": "For kind='atomic': the grounded action string. Null for other kinds.",
        },
        "points": {
            "type": "array",
            "items": _POINT_SCHEMA,
            "description": "For kind='atomic': optional 0-1000 coordinates. Empty list for other kinds.",
        },
        "count": {
            "type": ["integer", "null"],
            "description": "For kind='repeat' or 'wait_until': positive repetition/event count N. Null otherwise.",
        },
        "body": {
            "type": "array",
            "items": _ATOMIC_ACTION_SCHEMA,
            "description": "For kind='repeat': ordered atomic actions in the loop body. Empty list otherwise.",
        },
        "condition": {
            "type": ["string", "null"],
            "description": "For kind='branch': visual cue condition evaluated after execution. Null otherwise.",
        },
        "if_branch": {
            "type": "array",
            "items": _ATOMIC_ACTION_SCHEMA,
            "description": "For kind='branch': atomic steps when condition holds. Empty list otherwise.",
        },
        "else_branch": {
            "type": "array",
            "items": _ATOMIC_ACTION_SCHEMA,
            "description": "For kind='branch': atomic steps when condition does not hold. Empty list otherwise.",
        },
        "event": {
            "type": ["string", "null"],
            "description": "For kind='wait_until': visual event to wait for. Null otherwise.",
        },
        "wait_action": {
            "anyOf": [_ATOMIC_ACTION_SCHEMA, {"type": "null"}],
            "description": "For kind='wait_until': atomic action to trigger once event occurs count times. Null otherwise.",
        },
    },
    "required": [
        "kind",
        "action",
        "points",
        "count",
        "body",
        "condition",
        "if_branch",
        "else_branch",
        "event",
        "wait_action",
    ],
    "additionalProperties": False,
}

SCRIPT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "description": "Brief visual analysis of the scene/demo and plan before emitting steps.",
        },
        "expects_replan": {
            "type": "boolean",
            "description": (
                "Set true ONLY if this script intentionally stops after an information-gathering action "
                "(e.g., pressing a button that reveals hidden targets) so the planner can inspect the reveal; "
                "set false if this script should complete the entire task."
            ),
        },
        "steps": {
            "type": "array",
            "items": _STEP_WIRE_SCHEMA,
            "description": "Ordered sequence of 1 or more script steps to execute.",
        },
    },
    "required": ["reasoning", "expects_replan", "steps"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Optional Pydantic v2 wire models (used directly by google-genai & openai SDKs)
# ---------------------------------------------------------------------------

if HAS_PYDANTIC:

    class Point2DModel(BaseModel):
        model_config = ConfigDict(extra="forbid")
        y: int = Field(..., ge=0, le=1000)
        x: int = Field(..., ge=0, le=1000)

    class AtomicActionModel(BaseModel):
        model_config = ConfigDict(extra="forbid")
        action: str
        points: list[Point2DModel] = Field(default_factory=list)

    class StepWireModel(BaseModel):
        model_config = ConfigDict(extra="forbid")
        kind: Literal["atomic", "repeat", "branch", "wait_until"]
        action: str | None = None
        points: list[Point2DModel] = Field(default_factory=list)
        count: int | None = None
        body: list[AtomicActionModel] = Field(default_factory=list)
        condition: str | None = None
        if_branch: list[AtomicActionModel] = Field(default_factory=list)
        else_branch: list[AtomicActionModel] = Field(default_factory=list)
        event: str | None = None
        wait_action: AtomicActionModel | None = None

    class MacroScriptWireModel(BaseModel):
        model_config = ConfigDict(extra="forbid")
        reasoning: str = ""
        expects_replan: bool = False
        steps: list[StepWireModel] = Field(..., min_length=1)

        def to_macro_script(self) -> MacroScript:
            return MacroScript.from_dict(self.model_dump())

else:  # pragma: no cover
    Point2DModel = None  # type: ignore[assignment]
    AtomicActionModel = None  # type: ignore[assignment]
    StepWireModel = None  # type: ignore[assignment]
    MacroScriptWireModel = None  # type: ignore[assignment]
