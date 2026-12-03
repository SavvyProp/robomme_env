"""Offline 4-family subgoal compressor and stratified subset selector for RoboMME.

Compresses raw RoboMME per-timestep `grounded_subgoal` traces into canonical MacroScript
ASTs compiled through `scripted_control.compiler.compile_script()` and writes a lightweight
`scripts_manifest.json` sidecar + human-readable audit report.

Four Structural Family Handlers:
  1. Sequence (8 tasks): VideoUnmask, VideoUnmaskSwap, VideoPlaceButton, VideoPlaceOrder,
     MoveCube, InsertPeg, PatternLock, RouteStick
  2. Repeat   (4 tasks): BinFill, PickXtimes, SwingXtimes, VideoRepick
  3. WaitUntil(1 task):  StopCube
  4. Reveal   (3 tasks): ButtonUnmask, ButtonUnmaskSwap, PickHighlight
     - `reveal_mode="split"` (default, pairs with System 1 `done_head`): splits after the
       last pre-reveal button press into Segment 0 (`expects_replan=True`, `done=1` at reveal)
       and Segment 1 (post-reveal full `Sequence`, `expects_replan=False`).
     - `reveal_mode="branch"`: additionally pairs cross-demo trajectories sharing a pre-reveal
       prefix into balanced 50/50 `IF [...] ELSE [...]` Turn-0 scripts.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import os
import pathlib
import random
import re
from typing import Any, Literal

from scripted_control.compiler import POINT_PATTERN, compile_script, extract_points
from scripted_control.schema import (
    AtomicAction,
    AtomicStep,
    BranchStep,
    MacroScript,
    RepeatStep,
    StepNode,
    WaitUntilStep,
)

# Canonical RoboMME task family groupings (offline dataset relabeler ONLY)
SEQUENCE_TASKS: frozenset[str] = frozenset(
    {
        "VideoUnmask",
        "VideoUnmaskSwap",
        "VideoPlaceButton",
        "VideoPlaceOrder",
        "MoveCube",
        "InsertPeg",
        "PatternLock",
        "RouteStick",
    }
)
REPEAT_TASKS: frozenset[str] = frozenset({"BinFill", "PickXtimes", "SwingXtimes", "VideoRepick"})
WAIT_UNTIL_TASKS: frozenset[str] = frozenset({"StopCube"})
REVEAL_TASKS: frozenset[str] = frozenset({"ButtonUnmask", "ButtonUnmaskSwap", "PickHighlight"})

ALL_ROBOMME_TASKS: tuple[str, ...] = (
    "BinFill",
    "StopCube",
    "PickXtimes",
    "SwingXtimes",
    "ButtonUnmask",
    "VideoUnmask",
    "VideoUnmaskSwap",
    "ButtonUnmaskSwap",
    "PickHighlight",
    "VideoRepick",
    "VideoPlaceButton",
    "VideoPlaceOrder",
    "MoveCube",
    "InsertPeg",
    "PatternLock",
    "RouteStick",
)

RevealMode = Literal["split", "branch"]

_ORDINAL_TRAILING_RE = re.compile(
    r"\s+for\s+the\s+(?:first|second|third|fourth|fifth|sixth|seventh|eighth|\d+(?:st|nd|rd|th))\s+time\b",
    re.IGNORECASE,
)
_ORDINAL_INLINE_RE = re.compile(
    r"\b(?:the\s+)?(?:first|second|third|fourth|fifth|sixth|seventh|eighth|\d+(?:st|nd|rd|th))\s+",
    re.IGNORECASE,
)
_AT_POINT_RE = re.compile(r"\s*at\s*<\s*\d+\s*,\s*\d+\s*>", re.IGNORECASE)

_WORD_TO_COUNT: dict[str, int] = {
    "once": 1,
    "one": 1,
    "first": 1,
    "1st": 1,
    "twice": 2,
    "two": 2,
    "second": 2,
    "2nd": 2,
    "thrice": 3,
    "three": 3,
    "third": 3,
    "3rd": 3,
    "four": 4,
    "fourth": 4,
    "4th": 4,
    "five": 5,
    "fifth": 5,
    "5th": 5,
    "six": 6,
    "sixth": 6,
    "6th": 6,
}


@dataclasses.dataclass
class SubgoalSpan:
    """One contiguous atomic subgoal span within an episode."""

    start_step: int
    end_step: int  # inclusive
    grounded_subgoal: str
    simple_subgoal: str = ""


@dataclasses.dataclass
class ScriptSegment:
    """One supervised script segment stored inside `scripts_manifest.json`."""

    start_step: int
    end_step: int  # inclusive
    compiled_script: str
    segment_type: str  # "turn0", "pre_reveal", "post_reveal", "suffix", "branch_turn0"
    expects_replan: bool
    primary_construct: str
    done_start_step: int  # steps in [done_start_step, end_step] get done_label=1.0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class CompressedEpisode:
    """Manifest record for one RoboMME episode."""

    env_id: str
    episode_id: int
    task_goal: str
    exec_start_idx: int
    num_timesteps: int
    primary_construct: str
    turn0_script: str
    stratum_key: str
    segments: list[ScriptSegment]
    raw_spans: list[SubgoalSpan] = dataclasses.field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "env_id": self.env_id,
            "episode_id": self.episode_id,
            "task_goal": self.task_goal,
            "exec_start_idx": self.exec_start_idx,
            "num_timesteps": self.num_timesteps,
            "primary_construct": self.primary_construct,
            "turn0_script": self.turn0_script,
            "stratum_key": self.stratum_key,
            "segments": [s.to_dict() for s in self.segments],
        }


# ---------------------------------------------------------------------------
# Span extraction from raw per-step annotations
# ---------------------------------------------------------------------------


def _is_sentinel_subgoal(text: str) -> bool:
    low = text.strip().lower()
    return (not low) or ("complete" in low) or ("finished" in low) or ("is done" in low)


def extract_subgoal_spans(
    grounded_subgoals: list[str],
    *,
    exec_start_idx: int = 0,
    simple_subgoals: list[str] | None = None,
    boundary_flags: list[bool] | None = None,
) -> list[SubgoalSpan]:
    """Collapse per-step subgoals from `exec_start_idx` onward into contiguous spans.

    Respects `is_subgoal_boundary` flags when present (critical for PatternLock, where two
    consecutive segments may share the same direction string like 'move forward').
    """
    n = len(grounded_subgoals)
    if exec_start_idx >= n:
        return []

    spans: list[SubgoalSpan] = []
    cur_start: int | None = None
    cur_grounded: str | None = None
    cur_simple: str = ""

    for t in range(exec_start_idx, n):
        raw_g = " ".join(str(grounded_subgoals[t]).strip().split()).lower()
        raw_s = (
            " ".join(str(simple_subgoals[t]).strip().split()).lower()
            if simple_subgoals is not None
            else ""
        )

        # Sentinel completion frames belong to the end of the preceding active span.
        if _is_sentinel_subgoal(raw_g):
            if cur_start is not None:
                continue
            else:
                continue

        is_boundary = bool(boundary_flags[t]) if boundary_flags is not None else False
        # Avoid treating a single noisy duplicate boundary within 2 frames as a brand new span
        # unless the subgoal text itself changed.
        text_changed = (cur_grounded is not None) and (raw_g != cur_grounded)
        valid_same_text_boundary = (
            is_boundary
            and cur_start is not None
            and (t - cur_start) >= 5
        )

        if cur_grounded is None:
            cur_start = t
            cur_grounded = raw_g
            cur_simple = raw_s
        elif text_changed or valid_same_text_boundary:
            spans.append(
                SubgoalSpan(
                    start_step=cur_start,  # type: ignore[arg-type]
                    end_step=t - 1,
                    grounded_subgoal=cur_grounded,
                    simple_subgoal=cur_simple,
                )
            )
            cur_start = t
            cur_grounded = raw_g
            cur_simple = raw_s

    if cur_start is not None and cur_grounded is not None:
        spans.append(
            SubgoalSpan(
                start_step=cur_start,
                end_step=n - 1,
                grounded_subgoal=cur_grounded,
                simple_subgoal=cur_simple,
            )
        )
    return spans


# ---------------------------------------------------------------------------
# Normalization helpers for Repeat / WaitUntil / Reveal
# ---------------------------------------------------------------------------


def strip_ordinals(text: str) -> str:
    """Strip ordinal iteration markers ('first/second/...', 'for the Nth time')."""
    out = _ORDINAL_TRAILING_RE.sub("", text)
    out = _ORDINAL_INLINE_RE.sub("the ", out)
    # Clean duplicated articles like 'the the'
    out = re.sub(r"\bthe\s+the\b", "the", out, flags=re.IGNORECASE)
    return " ".join(out.split()).strip()


def _skeleton_without_coords(text: str) -> str:
    """Canonical pattern ignoring ordinals and `<y, x>` coords for tandem-repeat matching."""
    no_ord = strip_ordinals(text)
    no_pts = _AT_POINT_RE.sub("", no_ord)
    no_pts = POINT_PATTERN.sub("", no_pts)
    return " ".join(no_pts.split()).lower()


def _points_are_invariant(point_lists: list[list[tuple[int, int]]], tol_px: float = 14.0) -> bool:
    """Return True if every iteration has the same number of points within `tol_px`."""
    if not point_lists or not point_lists[0]:
        return False
    k = len(point_lists[0])
    if any(len(pl) != k for pl in point_lists):
        return False
    ref = point_lists[0]
    for pl in point_lists[1:]:
        for (y0, x0), (y1, x1) in zip(ref, pl):
            if math.hypot(y1 - y0, x1 - x0) > tol_px:
                return False
    return True


def _merge_repeat_slot_text(slot_texts: list[str]) -> str:
    """Merge texts for one slot across `N` loop iterations, preserving invariant `<y, x>` only."""
    cleaned = [strip_ordinals(t) for t in slot_texts]
    pts = [extract_points(t) for t in cleaned]
    if _points_are_invariant(pts):
        return cleaned[0]
    # Coordinates vary across loop iterations (e.g., distinct cubes in BinFill, moved cube in PickXtimes)
    stripped = _AT_POINT_RE.sub("", cleaned[0])
    stripped = POINT_PATTERN.sub("", stripped)
    return " ".join(stripped.split()).strip()


def fold_tandem_repeats(spans: list[SubgoalSpan]) -> list[StepNode]:
    """Generically fold contiguous repeated blocks (len 1..3, repeats >= 2) into RepeatStep.

    Handles BinFill, PickXtimes, SwingXtimes (prefix + Repeat + suffix), and VideoRepick
    without hardcoding per-task string templates.
    """
    if not spans:
        return []

    skeletons = [_skeleton_without_coords(s.grounded_subgoal) for s in spans]
    n = len(spans)

    # Search for the highest-coverage tandem repeat block (period L in 1..3, reps >= 2).
    best: tuple[int, int, int, int] | None = None  # (covered_len, start, period, reps)
    for start in range(n):
        for period in (2, 1, 3):
            if start + 2 * period > n:
                continue
            block = skeletons[start : start + period]
            reps = 1
            while start + (reps + 1) * period <= n:
                nxt = skeletons[start + reps * period : start + (reps + 1) * period]
                if nxt == block:
                    reps += 1
                else:
                    break
            if reps >= 2:
                covered = reps * period
                cand = (covered, -start, period, reps)
                if best is None or cand[0] > best[0]:
                    best = (covered, start, period, reps)

    if best is None:
        return [AtomicStep(action=strip_ordinals(s.grounded_subgoal)) for s in spans]

    _, start, period, reps = best
    end = start + reps * period

    steps: list[StepNode] = []
    # Prefix before loop (e.g. SwingXtimes: 'pick up the green cube at <y, x>')
    for s in spans[:start]:
        steps.append(AtomicStep(action=strip_ordinals(s.grounded_subgoal)))

    # Loop body
    body_actions: list[AtomicAction] = []
    for offset in range(period):
        slot_texts = [spans[start + r * period + offset].grounded_subgoal for r in range(reps)]
        merged = _merge_repeat_slot_text(slot_texts)
        body_actions.append(AtomicAction(action=merged))
    steps.append(RepeatStep(count=reps, body=body_actions))

    # Suffix after loop (e.g. 'put cube on table -> press the button at <y, x>')
    for s in spans[end:]:
        steps.append(AtomicStep(action=strip_ordinals(s.grounded_subgoal)))

    return steps


def parse_wait_count_from_goal(task_goal: str) -> int:
    """Extract target event pass count N from task_goal (used by StopCube)."""
    low = task_goal.lower()
    # Explicit patterns like "2nd time", "third time", "3 times", "for the second time"
    for pat in (
        r"\b(first|second|third|fourth|fifth|sixth|\d+(?:st|nd|rd|th))\s+time\b",
        r"\b(one|two|three|four|five|six|\d+)\s+times?\b",
        r"\b(once|twice|thrice)\b",
    ):
        m = re.search(pat, low)
        if m:
            tok = m.group(1)
            if tok in _WORD_TO_COUNT:
                return _WORD_TO_COUNT[tok]
            digits = re.match(r"(\d+)", tok)
            if digits:
                return max(1, int(digits.group(1)))
    # Fallback standalone digit in goal
    m_num = re.search(r"\b([1-9])\b", low)
    if m_num:
        return int(m_num.group(1))
    return 1


def fold_wait_until(spans: list[SubgoalSpan], task_goal: str) -> list[StepNode]:
    """Fold `remain static -> press button...` into WaitUntilStep inside a Sequence."""
    count = parse_wait_count_from_goal(task_goal)
    steps: list[StepNode] = []
    i = 0
    button_pts_hint: list[tuple[int, int]] = []

    while i < len(spans):
        text = spans[i].grounded_subgoal
        if "button" in text and extract_points(text):
            button_pts_hint = extract_points(text)

        if "remain static" in text or "wait" in text:
            if i + 1 < len(spans):
                act_text = spans[i + 1].grounded_subgoal
                target_pts = extract_points(act_text)
                if target_pts:
                    ty, tx = target_pts[-1]
                    event_str = f"cube reaches target at <{ty}, {tx}>"
                else:
                    event_str = "cube reaches target"
                if button_pts_hint:
                    by, bx = button_pts_hint[0]
                    action_str = f"press the button at <{by}, {bx}> to stop the cube"
                else:
                    action_str = act_text
                steps.append(
                    WaitUntilStep(
                        event=event_str,
                        count=count,
                        action=AtomicAction(action=action_str),
                    )
                )
                i += 2
                continue
        steps.append(AtomicStep(action=text))
        i += 1

    return steps


def find_reveal_split_index(spans: list[SubgoalSpan]) -> int | None:
    """Return index of the first post-reveal span (right after the LAST button press)."""
    last_btn_idx = -1
    for i, s in enumerate(spans):
        low = s.grounded_subgoal.lower()
        if "press" in low and "button" in low:
            last_btn_idx = i
    if last_btn_idx < 0 or last_btn_idx + 1 >= len(spans):
        return None
    return last_btn_idx + 1


# ---------------------------------------------------------------------------
# Episode-level compression across all 4 families
# ---------------------------------------------------------------------------


def _make_segment(
    *,
    start_step: int,
    end_step: int,
    script: MacroScript,
    segment_type: str,
    done_window_frames: int,
) -> ScriptSegment:
    compiled = compile_script(script)
    done_start = max(start_step, end_step - max(1, done_window_frames) + 1)
    return ScriptSegment(
        start_step=start_step,
        end_step=end_step,
        compiled_script=compiled,
        segment_type=segment_type,
        expects_replan=script.expects_replan,
        primary_construct=script.primary_construct,
        done_start_step=done_start,
    )


def _compute_stratum_key(env_id: str, task_goal: str, turn0_script: str, spans: list[SubgoalSpan]) -> str:
    """Compute a coarse structural/mode signature for stratified ~200-episode selection."""
    low_goal = task_goal.lower()
    if env_id == "MoveCube":
        joined = " ".join(s.grounded_subgoal for s in spans)
        if "hook" in joined:
            return "MoveCube:hook"
        if "push" in joined:
            return "MoveCube:push"
        return "MoveCube:pick_place"
    if env_id == "InsertPeg":
        joined = " ".join(s.grounded_subgoal for s in spans)
        end_side = "near" if "near" in joined else "far"
        ins_side = "left" if "left" in joined else "right"
        return f"InsertPeg:{end_side}_{ins_side}"
    if env_id in REPEAT_TASKS:
        m = re.search(r"REPEAT\s+(\d+)", turn0_script)
        cnt = m.group(1) if m else str(len(spans))
        color = next((c for c in ("red", "blue", "green") if c in low_goal), "any")
        return f"{env_id}:N{cnt}_{color}"
    if env_id == "StopCube":
        return f"StopCube:N{parse_wait_count_from_goal(task_goal)}"
    if env_id in REVEAL_TASKS:
        split_idx = find_reveal_split_index(spans)
        post_len = len(spans) - split_idx if split_idx is not None else len(spans)
        return f"{env_id}:post{post_len}"
    return f"{env_id}:len{len(spans)}"


def compress_episode_spans(
    *,
    env_id: str,
    episode_id: int,
    task_goal: str,
    exec_start_idx: int,
    num_timesteps: int,
    spans: list[SubgoalSpan],
    done_window_frames: int = 5,
    reveal_mode: RevealMode = "split",
) -> CompressedEpisode:
    """Compress one episode's subgoal spans into Turn-0 + suffix segments using its family handler."""
    if not spans:
        fallback = MacroScript(steps=[AtomicStep(action=task_goal.lower())], expects_replan=False)
        seg = _make_segment(
            start_step=exec_start_idx,
            end_step=max(exec_start_idx, num_timesteps - 1),
            script=fallback,
            segment_type="turn0",
            done_window_frames=done_window_frames,
        )
        return CompressedEpisode(
            env_id=env_id,
            episode_id=episode_id,
            task_goal=task_goal.lower(),
            exec_start_idx=exec_start_idx,
            num_timesteps=num_timesteps,
            primary_construct="Atomic",
            turn0_script=seg.compiled_script,
            stratum_key=f"{env_id}:empty",
            segments=[seg],
            raw_spans=[],
        )

    ep_end = spans[-1].end_step
    segments: list[ScriptSegment] = []

    if env_id in REVEAL_TASKS and reveal_mode == "split":
        split_idx = find_reveal_split_index(spans)
        if split_idx is not None:
            pre_spans = spans[:split_idx]
            post_spans = spans[split_idx:]

            pre_script = MacroScript(
                steps=[AtomicStep(action=s.grounded_subgoal) for s in pre_spans],
                expects_replan=True,
            )
            pre_seg = _make_segment(
                start_step=pre_spans[0].start_step,
                end_step=pre_spans[-1].end_step,
                script=pre_script,
                segment_type="pre_reveal",
                done_window_frames=done_window_frames,
            )
            segments.append(pre_seg)

            # Intermediate pre-reveal suffix if there are 2 buttons (ButtonUnmaskSwap)
            for k in range(1, len(pre_spans)):
                suf = MacroScript(
                    steps=[AtomicStep(action=s.grounded_subgoal) for s in pre_spans[k:]],
                    expects_replan=True,
                )
                segments.append(
                    _make_segment(
                        start_step=pre_spans[k].start_step,
                        end_step=pre_spans[-1].end_step,
                        script=suf,
                        segment_type="suffix",
                        done_window_frames=done_window_frames,
                    )
                )

            post_script = MacroScript(
                steps=[AtomicStep(action=s.grounded_subgoal) for s in post_spans],
                expects_replan=False,
            )
            segments.append(
                _make_segment(
                    start_step=post_spans[0].start_step,
                    end_step=ep_end,
                    script=post_script,
                    segment_type="post_reveal",
                    done_window_frames=done_window_frames,
                )
            )
            for k in range(1, len(post_spans)):
                suf = MacroScript(
                    steps=[AtomicStep(action=s.grounded_subgoal) for s in post_spans[k:]],
                    expects_replan=False,
                )
                segments.append(
                    _make_segment(
                        start_step=post_spans[k].start_step,
                        end_step=ep_end,
                        script=suf,
                        segment_type="suffix",
                        done_window_frames=done_window_frames,
                    )
                )

            turn0_seg = pre_seg
        else:
            # Rare fallback if no button span found
            full = MacroScript(
                steps=[AtomicStep(action=s.grounded_subgoal) for s in spans],
                expects_replan=False,
            )
            turn0_seg = _make_segment(
                start_step=spans[0].start_step,
                end_step=ep_end,
                script=full,
                segment_type="turn0",
                done_window_frames=done_window_frames,
            )
            segments.append(turn0_seg)

    elif env_id in REPEAT_TASKS:
        turn0_ast = MacroScript(steps=fold_tandem_repeats(spans), expects_replan=False)
        turn0_seg = _make_segment(
            start_step=spans[0].start_step,
            end_step=ep_end,
            script=turn0_ast,
            segment_type="turn0",
            done_window_frames=done_window_frames,
        )
        segments.append(turn0_seg)
        for k in range(1, len(spans)):
            suf_ast = MacroScript(steps=fold_tandem_repeats(spans[k:]), expects_replan=False)
            segments.append(
                _make_segment(
                    start_step=spans[k].start_step,
                    end_step=ep_end,
                    script=suf_ast,
                    segment_type="suffix",
                    done_window_frames=done_window_frames,
                )
            )

    elif env_id in WAIT_UNTIL_TASKS:
        turn0_ast = MacroScript(steps=fold_wait_until(spans, task_goal), expects_replan=False)
        turn0_seg = _make_segment(
            start_step=spans[0].start_step,
            end_step=ep_end,
            script=turn0_ast,
            segment_type="turn0",
            done_window_frames=done_window_frames,
        )
        segments.append(turn0_seg)
        for k in range(1, len(spans)):
            suf_ast = MacroScript(steps=fold_wait_until(spans[k:], task_goal), expects_replan=False)
            segments.append(
                _make_segment(
                    start_step=spans[k].start_step,
                    end_step=ep_end,
                    script=suf_ast,
                    segment_type="suffix",
                    done_window_frames=done_window_frames,
                )
            )

    else:
        # Sequence family (plus fallback for any unseen task name)
        turn0_ast = MacroScript(
            steps=[AtomicStep(action=s.grounded_subgoal) for s in spans],
            expects_replan=False,
        )
        turn0_seg = _make_segment(
            start_step=spans[0].start_step,
            end_step=ep_end,
            script=turn0_ast,
            segment_type="turn0",
            done_window_frames=done_window_frames,
        )
        segments.append(turn0_seg)
        for k in range(1, len(spans)):
            suf_ast = MacroScript(
                steps=[AtomicStep(action=s.grounded_subgoal) for s in spans[k:]],
                expects_replan=False,
            )
            segments.append(
                _make_segment(
                    start_step=spans[k].start_step,
                    end_step=ep_end,
                    script=suf_ast,
                    segment_type="suffix",
                    done_window_frames=done_window_frames,
                )
            )

    stratum = _compute_stratum_key(env_id, task_goal, turn0_seg.compiled_script, spans)
    return CompressedEpisode(
        env_id=env_id,
        episode_id=episode_id,
        task_goal=task_goal.lower(),
        exec_start_idx=exec_start_idx,
        num_timesteps=num_timesteps,
        primary_construct=turn0_seg.primary_construct,
        turn0_script=turn0_seg.compiled_script,
        stratum_key=stratum,
        segments=segments,
        raw_spans=spans,
    )


def add_cross_demo_branch_scripts(
    episodes: list[CompressedEpisode],
    *,
    done_window_frames: int = 5,
    seed: int = 42,
) -> None:
    """Optionally attach 50/50 balanced `Branch` Turn-0 segments for reveal-task episodes.

    Drops scene-specific pixel `<y, x>` coords inside the conditional branches so an
    untriggered ELSE branch from a paired demo never injects invalid pixel coordinates.
    """
    rng = random.Random(seed)
    by_env: dict[str, list[CompressedEpisode]] = collections.defaultdict(list)
    for ep in episodes:
        if ep.env_id in REVEAL_TASKS:
            by_env[ep.env_id].append(ep)

    for env_id, eps in by_env.items():
        if len(eps) < 2:
            continue
        for i, ep in enumerate(eps):
            split_idx = find_reveal_split_index(ep.raw_spans)
            if split_idx is None:
                continue
            pre_spans = ep.raw_spans[:split_idx]
            post_spans = ep.raw_spans[split_idx:]
            post_sig = _skeleton_without_coords(" | ".join(s.grounded_subgoal for s in post_spans))

            # Pick a partner episode with a different post-reveal semantic outcome if available.
            partners = [
                other
                for j, other in enumerate(eps)
                if j != i
                and find_reveal_split_index(other.raw_spans) is not None
                and _skeleton_without_coords(
                    " | ".join(s.grounded_subgoal for s in other.raw_spans[find_reveal_split_index(other.raw_spans) :])  # type: ignore[misc]
                )
                != post_sig
            ]
            if not partners:
                partners = [other for j, other in enumerate(eps) if j != i and find_reveal_split_index(other.raw_spans) is not None]
            if not partners:
                continue
            partner = rng.choice(partners)
            p_split = find_reveal_split_index(partner.raw_spans)
            assert p_split is not None
            alt_post_spans = partner.raw_spans[p_split:]

            def _semantic_actions(sp_list: list[SubgoalSpan]) -> list[AtomicAction]:
                return [AtomicAction(action=_skeleton_without_coords(s.grounded_subgoal)) for s in sp_list]

            true_actions = _semantic_actions(post_spans)
            alt_actions = _semantic_actions(alt_post_spans)

            true_cue = f"reveal matches {true_actions[0].action}"
            alt_cue = f"reveal matches {alt_actions[0].action}"

            # 50/50 branch order randomization to prevent shortcutting to IF branch
            if rng.random() < 0.5:
                branch = BranchStep(condition=true_cue, if_branch=true_actions, else_branch=alt_actions)
            else:
                branch = BranchStep(condition=alt_cue, if_branch=alt_actions, else_branch=true_actions)

            steps: list[StepNode] = [AtomicStep(action=s.grounded_subgoal) for s in pre_spans]
            steps.append(branch)
            branch_ast = MacroScript(steps=steps, expects_replan=False)
            ep.segments.append(
                _make_segment(
                    start_step=ep.raw_spans[0].start_step,
                    end_step=ep.raw_spans[-1].end_step,
                    script=branch_ast,
                    segment_type="branch_turn0",
                    done_window_frames=done_window_frames,
                )
            )


# ---------------------------------------------------------------------------
# Stratified ~200-episode subset selection (Option A)
# ---------------------------------------------------------------------------


def select_stratified_episodes(
    episodes: list[CompressedEpisode],
    *,
    target_total_episodes: int | None = 200,
    seed: int = 42,
) -> list[CompressedEpisode]:
    """Select a diverse, stratified subset across all tasks (round-robin over strata per task)."""
    if target_total_episodes is None or target_total_episodes >= len(episodes):
        return list(episodes)

    rng = random.Random(seed)
    by_env: dict[str, list[CompressedEpisode]] = collections.defaultdict(list)
    for ep in episodes:
        by_env[ep.env_id].append(ep)

    env_names = sorted(by_env.keys())
    num_envs = len(env_names)
    base_quota = target_total_episodes // num_envs
    remainder = target_total_episodes % num_envs

    selected: list[CompressedEpisode] = []
    for idx, env_id in enumerate(env_names):
        quota = base_quota + (1 if idx < remainder else 0)
        env_eps = by_env[env_id]
        if quota >= len(env_eps):
            selected.extend(sorted(env_eps, key=lambda e: e.episode_id))
            continue

        # Group by stratum_key and round-robin pick so every sub-mode / count N is represented
        by_stratum: dict[str, list[CompressedEpisode]] = collections.defaultdict(list)
        for ep in env_eps:
            by_stratum[ep.stratum_key].append(ep)
        for key in by_stratum:
            rng.shuffle(by_stratum[key])

        stratum_keys = sorted(by_stratum.keys())
        picked: list[CompressedEpisode] = []
        while len(picked) < quota:
            made_progress = False
            for key in stratum_keys:
                if by_stratum[key] and len(picked) < quota:
                    picked.append(by_stratum[key].pop())
                    made_progress = True
            if not made_progress:
                break
        picked.sort(key=lambda e: e.episode_id)
        selected.extend(picked)

    return selected


# ---------------------------------------------------------------------------
# HDF5 reader & manifest/audit writers
# ---------------------------------------------------------------------------


def _decode_scalar(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8")
    if hasattr(val, "item"):
        item = val.item()
        return item.decode("utf-8") if isinstance(item, bytes) else str(item)
    return str(val)


def compress_h5_directory(
    raw_data_path: str | pathlib.Path,
    *,
    only_tasks: list[str] | None = None,
    exclude_tasks: list[str] | None = None,
    max_episodes_per_task: int | None = None,
    target_total_episodes: int | None = None,
    done_window_frames: int = 5,
    reveal_mode: RevealMode = "split",
    include_branch_pairing: bool = False,
    seed: int = 42,
) -> list[CompressedEpisode]:
    """Scan all `.h5` files in `raw_data_path` (CPU-only, text annotations only) and compress."""
    import h5py  # Imported lazily so unit tests work without h5py installed

    raw_dir = pathlib.Path(raw_data_path)
    h5_files = sorted(p for p in raw_dir.iterdir() if p.suffix == ".h5")
    if not h5_files:
        raise FileNotFoundError(f"No .h5 files found under {raw_dir}")

    only_set = set(only_tasks) if only_tasks else None
    excl_set = set(exclude_tasks) if exclude_tasks else set()

    all_episodes: list[CompressedEpisode] = []
    for h5_path in h5_files:
        env_id = h5_path.stem.split("_")[-1]
        if only_set is not None and env_id not in only_set:
            continue
        if env_id in excl_set:
            continue

        with h5py.File(h5_path, "r") as f:
            ep_ids = sorted(int(k.split("_")[1]) for k in f.keys() if k.startswith("episode_"))
            if max_episodes_per_task is not None:
                ep_ids = ep_ids[:max_episodes_per_task]

            for ep_id in ep_ids:
                ep_grp = f[f"episode_{ep_id}"]
                raw_goal = ep_grp["setup"]["task_goal"][()]
                task_goal = _decode_scalar(raw_goal[0] if hasattr(raw_goal, "__len__") and not isinstance(raw_goal, (str, bytes)) else raw_goal)
                num_ts = sum(1 for k in ep_grp.keys() if k.startswith("timestep_"))

                exec_start_idx = 0
                while exec_start_idx < num_ts and bool(ep_grp[f"timestep_{exec_start_idx}"]["info"]["is_video_demo"][()]):
                    exec_start_idx += 1

                grounded_list: list[str] = [""] * num_ts
                simple_list: list[str] = [""] * num_ts
                boundary_list: list[bool] = [False] * num_ts

                for t in range(exec_start_idx, num_ts):
                    info = ep_grp[f"timestep_{t}"]["info"]
                    if not bool(info["is_completed"][()]):
                        grounded_list[t] = _decode_scalar(info["grounded_subgoal"][()])
                        simple_list[t] = _decode_scalar(info["simple_subgoal"][()])
                    boundary_list[t] = bool(info["is_subgoal_boundary"][()])

                spans = extract_subgoal_spans(
                    grounded_list,
                    exec_start_idx=exec_start_idx,
                    simple_subgoals=simple_list,
                    boundary_flags=boundary_list,
                )
                compressed = compress_episode_spans(
                    env_id=env_id,
                    episode_id=ep_id,
                    task_goal=task_goal,
                    exec_start_idx=exec_start_idx,
                    num_timesteps=num_ts,
                    spans=spans,
                    done_window_frames=done_window_frames,
                    reveal_mode=reveal_mode,
                )
                all_episodes.append(compressed)

    selected = select_stratified_episodes(
        all_episodes,
        target_total_episodes=target_total_episodes,
        seed=seed,
    )
    if include_branch_pairing or reveal_mode == "branch":
        add_cross_demo_branch_scripts(selected, done_window_frames=done_window_frames, seed=seed)

    return selected


def write_manifest_and_audit(
    episodes: list[CompressedEpisode],
    output_manifest_path: str | pathlib.Path,
    audit_report_path: str | pathlib.Path | None = None,
    *,
    examples_per_task: int = 2,
) -> dict[str, Any]:
    """Serialize `scripts_manifest.json` and a human-readable audit report."""
    out_path = pathlib.Path(output_manifest_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    by_env_counts: dict[str, int] = collections.Counter(ep.env_id for ep in episodes)
    construct_counts: dict[str, int] = collections.Counter(ep.primary_construct for ep in episodes)
    max_char_len = max((len(seg.compiled_script) for ep in episodes for seg in ep.segments), default=0)
    approx_max_tokens = max(
        (len(f"Task: {ep.task_goal}; Script: {seg.compiled_script}".split()) * 2 for ep in episodes for seg in ep.segments),
        default=0,
    )

    manifest: dict[str, Any] = {
        "version": 1,
        "num_episodes": len(episodes),
        "tasks": dict(sorted(by_env_counts.items())),
        "construct_counts": dict(sorted(construct_counts.items())),
        "max_script_chars": max_char_len,
        "approx_max_tokens": approx_max_tokens,
        "episodes": {f"{ep.env_id}:{ep.episode_id}": ep.to_dict() for ep in episodes},
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    if audit_report_path is not None:
        audit_path = pathlib.Path(audit_report_path)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# RoboMME Script Compression Audit ({len(episodes)} episodes)",
            f"Constructs: {dict(sorted(construct_counts.items()))}",
            f"Max script length: {max_char_len} chars (~{approx_max_tokens} tokens upper bound)",
            "",
        ]
        by_env: dict[str, list[CompressedEpisode]] = collections.defaultdict(list)
        for ep in episodes:
            by_env[ep.env_id].append(ep)
        for env_id in sorted(by_env.keys()):
            eps = by_env[env_id]
            strata = collections.Counter(e.stratum_key for e in eps)
            lines.append(f"## {env_id} ({len(eps)} eps | strata={dict(sorted(strata.items()))})")
            for ep in eps[:examples_per_task]:
                lines.append(f"  - ep{ep.episode_id} | goal: {ep.task_goal}")
                for seg in ep.segments:
                    if seg.segment_type in ("turn0", "pre_reveal", "post_reveal", "branch_turn0"):
                        lines.append(
                            f"      [{seg.segment_type} t={seg.start_step}..{seg.end_step} "
                            f"replan={seg.expects_replan} done>={seg.done_start_step}]: {seg.compiled_script}"
                        )
            lines.append("")
        audit_path.write_text("\n".join(lines), encoding="utf-8")

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Compress RoboMME HDF5 subgoals into macro-script manifest.")
    parser.add_argument("--raw-data-path", type=str, required=True, help="Directory containing RoboMME .h5 files")
    parser.add_argument("--output-manifest", type=str, default="data/robomme_scripted_200/meta/scripts_manifest.json")
    parser.add_argument("--audit-report", type=str, default="data/robomme_scripted_200/meta/audit_samples.txt")
    parser.add_argument("--target-total-episodes", type=int, default=200, help="Stratified total episodes (0 = all)")
    parser.add_argument("--only-tasks", type=str, default="", help="Comma-separated task whitelist")
    parser.add_argument("--exclude-tasks", type=str, default="", help="Comma-separated task blocklist")
    parser.add_argument("--done-window-frames", type=int, default=5)
    parser.add_argument("--reveal-mode", choices=["split", "branch"], default="split")
    parser.add_argument("--include-branch-pairing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    target = None if args.target_total_episodes <= 0 else args.target_total_episodes
    episodes = compress_h5_directory(
        args.raw_data_path,
        only_tasks=[t for t in args.only_tasks.split(",") if t] or None,
        exclude_tasks=[t for t in args.exclude_tasks.split(",") if t] or None,
        target_total_episodes=target,
        done_window_frames=args.done_window_frames,
        reveal_mode=args.reveal_mode,
        include_branch_pairing=args.include_branch_pairing,
        seed=args.seed,
    )
    manifest = write_manifest_and_audit(episodes, args.output_manifest, args.audit_report)
    print(
        f"Wrote {manifest['num_episodes']} episodes to {args.output_manifest} "
        f"(constructs={manifest['construct_counts']}, max_chars={manifest['max_script_chars']})"
    )


if __name__ == "__main__":
    main()
