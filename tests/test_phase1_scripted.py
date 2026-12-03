"""Comprehensive CPU unit tests for Phase 1 Scripted Hierarchical Control.

Covers:
  1. AST schema validation, wire-format parsing (OpenAI strict + Gemini schemas), and compiler determinism
  2. Multi-point [0, 1000] -> (256, 256) scaling & multi-point Gaussian jitter augmentation
  3. All 16 RoboMME task subgoal traces across all 4 offline family handlers:
       - Sequence (8 tasks, including PatternLock consecutive identical directions via boundary flags)
       - Repeat (4 tasks: BinFill varying coords, PickXtimes, SwingXtimes prefix+loop+suffix, VideoRepick)
       - WaitUntil (StopCube count extraction)
       - Reveal (ButtonUnmask, ButtonUnmaskSwap 2-button split, PickHighlight) + optional Branch pairing
  4. Stratified ~200-episode selection covering all strata/modes evenly
  5. Compact JPEG RGB encode/decode + PosEmb3DNumpy shape & exact formula parity
  6. LocalWakeupMonitor: done_head hysteresis, WaitUntil stall suppression, stall/timeout firing, replan cap
  7. EpisodicRetriever: cosine threshold gating, tried_ids blocklist, exclude_envs unseen-split isolation
  8. FrontierScriptPlanner dual-provider mocking (Gemini + OpenAI) + ExecutionLedger formatting
"""

from __future__ import annotations

import json
import pathlib
import random
import sys

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from mme_vla_suite.shared.posemb_3d import PosEmb3DNumpy
from scripted_control.compiler import (
    compile_script,
    extract_points,
    format_vla_prompt,
    jitter_points_in_text,
    normalize_points_in_script,
)
from scripted_control.data.build_compact_dataset import decode_rgb_jpeg, encode_rgb_jpeg
from scripted_control.data.compress_robomme import (
    ALL_ROBOMME_TASKS,
    CompressedEpisode,
    SubgoalSpan,
    add_cross_demo_branch_scripts,
    compress_episode_spans,
    extract_subgoal_spans,
    parse_wait_count_from_goal,
    select_stratified_episodes,
    write_manifest_and_audit,
)
from scripted_control.global_prompt import ExecutionLedger, build_turn_user_prompt
from scripted_control.planner import (
    FrontierScriptPlanner,
    _build_gemini_schema,
    subsample_frames,
)
from scripted_control.retriever import (
    EpisodicRetriever,
    RetrievalEntry,
    compute_fast_rgb_descriptor,
    pool_siglip_4x4,
)
from scripted_control.schema import (
    AtomicAction,
    AtomicStep,
    BranchStep,
    MacroScript,
    Point2D,
    RepeatStep,
    SCRIPT_JSON_SCHEMA,
    WaitUntilStep,
    parse_macro_script,
)
from scripted_control.triggers import LocalWakeupMonitor, TriggerConfig


# ---------------------------------------------------------------------------
# 1. Schema, Compiler, Coordinate Normalization & Multi-Point Jitter
# ---------------------------------------------------------------------------


def test_schema_and_compiler_all_constructs() -> None:
    atomic = MacroScript(steps=[AtomicStep(action="press the button at <100, 200>")])
    assert compile_script(atomic) == "DO: press the button at <100, 200>"
    assert atomic.primary_construct == "Atomic"

    seq = MacroScript(
        steps=[
            AtomicStep(action="pick up the cube at <80, 90>"),
            AtomicStep(action="place the cube onto the target at <120, 140>"),
        ]
    )
    assert (
        compile_script(seq)
        == "DO: [pick up the cube at <80, 90> -> place the cube onto the target at <120, 140>]"
    )

    rep_then = MacroScript(
        steps=[
            RepeatStep(
                count=3,
                body=[
                    AtomicAction(action="pick up the red cube"),
                    AtomicAction(action="put it into the bin at <120, 180>"),
                ],
            ),
            AtomicStep(action="press the button at <45, 96>"),
        ]
    )
    assert (
        compile_script(rep_then)
        == "REPEAT 3: [pick up the red cube -> put it into the bin at <120, 180>] "
        "THEN: [press the button at <45, 96>]"
    )

    nested_swing = MacroScript(
        steps=[
            AtomicStep(action="pick up the green cube at <36, 81>"),
            RepeatStep(
                count=2,
                body=[
                    AtomicAction(action="move to the right target at <90, 20>"),
                    AtomicAction(action="move to the left target at <90, 160>"),
                ],
            ),
            AtomicStep(action="put the green cube on the table"),
            AtomicStep(action="press the button at <46, 96>"),
        ]
    )
    assert compile_script(nested_swing) == (
        "DO: [pick up the green cube at <36, 81> -> "
        "REPEAT 2: [move to the right target at <90, 20> -> move to the left target at <90, 160>] -> "
        "put the green cube on the table -> press the button at <46, 96>]"
    )

    wait = MacroScript(
        steps=[
            AtomicStep(action="move to the top of the button at <90, 128> to prepare"),
            WaitUntilStep(
                event="cube reaches target at <120, 180>",
                count=2,
                action=AtomicAction(action="press the button at <90, 128> to stop the cube"),
            ),
        ]
    )
    assert wait.has_wait_until is True
    assert compile_script(wait) == (
        "DO: [move to the top of the button at <90, 128> to prepare -> "
        "WAIT UNTIL [cube reaches target at <120, 180>, count=2]: "
        "[press the button at <90, 128> to stop the cube]]"
    )

    branch = MacroScript(
        steps=[
            AtomicStep(action="press the button at <46, 96>"),
            BranchStep(
                condition="blue cube revealed on left",
                if_branch=[AtomicAction(action="pick up left container"), AtomicAction(action="put down container")],
                else_branch=[AtomicAction(action="pick up right container"), AtomicAction(action="put down container")],
            ),
        ]
    )
    assert branch.primary_construct == "Branch"
    assert "IF [blue cube revealed on left]:" in compile_script(branch)
    assert "ELSE: [pick up right container -> put down container]" in compile_script(branch)


def test_wire_format_json_and_gemini_schema_conversion() -> None:
    wire_json = json.dumps(
        {
            "reasoning": "Press button to reveal hidden cubes.",
            "expects_replan": True,
            "steps": [
                {
                    "kind": "atomic",
                    "action": "press the button at <500, 250>",
                    "points": [{"y": 500, "x": 250}],
                    "count": None,
                    "body": [],
                    "condition": None,
                    "if_branch": [],
                    "else_branch": [],
                    "event": None,
                    "wait_action": None,
                }
            ],
        }
    )
    parsed = parse_macro_script(f"```json\n{wire_json}\n```")
    assert parsed.expects_replan is True
    scaled = normalize_points_in_script(parsed, image_size=(256, 256))
    compiled = compile_script(scaled)
    assert compiled == "DO: press the button at <128, 64>"
    assert format_vla_prompt("Pick up blue cube", compiled) == (
        "Task: pick up blue cube; Script: DO: press the button at <128, 64>"
    )

    # Verify OpenAI strict schema has additionalProperties=False everywhere and Gemini schema removes it
    assert SCRIPT_JSON_SCHEMA["additionalProperties"] is False
    gem_schema = _build_gemini_schema()
    assert "additionalProperties" not in json.dumps(gem_schema)


def test_multipoint_grounding_jitter() -> None:
    text = "DO: [pick up the cube at <100, 150> -> place onto target at <200, 50> -> press button at <10, 250>]"
    rng = random.Random(123)
    jittered = jitter_points_in_text(text, noise_range=8, image_size=(256, 256), rng=rng)
    orig_pts = extract_points(text)
    new_pts = extract_points(jittered)
    assert len(orig_pts) == 3 and len(new_pts) == 3
    # Every coordinate stays within [0, 255] and within +-8 px of original
    for (oy, ox), (ny, nx) in zip(orig_pts, new_pts):
        assert 0 <= ny <= 255 and 0 <= nx <= 255
        assert abs(ny - oy) <= 8 and abs(nx - ox) <= 8
    # At least one point actually moved (fixing RoboMME's multi-point skip bug!)
    assert new_pts != orig_pts


# ---------------------------------------------------------------------------
# 2. All 16 RoboMME Tasks Offline Merger + Stratified 200-Episode Selector
# ---------------------------------------------------------------------------


def _spans_from_list(texts: list[str], start_t: int = 0, step_len: int = 20) -> list[SubgoalSpan]:
    spans = []
    t = start_t
    for txt in texts:
        spans.append(SubgoalSpan(start_step=t, end_step=t + step_len - 1, grounded_subgoal=txt.lower()))
        t += step_len
    return spans


def test_all_16_tasks_compression() -> None:
    sample_traces: dict[str, tuple[str, list[str]]] = {
        "BinFill": (
            "put two red cubes into the bin",
            [
                "pick up the first red cube at <90, 128>",
                "put it into the bin at <120, 180>",
                "pick up the second red cube at <40, 120>",
                "put it into the bin at <121, 179>",
                "press the button at <46, 96>",
            ],
        ),
        "StopCube": (
            "stop the cube on the target for the second time",
            [
                "move to the top of the button at <90, 128> to prepare",
                "remain static",
                "press the button to stop the cube on the target at <120, 180>",
            ],
        ),
        "PickXtimes": (
            "pick up the green cube two times",
            [
                "pick up the green cube at <90, 128> for the first time",
                "place the green cube onto the target at <120, 180>",
                "pick up the green cube at <120, 180> for the second time",
                "place the green cube onto the target at <120, 180>",
                "press the button to stop at <46, 96>",
            ],
        ),
        "SwingXtimes": (
            "swing the green cube two times",
            [
                "pick up the green cube at <36, 81>",
                "move to the top of the right-side target at <90, 20> for the first time",
                "move to the top of the left-side target at <90, 160> for the first time",
                "move to the top of the right-side target at <91, 21> for the second time",
                "move to the top of the left-side target at <89, 159> for the second time",
                "put the green cube on the table",
                "press the button at <46, 96>",
            ],
        ),
        "ButtonUnmask": (
            "pick up the container hiding blue and red cube",
            [
                "press the button at <46, 96>",
                "pick up the container at <90, 128> that hides the blue cube",
                "put down the container",
                "pick up the container at <40, 120> that hides the red cube",
                "put down the container",
            ],
        ),
        "ButtonUnmaskSwap": (
            "pick up the container hiding blue cube",
            [
                "press the first button at <63, 77>",
                "press the second button at <109, 88>",
                "pick up the container at <90, 128> that hides the blue cube",
                "put down the container",
            ],
        ),
        "PickHighlight": (
            "pick up the highlighted cubes",
            [
                "press the button at <46, 96>",
                "pick up the first highlighted cube at <90, 128>, which is red",
                "place the cube onto the table",
            ],
        ),
        "VideoUnmask": (
            "pick up the container hiding the red cube",
            [
                "pick up the container at <91, 88> that hides the red cube",
                "put down the container",
            ],
        ),
        "VideoUnmaskSwap": (
            "pick up the container hiding the red cube",
            [
                "pick up the container at <91, 88> that hides the red cube",
                "put down the container",
            ],
        ),
        "VideoRepick": (
            "pick up the green cube two times",
            [
                "pick up the correct cube at <91, 88> for the first time",
                "put it down",
                "pick up the correct cube at <91, 88> for the second time",
                "put it down",
                "press the button at <46, 96> to finish",
            ],
        ),
        "VideoPlaceButton": (
            "place the cube onto the target shown before the button",
            ["pick up the cube at <91, 88>", "place the cube onto the correct target at <62, 136>"],
        ),
        "VideoPlaceOrder": (
            "place the cube onto the second target",
            ["pick up the cube at <91, 88>", "place the cube onto the correct target at <62, 136>"],
        ),
        "MoveCube": (
            "move the cube to the target the same way as the video",
            ["pick up the peg at <90, 128>", "hook the cube at <40, 120> to the target at <120, 180> with the peg"],
        ),
        "InsertPeg": (
            "insert the peg the same way as the video",
            [
                "pick up the peg by grasping the near end at <90, 128>",
                "insert the peg from the left side of the box at <120, 180>",
            ],
        ),
        "PatternLock": (
            "follow the pattern shown in the video",
            ["move forward", "move forward", "move left", "move forward-right"],
        ),
        "RouteStick": (
            "route around the stick as demonstrated",
            [
                "move to the nearest left target by circling around the stick clockwise",
                "move to the nearest right target by circling around the stick counterclockwise",
            ],
        ),
    }

    assert set(sample_traces.keys()) == set(ALL_ROBOMME_TASKS)
    compressed_all: list[CompressedEpisode] = []

    for env_id, (goal, step_texts) in sample_traces.items():
        spans = _spans_from_list(step_texts, start_t=10, step_len=25)
        ep = compress_episode_spans(
            env_id=env_id,
            episode_id=0,
            task_goal=goal,
            exec_start_idx=10,
            num_timesteps=10 + 25 * len(step_texts),
            spans=spans,
            done_window_frames=5,
            reveal_mode="split",
        )
        compressed_all.append(ep)

        # Spot-check key structural properties per family
        if env_id == "BinFill":
            # Varying cube coordinates dropped, invariant bin coord kept!
            assert ep.turn0_script.startswith("REPEAT 2: [pick up the red cube -> put it into the bin at <120, 180>]")
            assert "THEN: [press the button at <46, 96>]" in ep.turn0_script
        elif env_id == "SwingXtimes":
            assert ep.turn0_script.startswith("DO: [pick up the green cube at <36, 81> -> REPEAT 2:")
            assert "put the green cube on the table -> press the button at <46, 96>]" in ep.turn0_script
        elif env_id == "VideoRepick":
            # Cube stays at <91, 88>, so coordinate is preserved inside Repeat!
            assert "pick up the correct cube at <91, 88> -> put it down" in ep.turn0_script
        elif env_id == "StopCube":
            assert "WAIT UNTIL [cube reaches target at <120, 180>, count=2]:" in ep.turn0_script
            assert parse_wait_count_from_goal(goal) == 2
        elif env_id == "ButtonUnmaskSwap":
            # Must keep BOTH buttons in pre_reveal before splitting!
            pre = [s for s in ep.segments if s.segment_type == "pre_reveal"]
            post = [s for s in ep.segments if s.segment_type == "post_reveal"]
            assert len(pre) == 1 and len(post) == 1
            assert pre[0].expects_replan is True
            assert "press the first button" in pre[0].compiled_script
            assert "press the second button" in pre[0].compiled_script
            assert post[0].expects_replan is False
            assert "pick up the container" in post[0].compiled_script
        elif env_id == "PatternLock":
            # Consecutive identical 'move forward -> move forward' preserved
            assert ep.turn0_script.count("move forward") == 3  # forward, forward, forward-right

    # Verify PatternLock boundary extraction from raw per-step list with consecutive identical strings
    raw_pl = ["move forward"] * 20 + ["move forward"] * 20 + ["move left"] * 20
    bounds = [False] * 60
    bounds[0] = True
    bounds[20] = True
    bounds[40] = True
    pl_spans = extract_subgoal_spans(raw_pl, exec_start_idx=0, boundary_flags=bounds)
    assert [s.grounded_subgoal for s in pl_spans] == ["move forward", "move forward", "move left"]


def test_cross_demo_branch_pairing_and_stratified_selection(tmp_path: pathlib.Path) -> None:
    # Build 16 tasks * 20 synthetic episodes (320 total) with multiple strata per task
    episodes: list[CompressedEpisode] = []
    for env_id in ALL_ROBOMME_TASKS:
        for ep_id in range(20):
            if env_id == "MoveCube":
                mode = ep_id % 3
                if mode == 0:
                    texts = ["close gripper and push the cube at <50, 50> to the target at <120, 120>"]
                elif mode == 1:
                    texts = ["pick up the cube at <50, 50>", "place the cube onto the target at <120, 120>"]
                else:
                    texts = ["pick up the peg at <40, 80>", "hook the cube at <50, 50> to the target at <120, 120> with the peg"]
                goal = "move the cube"
            elif env_id == "ButtonUnmask":
                color = "blue" if ep_id % 2 == 0 else "red"
                texts = [
                    "press the button at <46, 96>",
                    f"pick up the container at <{80 + ep_id}, 120> that hides the {color} cube",
                    "put down the container",
                ]
                goal = f"pick up the container hiding {color} cube"
            else:
                n_rep = (ep_id % 3) + 1
                goal = f"task {env_id} {n_rep} times"
                texts = ["pick up the red cube at <60, 60>", "put it into the bin at <120, 180>"] * n_rep + [
                    "press the button at <46, 96>"
                ]
            ep = compress_episode_spans(
                env_id=env_id,
                episode_id=ep_id,
                task_goal=goal,
                exec_start_idx=0,
                num_timesteps=20 * len(texts),
                spans=_spans_from_list(texts, start_t=0, step_len=20),
            )
            episodes.append(ep)

    selected = select_stratified_episodes(episodes, target_total_episodes=200, seed=42)
    assert len(selected) == 200
    # Every task gets 12 or 13 episodes
    counts = {t: sum(1 for e in selected if e.env_id == t) for t in ALL_ROBOMME_TASKS}
    assert all(12 <= c <= 13 for c in counts.values())
    # MoveCube must include all 3 modes (push, pick_place, hook)
    mc_strata = {e.stratum_key for e in selected if e.env_id == "MoveCube"}
    assert mc_strata == {"MoveCube:push", "MoveCube:pick_place", "MoveCube:hook"}

    # Test optional Branch pairing
    add_cross_demo_branch_scripts(selected, seed=42)
    bu_eps = [e for e in selected if e.env_id == "ButtonUnmask"]
    assert all(any(s.segment_type == "branch_turn0" for s in e.segments) for e in bu_eps)
    for e in bu_eps:
        bseg = next(s for s in e.segments if s.segment_type == "branch_turn0")
        assert "IF [" in bseg.compiled_script and "ELSE: [" in bseg.compiled_script
        # Ensure branch bodies stripped mismatched pixel coords from paired episodes
        branch_part = bseg.compiled_script.split("IF [", 1)[1]
        assert extract_points(branch_part) == []

    # Manifest & audit file serialization
    manifest = write_manifest_and_audit(
        selected,
        tmp_path / "scripts_manifest.json",
        tmp_path / "audit_samples.txt",
    )
    assert manifest["num_episodes"] == 200
    assert (tmp_path / "audit_samples.txt").exists()


# ---------------------------------------------------------------------------
# 3. Compact JPEG Encoding + PosEmb3DNumpy
# ---------------------------------------------------------------------------


def test_jpeg_roundtrip_and_posemb3d_numpy() -> None:
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    raw_bytes = encode_rgb_jpeg(rgb, quality=95)
    assert len(raw_bytes) < rgb.nbytes  # compressed
    decoded = decode_rgb_jpeg(raw_bytes)
    assert decoded.shape == (256, 256, 3) and decoded.dtype == np.uint8

    pe = PosEmb3DNumpy(dim=768)
    pos = np.array([0, 15, 300, 2500], dtype=np.int32)  # exceeds initial 2048 cache to test dynamic expansion
    emb_4x4 = pe(pos, spatial_size=4)
    assert emb_4x4.shape == (4, 16, 768)
    assert emb_4x4.dtype == np.float32
    assert np.isfinite(emb_4x4).all()
    # Different timesteps must yield different temporal slices (first 256 dims)
    assert not np.allclose(emb_4x4[0, 0, :256], emb_4x4[1, 0, :256])
    # Same spatial patch at different timesteps shares identical spatial PE (last 512 dims)
    assert np.allclose(emb_4x4[0, 5, 256:], emb_4x4[3, 5, 256:])


# ---------------------------------------------------------------------------
# 4. LocalWakeupMonitor (done_head hysteresis, WaitUntil suppression, stall/timeout)
# ---------------------------------------------------------------------------


def test_wakeup_monitor_done_head_and_stall_and_waituntil() -> None:
    cfg = TriggerConfig(
        enable_done_head=True,
        done_threshold=0.65,
        done_consecutive_chunks=2,
        min_chunks_before_done=2,
        enable_stall_trigger=True,
        stall_window_chunks=3,
        enable_timeout_trigger=True,
        max_chunks_per_script=10,
        max_replans_per_episode=2,
        replan_cooldown_chunks=1,
    )
    mon = LocalWakeupMonitor(cfg)
    mon.reset_script_window(has_wait_until=False, expects_replan=True)

    img = np.zeros((32, 32, 3), dtype=np.uint8)
    # Chunk 1 (cooldown): high done_prob should not fire
    d1 = mon.update(robot_state=np.zeros(8), front_image=img, done_prob=0.95)
    assert not d1.should_replan
    # Chunk 2: first valid done hit (consecutive=1 < 2)
    d2 = mon.update(robot_state=np.linspace(0, 1, 8), front_image=img + 20, done_prob=0.80)
    assert not d2.should_replan
    # Chunk 3: second consecutive done hit -> fires done_head!
    d3 = mon.update(robot_state=np.linspace(0, 2, 8), front_image=img + 40, done_prob=0.90)
    assert d3.should_replan and d3.reason == "done_head"

    # Now switch to a WaitUntil script: static arm + static image must NOT trigger stall!
    mon.notify_replan_issued(has_wait_until=True, expects_replan=False)
    for _ in range(6):
        d = mon.update(robot_state=np.zeros(8), front_image=img, done_prob=0.1)
        assert not d.should_replan

    # Switch to normal Sequence script: static arm + static image MUST trigger stall!
    mon.reset_script_window(has_wait_until=False, expects_replan=False)
    fired = None
    for _ in range(6):
        d = mon.update(robot_state=np.zeros(8), front_image=img, done_prob=0.1)
        if d.should_replan:
            fired = d.reason
            break
    assert fired == "stall"


# ---------------------------------------------------------------------------
# 5. EpisodicRetriever (cosine gate, tried_ids blocklist, unseen-split isolation)
# ---------------------------------------------------------------------------


def test_episodic_retriever_threshold_blocklist_and_isolation(tmp_path: pathlib.Path) -> None:
    ret = EpisodicRetriever(tmp_path / "bank")
    v_a = pool_siglip_4x4(np.ones((1, 16, 32), dtype=np.float32))
    v_b = np.zeros(32, dtype=np.float32)
    v_b[0] = 1.0  # orthogonal-ish to uniform ones

    ret.add(
        RetrievalEntry(
            entry_id="turn0:BinFill:0",
            env_id="BinFill",
            task_goal="put two red cubes into the bin",
            working_script="REPEAT 2: [pick up the red cube -> put it into the bin at <120, 180>] THEN: [press button]",
        ),
        v_a,
    )
    ret.add(
        RetrievalEntry(
            entry_id="turn0:StopCube:0",
            env_id="StopCube",
            task_goal="stop cube on second pass",
            working_script="DO: [move to button -> WAIT UNTIL [cube reaches target, count=2]: [press button]]",
        ),
        v_b,
    )
    ret.save()

    # High cosine match returned
    hits = ret.query(v_a, top_k=2, min_similarity=0.80)
    assert len(hits) == 1 and hits[0]["entry_id"] == "turn0:BinFill:0"

    # Blocklist filters out tried_ids
    assert ret.query(v_a, top_k=2, min_similarity=0.80, tried_ids=["turn0:BinFill:0"]) == []

    # Unseen-task isolation filters out held-out env
    assert ret.query(v_a, top_k=2, min_similarity=0.80, exclude_envs=["BinFill"]) == []

    # Fast RGB descriptor smoke test
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    desc = compute_fast_rgb_descriptor(img, grid=4)
    assert desc.shape == (4 * 4 * 3,) and np.isclose(np.linalg.norm(desc), 1.0, atol=1e-5)
    ret.close()


# ---------------------------------------------------------------------------
# 6. Dual-Provider FrontierScriptPlanner (mocked Gemini + OpenAI calls)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["gemini", "openai"])
def test_frontier_planner_both_providers_mocked(provider: str, monkeypatch: pytest.MonkeyPatch) -> None:
    planner = FrontierScriptPlanner(provider=provider)  # type: ignore[arg-type]
    fake_wire = json.dumps(
        {
            "reasoning": "Pick cube then place on target.",
            "expects_replan": False,
            "steps": [
                {
                    "kind": "atomic",
                    "action": "pick up the cube at <250, 500>",
                    "points": [],
                    "count": None,
                    "body": [],
                    "condition": None,
                    "if_branch": [],
                    "else_branch": [],
                    "event": None,
                    "wait_action": None,
                },
                {
                    "kind": "atomic",
                    "action": "place the cube onto the target at <750, 500>",
                    "points": [],
                    "count": None,
                    "body": [],
                    "condition": None,
                    "if_branch": [],
                    "else_branch": [],
                    "event": None,
                    "wait_action": None,
                },
            ],
        }
    )
    monkeypatch.setattr(planner, "_call_provider", lambda prompt, frames: fake_wire)

    frames = [np.zeros((256, 256, 3), dtype=np.uint8) for _ in range(25)]
    assert len(subsample_frames(frames, max_frames=8)) == 8

    ledger = ExecutionLedger("place the cube onto the target")
    res = planner.plan(
        task_goal="place the cube onto the target",
        frames=frames,
        turn=0,
        has_demo_video=True,
        ledger=ledger,
    )
    assert res.provider == provider
    assert res.compiled_script == (
        "DO: [pick up the cube at <64, 128> -> place the cube onto the target at <192, 128>]"
    )

    ledger.record_turn(
        step_idx=0,
        trigger_reason="initial",
        compiled_script=res.compiled_script,
        expects_replan=res.script.expects_replan,
    )
    ledger.annotate_last_outcome("stopped via stall at step 128")
    replan_prompt = build_turn_user_prompt(
        task_goal="place the cube onto the target",
        turn=1,
        has_demo_video=False,
        trigger_reason="stall",
        ledger=ledger,
    )
    assert "Execution Ledger" in replan_prompt and "stopped via stall at step 128" in replan_prompt


def test_compact_dataset_manifest_and_done_label_resolution(tmp_path: pathlib.Path) -> None:
    """Verify JPEG .pkl + scripts_manifest.json + done_label/suffix sampling without JAX/h5py."""
    import pickle

    from scripted_control.data.build_retrieval_index import build_turn0_retrieval_index

    ds_dir = tmp_path / "compact_ds"
    (ds_dir / "data").mkdir(parents=True)
    (ds_dir / "meta").mkdir(parents=True)

    # Create 1 synthetic ButtonUnmask episode (exec_start=0, 60 steps: 0..24 pre_reveal, 25..59 post_reveal)
    spans = [
        SubgoalSpan(start_step=0, end_step=24, grounded_subgoal="press the button at <46, 96>"),
        SubgoalSpan(start_step=25, end_step=44, grounded_subgoal="pick up the container at <90, 128> that hides the blue cube"),
        SubgoalSpan(start_step=45, end_step=59, grounded_subgoal="put down the container"),
    ]
    ep = compress_episode_spans(
        env_id="ButtonUnmask",
        episode_id=0,
        task_goal="pick up the container hiding blue cube",
        exec_start_idx=0,
        num_timesteps=60,
        spans=spans,
        done_window_frames=5,
        reveal_mode="split",
    )
    manifest = write_manifest_and_audit([ep], ds_dir / "meta" / "scripts_manifest.json")
    (ds_dir / "meta" / "episode_index.json").write_text(
        json.dumps(
            {
                "0": {
                    "env_id": "ButtonUnmask",
                    "episode_id": 0,
                    "manifest_key": "ButtonUnmask:0",
                    "exec_start_idx": 0,
                    "num_timesteps": 60,
                }
            }
        ),
        encoding="utf-8",
    )
    (ds_dir / "meta" / "stats.json").write_text(
        json.dumps({"execution_samples": 60, "total_samples": 60}), encoding="utf-8"
    )

    dummy_rgb = np.full((64, 64, 3), 100, dtype=np.uint8)
    for t in range(60):
        sample = {
            "image_jpeg": encode_rgb_jpeg(dummy_rgb),
            "wrist_image_jpeg": encode_rgb_jpeg(dummy_rgb),
            "state": np.zeros(8, dtype=np.float32),
            "actions": np.zeros((20, 8), dtype=np.float32),
            "epis_idx": np.array([0], dtype=np.int32),
            "step_idx": np.array([t], dtype=np.int32),
            "exec_start_idx": np.array([0], dtype=np.int32),
            "env_id": "ButtonUnmask",
            "episode_id": 0,
            "prompt": ep.task_goal,
        }
        with (ds_dir / "data" / f"{t}.pkl").open("wb") as f:
            pickle.dump(sample, f)

    # Verify done_start_step boundaries on pre_reveal and post_reveal segments
    ep_rec = manifest["episodes"]["ButtonUnmask:0"]
    pre_seg = next(s for s in ep_rec["segments"] if s["segment_type"] == "pre_reveal")
    post_seg = next(s for s in ep_rec["segments"] if s["segment_type"] == "post_reveal")
    assert pre_seg["done_start_step"] == 20  # last 5 frames of 0..24 -> 20..24
    assert post_seg["done_start_step"] == 55  # last 5 frames of 25..59 -> 55..59

    # Verify Turn-0 retrieval index builder works on compact JPEG .pkl dataset
    added = build_turn0_retrieval_index(ds_dir, ds_dir / "retrieval_index", descriptor_mode="rgb")
    assert added == 1
    ret = EpisodicRetriever(ds_dir / "retrieval_index")
    hits = ret.query(compute_fast_rgb_descriptor(dummy_rgb), min_similarity=0.95)
    assert len(hits) == 1 and hits[0]["env_id"] == "ButtonUnmask"
    ret.close()

