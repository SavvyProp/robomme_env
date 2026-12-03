"""Local completion (`done_head`) + stall/timeout wake-up triggers (no System 1.5 VLM).

Inspired by SeqVLA (arXiv:2509.14138) + Robo-MLT (arXiv:2611.13039) + RoboHarness-Zero
(arXiv:2611.30550):
  1. `done_head` hysteresis trigger: fires when System 1's built-in `done_prob` exceeds
     `done_threshold` for `done_consecutive_chunks` consecutive action chunks (and at least
     `min_chunks_before_done` chunks have elapsed since the script was issued).
  2. Backup stall/timeout trigger: fires if the robot's proprioception AND front image stop
     changing over `stall_window_chunks` chunks (explicitly DISABLED while executing a
     `WAIT UNTIL` script so intentional waiting in StopCube is never flagged as a stall!),
     OR if `max_chunks_without_replan` is exceeded.
"""

from __future__ import annotations

import collections
import dataclasses
from typing import Literal

import numpy as np

TriggerReason = Literal["none", "done_head", "stall", "timeout"]


@dataclasses.dataclass
class TriggerConfig:
    # Built-in done_head trigger settings
    enable_done_head: bool = True
    done_threshold: float = 0.65
    done_consecutive_chunks: int = 2
    min_chunks_before_done: int = 2

    # Backup stall & timeout settings (zero training)
    enable_stall_trigger: bool = True
    stall_window_chunks: int = 4
    stall_joint_delta_eps: float = 0.025  # L2 norm over 7 arm joints
    stall_image_delta_eps: float = 1.5    # mean abs pixel delta in [0, 255]

    enable_timeout_trigger: bool = True
    max_chunks_per_script: int = 35       # 35 * 16 = 560 steps without completion

    # Hard cap on mid-episode System 2 wake-ups to bound cost/looping
    max_replans_per_episode: int = 3
    # Cooldown chunks after a replan before another trigger can fire
    replan_cooldown_chunks: int = 2


@dataclasses.dataclass
class TriggerDecision:
    should_replan: bool
    reason: TriggerReason
    diagnostics: dict[str, float]


class LocalWakeupMonitor:
    """Tracks System 1 execution per action chunk and decides whether to wake System 2."""

    def __init__(self, config: TriggerConfig | None = None) -> None:
        self.config = config or TriggerConfig()
        self.reset_episode()

    def reset_episode(self) -> None:
        self.replans_used = 0
        self.active_has_wait_until = False
        self.active_expects_replan = False
        self.reset_script_window(has_wait_until=False, expects_replan=False)

    def reset_script_window(self, *, has_wait_until: bool, expects_replan: bool) -> None:
        self.active_has_wait_until = has_wait_until
        self.active_expects_replan = expects_replan
        self._chunks_since_script = 0
        self._consecutive_done_hits = 0
        self._recent_states: collections.deque[np.ndarray] = collections.deque(
            maxlen=self.config.stall_window_chunks + 1
        )
        self._recent_images: collections.deque[np.ndarray] = collections.deque(
            maxlen=self.config.stall_window_chunks + 1
        )

    def notify_replan_issued(self, *, has_wait_until: bool, expects_replan: bool) -> None:
        self.replans_used += 1
        self.reset_script_window(has_wait_until=has_wait_until, expects_replan=expects_replan)

    def update(
        self,
        *,
        robot_state: np.ndarray,
        front_image: np.ndarray,
        done_prob: float | None = None,
    ) -> TriggerDecision:
        """Record one completed action chunk and evaluate wake-up triggers."""
        self._chunks_since_script += 1
        self._recent_states.append(np.asarray(robot_state, dtype=np.float32).copy())
        self._recent_images.append(np.asarray(front_image, dtype=np.float32).copy())

        diag: dict[str, float] = {
            "chunks_since_script": float(self._chunks_since_script),
            "replans_used": float(self.replans_used),
            "done_prob": float(done_prob) if done_prob is not None else -1.0,
        }

        if self.replans_used >= self.config.max_replans_per_episode:
            return TriggerDecision(False, "none", diag)

        if self._chunks_since_script <= self.config.replan_cooldown_chunks:
            return TriggerDecision(False, "none", diag)

        # 1) Built-in done_head trigger (hysteresis over consecutive chunks)
        if self.config.enable_done_head and done_prob is not None:
            if (
                self._chunks_since_script >= self.config.min_chunks_before_done
                and done_prob >= self.config.done_threshold
            ):
                self._consecutive_done_hits += 1
            else:
                self._consecutive_done_hits = 0
            diag["consecutive_done_hits"] = float(self._consecutive_done_hits)
            if self._consecutive_done_hits >= self.config.done_consecutive_chunks:
                return TriggerDecision(True, "done_head", diag)

        # 2) Backup stall trigger (explicitly suppressed during WaitUntil!)
        if (
            self.config.enable_stall_trigger
            and not self.active_has_wait_until
            and len(self._recent_states) > self.config.stall_window_chunks
        ):
            # Compare arm joints (first 7 dims) and image pixels across the window
            q_start = self._recent_states[0][:7]
            q_end = self._recent_states[-1][:7]
            joint_disp = float(np.linalg.norm(q_end - q_start))

            # Also guard against small back-and-forth oscillation by checking max pairwise spread
            q_stack = np.stack([s[:7] for s in self._recent_states], axis=0)
            max_spread = float(np.linalg.norm(q_stack.max(axis=0) - q_stack.min(axis=0)))

            img_delta = float(np.mean(np.abs(self._recent_images[-1] - self._recent_images[0])))
            diag["joint_disp"] = joint_disp
            diag["joint_spread"] = max_spread
            diag["img_delta"] = img_delta

            if (
                max_spread < self.config.stall_joint_delta_eps
                and img_delta < self.config.stall_image_delta_eps
            ):
                return TriggerDecision(True, "stall", diag)

        # 3) Backup hard script timeout
        if (
            self.config.enable_timeout_trigger
            and self._chunks_since_script >= self.config.max_chunks_per_script
        ):
            return TriggerDecision(True, "timeout", diag)

        return TriggerDecision(False, "none", diag)
