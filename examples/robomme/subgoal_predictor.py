from typing import Optional, Tuple, Any
from pathlib import Path

import json
import os
import shutil
import sys

# Ensure `<repo_root>/src` is importable when running in the standalone `robomme` eval env
_REPO_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from env_runner import EnvRunner
from utils import EpisodeState, SUBGOAL_TYPES, TASK_WITH_VIDEO_DEMO

from subgoal_prediction.gemini.api import GeminiModel
from subgoal_prediction.gemini.prompts import (
    DEMO_TEXT_QUERY,
    IMAGE_TEXT_QUERY,
    VIDEO_TEXT_QUERY,
)

from subgoal_prediction.qwenvl.api import Qwen3VLModel
from subgoal_prediction.qwenvl.api_memer import Qwen3VLModelMemER


LONG_FIRST_ACTION_TASKS = [
    "BinFill",
    "PickXtimes",
    "SwingXtimes",
    
    "ButtonUnmask",
    "ButtonUnmaskSwap",
    
    "PickHighlight",
    "VideoRepick",
    
    "VideoPlaceButton",
    "VideoPlaceOrder",
    
    "MoveCube",
    "InsertPeg"
] # For Gemini only. Due to we found Gemini is very inconsistent for incremental video understanding, hard code to make it work better



class SubgoalPredictorBase:
    def __init__(
        self,
        args,
        save_dir: Path,
    ):
        self.args = args
        self.save_dir = save_dir
        self.video_buffer = []
        self.episode_dir: Optional[str] = None
        
        self.setup_api()

    def setup_api(self) -> None:
        pass

    def start_episode(self, epstate: EpisodeState, env_runner: EnvRunner) -> None:
        self.env_name = env_runner.env_id
        self.episode_id = env_runner.episode_id
        self.task_goal = env_runner.task_goal
        self.env_runner = env_runner

    def step(self, epstate: EpisodeState) -> None:
        pass

    def maybe_extend_video(self, images: list) -> None:
        pass

    def get_subgoal(
        self,
        count: int,
        current_subgoal: Optional[str],
        last_subgoal: Optional[str],
    ) -> Tuple[Optional[str], bool]:
        # return (subgoal_str, has_api_error)
        raise NotImplementedError

    def end_episode(self, epstate: EpisodeState, success_flag: str) -> None:
        pass


class NullSubgoalPredictor(SubgoalPredictorBase):
    def get_subgoal(self, *args, **kwargs) -> Tuple[Optional[str], bool]:
        return None, False
    

class GeminiSubgoalPredictor(SubgoalPredictorBase):
    def start_episode(self, epstate: EpisodeState, env_runner: EnvRunner) -> None:
        super().start_episode(epstate, env_runner)
        self.api = GeminiModel(
            save_dir=os.path.join(self.save_dir, self.env_name, f"ep{self.episode_id}"),
            task_id=self.env_name,
            model_name=self.args.gemini_model_name,
            task_goal=self.task_goal,
            subgoal_type=self.args.subgoal_type,
        )
        self.video_buffer.extend(epstate.image_buffer[:-1])
        print(f"[robomme] Gemini agent for {self.args.subgoal_type}, task {self.env_name}, episode {self.episode_id}, setup finished")

    def step(self, epstate: EpisodeState) -> None:
        self.video_buffer.append(epstate.image_buffer[-1])
    
    def get_subgoal(
        self,
        count: int,
        current_subgoal: Optional[str],
        last_subgoal: Optional[str],
    ) -> Tuple[Optional[str], bool]:
        if not self._should_call(count):
            return current_subgoal, False

        text_query = self._get_text_query(count)
        input_data = self.api.prepare_input_data(self.video_buffer, text_query, count)
        response, _ = self.api.call(input_data)
        self.video_buffer.clear()

        if response is None:
            return None, True

        subgoal = response['subgoal']
        if "is complete" in subgoal or "is finished" in subgoal: # avoid using these subgoals as the final subgoal
            subgoal = last_subgoal
        return subgoal, False

    def end_episode(self, epstate: EpisodeState, success_flag: str) -> None:
        if not self.api:
            return
        self.api.save_conversation()
        self.api.prepare_input_data(
            epstate.image_buffer,
            self._get_text_query(epstate.count),
            epstate.count,
        )
        self.api.save_final_video(f"{success_flag}_ep{self.episode_id}_{self.task_goal}.mp4")
        self.api.clear_uploaded_files()
        del self.api

    def _get_text_query(self, count: int) -> str:
        if count == 0:
            if self.env_name in TASK_WITH_VIDEO_DEMO:
                template = DEMO_TEXT_QUERY
            else:
                template = IMAGE_TEXT_QUERY
        else:
            template = VIDEO_TEXT_QUERY
        return template.format(task_goal=self.task_goal)

    def _should_call(self, count: int) -> bool:
        if count == 0:
            return True
        if self.env_name in LONG_FIRST_ACTION_TASKS and count < 75:
            return False # avoid changing the first action too early
        return count % 48 == 0


class QwenVLSubgoalPredictor(SubgoalPredictorBase):
    
    def setup_api(self) -> None:
        self.api = Qwen3VLModel(
            adapter_path=self.args.qwenvl_simpleSG_adapter_path if self.args.subgoal_type == "simple_subgoal" else self.args.qwenvl_groundSG_adapter_path,
            subgoal_type=self.args.subgoal_type,
        )
        print(f"[robomme] QwenVL {self.args.subgoal_type} agent setup finished")
        
    def start_episode(self, epstate: EpisodeState, env_runner: EnvRunner) -> None:
        super().start_episode(epstate, env_runner)
        self.episode_dir = os.path.join(self.save_dir, self.env_name, f"ep{self.episode_id}")
        self.api.start_new_episode(self.episode_dir, epstate.image_buffer[:-1], self.task_goal)

    def step(self, epstate: EpisodeState) -> None:
        self.video_buffer.append(epstate.image_buffer[-1])

    def get_subgoal(
        self,
        count: int,
        current_subgoal: Optional[str],
        last_subgoal: Optional[str],
    ) -> Tuple[Optional[str], bool]:
        # Some tricks. QwenVL sometimes thinks the button has been pressed. hot fix for now.
        # Such special tricks are not encouraged if you consider participate RoboMME challenge @ CVPR 2026
        if self.env_name in ["ButtonUnmask", "PickHighlight"]:
            keep_period = 90
        elif self.env_name == "ButtonUnmaskSwap":
            if last_subgoal and "press the first button" in last_subgoal:
                keep_period = 100
            elif last_subgoal and "press the second button" in last_subgoal:
                keep_period = 250
            else:
                keep_period = 0
        else:
            keep_period = 0

        response = self.api.call(self.video_buffer[-1], count, keep_period)
        self.video_buffer.clear()
        return response, False
    
    def end_episode(self, epstate: EpisodeState, success_flag: str) -> None:
        if self.episode_dir:
            shutil.rmtree(self.episode_dir) # save some space, you can comment this function out to keep all video frames


class MemERSubgoalPredictor(SubgoalPredictorBase):
    def setup_api(self) -> None:
        self.api = Qwen3VLModelMemER(adapter_path=self.args.memer_adapter_path)
        print("[robomme] MemER agent setup finished")
    
    def start_episode(self, epstate: EpisodeState, env_runner: EnvRunner) -> None:
        super().start_episode(epstate, env_runner)
        self.episode_dir = os.path.join(self.save_dir, self.env_name, f"ep{self.episode_id}")
        self.api.start_new_episode(self.episode_dir, epstate.image_buffer[:-1], self.task_goal)

    def step(self, epstate: EpisodeState) -> None:
        self.api.add_execution_frame(epstate.image_buffer[-1])

    def get_subgoal(
        self,
        count: int,
        current_subgoal: Optional[str],
        last_subgoal: Optional[str],
    ) -> Tuple[Optional[str], bool]:
        response = self.api.call()
        return response, False

    def end_episode(self, epstate: EpisodeState, success_flag: str) -> None:
        if self.episode_dir:
            shutil.rmtree(self.episode_dir) # save some space, you can comment this function out to keep all video frames


class OracleSubgoalPredictor(SubgoalPredictorBase):
    
    def setup_api(self) -> None:
        print("[robomme] Oracle agent setup finished")
    
    def get_subgoal(
        self,
        count: int,
        current_subgoal: Optional[str],
        last_subgoal: Optional[str],
    ) -> Tuple[Optional[str], bool]:
        if self.args.subgoal_type == "simple_subgoal":
            return self.env_runner.simple_subgoal_oracle, False
        else:
            return self.env_runner.grounded_subgoal_oracle, False


class ScriptedFrontierPredictor(SubgoalPredictorBase):
    """Phase 1 Frozen-Clock System 2 planner + local done_head/stall wake-up monitor.

    Replaces fixed-cadence VLM polling and System 1.5 VLMs with:
      - Turn-0 structured macro-script generation (Gemini or OpenAI via `FrontierScriptPlanner`)
      - Built-in System 1 `done_head` hysteresis trigger + WaitUntil-aware stall/timeout fallback
      - Optional Turn-0 episodic lookup bank (`EpisodicRetriever`) gated by cosine similarity
    """

    def setup_api(self) -> None:
        from scripted_control.planner import FrontierScriptPlanner
        from scripted_control.retriever import EpisodicRetriever
        from scripted_control.triggers import LocalWakeupMonitor, TriggerConfig

        self.planner = FrontierScriptPlanner(
            provider=self.args.scripted_provider,
            model_name=self.args.scripted_model_name or None,
            base_url=self.args.scripted_base_url or None,
        )
        self.retriever = None
        if getattr(self.args, "use_retrieval", False) and getattr(self.args, "retrieval_store_dir", ""):
            self.retriever = EpisodicRetriever(self.args.retrieval_store_dir)
            print(f"[robomme] Loaded EpisodicRetriever ({len(self.retriever)} entries) from {self.args.retrieval_store_dir}")

        pure_one_turn = bool(getattr(self.args, "pure_one_turn", False))
        self.trigger_config = TriggerConfig(
            enable_done_head=False if pure_one_turn else bool(getattr(self.args, "enable_done_head", True)),
            done_threshold=float(getattr(self.args, "done_threshold", 0.65)),
            done_consecutive_chunks=int(getattr(self.args, "done_consecutive_chunks", 2)),
            min_chunks_before_done=int(getattr(self.args, "min_chunks_before_done", 2)),
            enable_stall_trigger=False if pure_one_turn else bool(getattr(self.args, "enable_stall_trigger", True)),
            stall_window_chunks=int(getattr(self.args, "stall_window_chunks", 4)),
            enable_timeout_trigger=False if pure_one_turn else bool(getattr(self.args, "enable_timeout_trigger", True)),
            max_chunks_per_script=int(getattr(self.args, "max_chunks_per_script", 35)),
            max_replans_per_episode=0 if pure_one_turn else int(getattr(self.args, "max_replans_per_episode", 3)),
        )
        self.monitor = LocalWakeupMonitor(self.trigger_config)
        self.exclude_retrieval_envs = [
            t for t in getattr(self.args, "retrieval_exclude_tasks", "").split(",") if t
        ]
        print(
            f"[robomme] ScriptedFrontierPredictor ready "
            f"(provider={self.planner.provider}, model={self.planner.model_name}, pure_one_turn={pure_one_turn})"
        )

    def start_episode(self, epstate: EpisodeState, env_runner: EnvRunner) -> None:
        from scripted_control.global_prompt import ExecutionLedger

        super().start_episode(epstate, env_runner)
        self.monitor.reset_episode()
        self.ledger = ExecutionLedger(self.task_goal)
        self.video_buffer = list(epstate.image_buffer)
        self.has_demo_video = self.env_name in TASK_WITH_VIDEO_DEMO and len(epstate.image_buffer) > 1
        self.turn = 0
        self.s2_calls = 0
        self.s2_latency_s = 0.0
        self.replan_reasons: list[str] = []
        self.turn_logs: list[dict[str, Any]] = []
        self.active_compiled_script: Optional[str] = None
        self.active_script = None
        self.episode_dir = os.path.join(self.save_dir, self.env_name, f"ep{self.episode_id}")
        os.makedirs(self.episode_dir, exist_ok=True)

    def step(self, epstate: EpisodeState) -> None:
        if epstate.count > 0 and epstate.image_buffer:
            self.video_buffer.append(epstate.image_buffer[-1])

    def _query_retrieval(self, frame) -> list[dict[str, Any]]:
        if self.retriever is None:
            return []
        from scripted_control.retriever import compute_fast_rgb_descriptor

        # Note: RGB descriptor works on client GPU/CPU without loading a second SigLIP model.
        emb = compute_fast_rgb_descriptor(frame)
        return self.retriever.query(
            emb,
            top_k=int(getattr(self.args, "retrieval_top_k", 2)),
            min_similarity=float(getattr(self.args, "retrieval_min_similarity", 0.82)),
            physical_tag="turn0" if self.turn == 0 else None,
            tried_ids=self.ledger.tried_retrieval_ids,
            exclude_envs=self.exclude_retrieval_envs,
        )

    def _invoke_planner(self, step_count: int, trigger_reason: str) -> Tuple[Optional[str], bool]:
        from scripted_control.planner import format_retrieval_debug_summary

        frames = list(self.video_buffer)
        retrieved = self._query_retrieval(frames[-1]) if frames else []
        try:
            res = self.planner.plan(
                task_goal=self.task_goal,
                frames=frames,
                turn=self.turn,
                has_demo_video=(self.turn == 0 and self.has_demo_video),
                trigger_reason=trigger_reason,
                ledger=self.ledger if self.turn > 0 else None,
                retrieved_examples=retrieved,
            )
        except Exception as e:
            print(f"[robomme] ScriptedFrontierPredictor error at step {step_count}: {e}")
            return None, True

        self.s2_calls += 1
        self.s2_latency_s += res.latency_s
        if self.turn > 0:
            self.replan_reasons.append(trigger_reason)

        self.ledger.record_turn(
            step_idx=step_count,
            trigger_reason=trigger_reason,
            compiled_script=res.compiled_script,
            expects_replan=res.script.expects_replan,
            retrieved_ids=[r["entry_id"] for r in retrieved],
        )
        summary = format_retrieval_debug_summary(res)
        summary["turn"] = self.turn
        summary["step_idx"] = step_count
        summary["trigger_reason"] = trigger_reason
        summary["retrieved_ids"] = [r["entry_id"] for r in retrieved]
        self.turn_logs.append(summary)

        self.active_script = res.script
        self.active_compiled_script = res.compiled_script
        if self.turn == 0:
            self.monitor.reset_script_window(
                has_wait_until=res.script.has_wait_until,
                expects_replan=res.script.expects_replan,
            )
        else:
            self.monitor.notify_replan_issued(
                has_wait_until=res.script.has_wait_until,
                expects_replan=res.script.expects_replan,
            )

        self.turn += 1
        # Keep only the latest frame as anchor for the next clip window
        self.video_buffer = [frames[-1]] if frames else []
        print(
            f"[robomme] S2 Turn {self.turn - 1} ({trigger_reason}, {res.latency_s:.2f}s, "
            f"replan={res.script.expects_replan}): {res.compiled_script}"
        )
        return self.active_compiled_script, False

    def get_subgoal(
        self,
        count: int,
        current_subgoal: Optional[str],
        last_subgoal: Optional[str],
        *,
        robot_state=None,
        front_image=None,
        done_prob: Optional[float] = None,
    ) -> Tuple[Optional[str], bool]:
        if count == 0 or self.active_compiled_script is None:
            return self._invoke_planner(count, trigger_reason="initial")

        if robot_state is not None and front_image is not None:
            decision = self.monitor.update(
                robot_state=robot_state,
                front_image=front_image,
                done_prob=done_prob,
            )
            if decision.should_replan:
                self.ledger.annotate_last_outcome(f"stopped via {decision.reason} at step {count}")
                return self._invoke_planner(count, trigger_reason=decision.reason)

        return self.active_compiled_script, False

    def get_episode_metrics(self) -> dict[str, Any]:
        return {
            "s2_calls": self.s2_calls,
            "s2_latency_s": round(self.s2_latency_s, 4),
            "replan_reasons": list(self.replan_reasons),
            "turns": self.turn_logs,
        }

    def end_episode(self, epstate: EpisodeState, success_flag: str) -> None:
        if self.episode_dir:
            log_path = os.path.join(self.episode_dir, "scripted_log.json")
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "env_id": self.env_name,
                        "episode_id": self.episode_id,
                        "task_goal": self.task_goal,
                        "success_flag": success_flag,
                        "env_steps": epstate.count,
                        **self.get_episode_metrics(),
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )


def build_subgoal_predictor(
    args,
    save_dir: Path,
) -> SubgoalPredictorBase:
    if getattr(args, "use_scripted", False):
        return ScriptedFrontierPredictor(args, save_dir)
    if args.use_gemini:
        return GeminiSubgoalPredictor(args, save_dir)
    if args.use_qwenvl:
        return QwenVLSubgoalPredictor(args, save_dir)
    if args.use_memer:
        return MemERSubgoalPredictor(args, save_dir)
    if args.use_oracle:
        return OracleSubgoalPredictor(args, save_dir)
    
    return NullSubgoalPredictor(args, save_dir)



