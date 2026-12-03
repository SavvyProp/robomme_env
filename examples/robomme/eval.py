import dataclasses
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Optional, Any, Tuple

import numpy as np

_REPO_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from openpi_client import websocket_client_policy as _websocket_client_policy
from scripted_control.compiler import format_vla_prompt
from utils import (
    pack_buffer,
    check_args,
    TASK_NAME_LIST,
    TASK_WITH_VIDEO_DEMO,
    SUBGOAL_TYPES,
    EpisodeState,
)
from utils import RolloutRecorder
from env_runner import EnvRunner
from subgoal_predictor import build_subgoal_predictor, SubgoalPredictorBase, ScriptedFrontierPredictor

# qwen3-vl environment variables
os.environ['IMAGE_MAX_TOKEN_NUM'] = '256'
os.environ['VIDEO_MAX_TOKEN_NUM'] = '64'
os.environ['FPS_MAX_FRAMES'] = '10'



@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8011

    obs_horizon: int = 16
    max_steps: int = 1300
    save_dir: str = "runs/evaluation"
    overwrite: bool = False

    use_history: bool = True
    policy_name: str = "dummy_test"
    model_seed: int = 42
    model_ckpt_id: int = 80000

    # task control
    re_eval_tasks: str = "" # tasks split by comma
    only_tasks: str = "" # tasks split by comma
    exclude_tasks: str = "" # tasks split by comma

    # VLM subgoal predictor
    use_oracle: bool = False
    use_qwenvl: bool = False
    use_memer: bool = False
    use_gemini: bool = False
    subgoal_type: Optional[str] = None  # [simple_subgoal, grounded_subgoal]
    gemini_model_name: str = "gemini-2.5-pro"
    qwenvl_simpleSG_adapter_path: str = "runs/ckpts/vlm_subgoal_predictor/qwenvl/simple_subgoal/checkpoint-1400"
    qwenvl_groundSG_adapter_path: str = "runs/ckpts/vlm_subgoal_predictor/qwenvl/grounded_subgoal/checkpoint-1200"
    memer_adapter_path: str = "runs/ckpts/vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300"
    subgoal_keep_period: int = 1 # ever subgoal should be kept for this many steps
    # this can accelerate the evaluation process for symbolic memory
    # In our experiments, we just set this to 1

    # Phase 1 Scripted Hierarchical Control (frozen-clock, dual-provider Gemini/OpenAI, done_head + stall triggers)
    use_scripted: bool = False
    scripted_provider: str = "gemini"     # "gemini" or "openai"
    scripted_model_name: str = ""         # empty -> provider default (gemini-2.5-pro / gpt-4o)
    scripted_base_url: str = ""           # optional OpenAI-compatible base URL
    pure_one_turn: bool = False           # disable mid-episode replans (1.00 calls/ep ablation)
    use_retrieval: bool = False
    retrieval_store_dir: str = ""
    retrieval_min_similarity: float = 0.82
    retrieval_top_k: int = 2
    retrieval_exclude_tasks: str = ""
    enable_done_head: bool = True
    done_threshold: float = 0.65
    done_consecutive_chunks: int = 2
    min_chunks_before_done: int = 2
    enable_stall_trigger: bool = True
    stall_window_chunks: int = 4
    enable_timeout_trigger: bool = True
    max_chunks_per_script: int = 35
    max_replans_per_episode: int = 3



class EpisodeEvaluator:
    def __init__(self, args: Args, save_dir: Path):
        self.args = args
        self.save_dir = save_dir

    def eval_each_episode(
        self,
        env_runner: EnvRunner,
        subgoal_predictor: SubgoalPredictorBase,
        video_save_dir: Path,
    ) -> Tuple[str, dict[str, Any]]:
        ep_t0 = time.monotonic()
        client = _websocket_client_policy.MMEVLAWebsocketClientPolicy(
            self.args.host, self.args.port
        )
        resp = client.reset()
        while not resp.get("reset_finished", False):
            time.sleep(0.1)

        epstate = EpisodeState()
        task_goal, recorder = self.init_episode(env_runner, epstate, video_save_dir)
        subgoal_predictor.start_episode(epstate, env_runner)        

        img, wrist_img, robot_state = epstate.get_current_obs()
        prompt = task_goal
        success_flag = "unknown"
        subgoal = None
        last_subgoal = None
        last_done_prob: Optional[float] = None

        while True:
            subgoal_predictor.step(epstate)

            if not epstate.action_plan:
                if isinstance(subgoal_predictor, ScriptedFrontierPredictor):
                    subgoal, has_api_error = subgoal_predictor.get_subgoal(
                        epstate.count,
                        subgoal,
                        last_subgoal,
                        robot_state=robot_state,
                        front_image=img,
                        done_prob=last_done_prob,
                    )
                elif epstate.count % self.args.subgoal_keep_period == 0 or last_subgoal is None:
                    subgoal, has_api_error = subgoal_predictor.get_subgoal(
                        epstate.count,
                        subgoal,
                        last_subgoal,
                    )
                else:
                    subgoal = last_subgoal
                    has_api_error = False

                if has_api_error:
                    break

                # In scripted mode, route the compiled macro-script through `prompt` so
                # `perceptual-framesamp-modul` receives BOTH perceptual memory and the script.
                if self.args.use_scripted and subgoal is not None:
                    vla_prompt = format_vla_prompt(prompt, subgoal)
                    vla_subgoal = None
                else:
                    vla_prompt = prompt
                    vla_subgoal = subgoal

                action_chunk, last_done_prob = self.get_action_chunk(
                    client, epstate, img, wrist_img, robot_state, vla_prompt, vla_subgoal, 
                    exec_horizon=self.args.obs_horizon
                )

                epstate.action_plan.extend(action_chunk)
                epstate.clear_buffers()

                last_subgoal = subgoal

            action = epstate.action_plan.popleft()
            obs, stop_flag, success_flag = env_runner.step(action)
            epstate.count += 1

            if epstate.count > self.args.max_steps:
                success_flag = "timeout"
                break

            img, wrist_img, robot_state = obs

            epstate.add_observation(img, wrist_img, robot_state)
            recorder.record(
                image=img.copy(),
                wrist_image=wrist_img.copy(),
                state=robot_state.copy(),
                action=action.copy(),
                subgoal=subgoal,
            )

            if stop_flag:
                break

        wall_clock_s = time.monotonic() - ep_t0
        ep_metrics: dict[str, Any] = {
            "wall_clock_s": round(wall_clock_s, 3),
            "env_steps": epstate.count,
        }
        if isinstance(subgoal_predictor, ScriptedFrontierPredictor):
            ep_metrics.update(subgoal_predictor.get_episode_metrics())

        if success_flag == "unknown":
            return "unknown", ep_metrics

        video_filename = f"{env_runner.env_id}_ep{env_runner.episode_id}_{success_flag}_{task_goal}_{env_runner.difficulty}.mp4"
        recorder.save_video(video_filename)

        subgoal_predictor.end_episode(epstate, success_flag)
        return success_flag, ep_metrics


    def init_episode(
        self,
        env_runner: EnvRunner,
        epstate: EpisodeState,
        video_save_dir: Path,
    ) -> Tuple[str, RolloutRecorder]:
        pre_traj = env_runner.get_init_obs()
        task_goal = pre_traj["task_goal"]

        recorder = RolloutRecorder(video_save_dir, task_goal, fps=30)

        print(f"task_goal: {task_goal}")

        epstate.image_buffer.extend(pre_traj["images"])
        epstate.wrist_image_buffer.extend(pre_traj["wrist_images"])
        epstate.state_buffer.extend(pre_traj["states"])

        for i in range(len(pre_traj["images"])):
            recorder.record(
                image=pre_traj["images"][i].copy(),
                wrist_image=pre_traj["wrist_images"][i].copy(),
                state=pre_traj["states"][i].copy(),
                is_video_demo=env_runner.env_id in TASK_WITH_VIDEO_DEMO and i < len(pre_traj["images"]) - 1,
                subgoal=None if self.args.subgoal_type is None else "[initializing...]",
            )

        epstate.exec_start_idx = len(epstate.image_buffer) - 1
        print(f"exec_start_idx: {epstate.exec_start_idx}")
        return task_goal, recorder

    def get_action_chunk(
        self,
        client,
        state: EpisodeState,
        img: np.ndarray,
        wrist_img: np.ndarray,
        robot_state: np.ndarray,
        prompt: str,
        subgoal: Optional[str],
        exec_horizon: int,
    ) -> Tuple[Any, Optional[float]]:
        if self.args.use_history:
            resp = client.add_buffer(pack_buffer(
                state.image_buffer,
                state.state_buffer,
                state.exec_start_idx,
            ))
            while not resp.get("add_buffer_finished", False):
                time.sleep(0.1)

        element = {
            "observation/image": img,
            "observation/wrist_image": wrist_img,
            "observation/state": robot_state,
            "prompt": prompt,
        }

        if subgoal is not None:
            element['simple_subgoal'] = subgoal
            element['grounded_subgoal'] = subgoal

        infer_out = client.infer(element)
        action_chunk = infer_out["actions"]
        done_prob = infer_out.get("done_prob", None)
        return action_chunk[:exec_horizon], (float(done_prob) if done_prob is not None else None)


def setup_save_directory(args: Args) -> Path:
    """Set up and validate save directories."""
    save_dir = (
        Path(args.save_dir)
        / args.policy_name
        / f"ckpt{args.model_ckpt_id}"
        / f"seed{args.model_seed}"
    )

    if args.use_scripted:
        suffix = f"scripted_{args.scripted_provider}"
        if args.pure_one_turn:
            suffix += "_1turn"
        save_dir = save_dir / suffix
    elif args.subgoal_type in SUBGOAL_TYPES:
        if args.use_gemini:
            save_dir = save_dir / "gemini"
        elif args.use_qwenvl:
            save_dir = save_dir / "qwenvl"
        elif args.use_memer:
            save_dir = save_dir / "memer"
        else:
            save_dir = save_dir / "oracle"

    if save_dir.exists():
        if args.overwrite:
            shutil.rmtree(save_dir)
            print(f"we will overwrite the evaluation at {save_dir}")
        else:
            print("we will resume the evaluation")

    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir


def setup_log_dict(save_dir: Path, args: Args) -> dict:
    if os.path.exists(save_dir / "progress.json"):
        with open(save_dir / "progress.json", "r") as f:
            log_dict = json.load(f)

    elif os.path.exists(save_dir / "log.json"):
        with open(save_dir / "log.json", "r") as f:
            log_dict = json.load(f)
        log_dict.pop("success_rate", None)
        log_dict.pop("total_success_rate", None)
    else:
        log_dict = {}

    for task_name in log_dict:
        error_list = []
        for k, v in log_dict[task_name].items():
            if v == "error":
                error_list.append(k)
        for k in error_list:
            log_dict[task_name].pop(k)

    if args.re_eval_tasks:
        for task_name in args.re_eval_tasks.split(","):
            if task_name in log_dict:
                del log_dict[task_name]
                os.system(f"rm -f {save_dir / 'videos' / f'{task_name}_ep*.mp4'}")

    with open(save_dir / "progress.json", "w") as f:
        json.dump(log_dict, f, indent=2)

    return log_dict


def evaluate(args: Args):
    """Main evaluation function."""
    check_args(args)

    save_dir = setup_save_directory(args)
    video_save_dir = save_dir / "videos"

    log_dict = setup_log_dict(save_dir, args)
    metrics_path = save_dir / "metrics.json"
    metrics_dict: dict[str, dict[str, Any]] = {}
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            metrics_dict = json.load(f)

    if args.only_tasks:
        task_names = args.only_tasks.split(",")
    else:
        task_names = TASK_NAME_LIST

    if args.exclude_tasks:
        task_names = [task_name for task_name in task_names if task_name not in args.exclude_tasks.split(",")]
        for task in args.exclude_tasks.split(","):
            log_dict[task] = {str(i): False for i in range(50)}

    subgoal_predictor = build_subgoal_predictor(args, save_dir)
    evaluator = EpisodeEvaluator(args, save_dir)

    while not os.path.exists(save_dir / "log.json"):
        for task_name in task_names:
            if task_name not in log_dict:
                log_dict[task_name] = {}

            env_runner = EnvRunner(task_name, video_save_dir, max_steps=args.max_steps)
            num_episodes = env_runner.num_episodes

            success_flag = "unknown"

            for episode_id in range(num_episodes):
                if str(episode_id) in log_dict[task_name]:
                    print(f"[robomme] episode {episode_id} already evaluated, skipping...")
                    continue

                env_runner.make_env(episode_id)
                print(f"\n[robomme] env for task {task_name} episode {episode_id} setup finished")

                try:
                    success_flag, ep_metrics = evaluator.eval_each_episode(env_runner, subgoal_predictor, video_save_dir)
                    if success_flag == "unknown":
                        log_dict[task_name][str(episode_id)] = "error"
                    else:
                        log_dict[task_name][str(episode_id)] = success_flag == "success"
                        metrics_dict.setdefault(task_name, {})[str(episode_id)] = ep_metrics
                except Exception as e:
                    print(f"Error evaluating episode {episode_id} for task {task_name}: {e}")
                    log_dict[task_name][str(episode_id)] = "error"

                env_runner.close_env()
                with open(save_dir / "progress.json", "w") as f:
                    json.dump(log_dict, f, indent=2)
                with open(metrics_path, "w") as f:
                    json.dump(metrics_dict, f, indent=2)

                if success_flag == "unknown":
                    print("API calling error, aborting...")
                    return

            del env_runner
            time.sleep(1)

        try:
            final_results = {}
            final_results["success_rate"] = {
                task_name: sum(log_dict[task_name].values()) / len(log_dict[task_name].values())
                for task_name in log_dict.keys()
            }
            final_results["total_success_rate"] = (
                sum(final_results["success_rate"].values()) / len(final_results["success_rate"].values())
            )
            all_ep_metrics = [
                m for task_m in metrics_dict.values() for m in task_m.values() if isinstance(m, dict)
            ]
            if all_ep_metrics:
                final_results["avg_wall_clock_s"] = sum(m.get("wall_clock_s", 0.0) for m in all_ep_metrics) / len(all_ep_metrics)
                final_results["avg_env_steps"] = sum(m.get("env_steps", 0) for m in all_ep_metrics) / len(all_ep_metrics)
                s2_entries = [m for m in all_ep_metrics if "s2_calls" in m]
                if s2_entries:
                    final_results["avg_s2_calls"] = sum(m["s2_calls"] for m in s2_entries) / len(s2_entries)
                    final_results["avg_s2_latency_s"] = sum(m["s2_latency_s"] for m in s2_entries) / len(s2_entries)
            with open(save_dir / "log.json", "w") as f:
                json.dump(final_results, f, indent=2)
        except Exception as e:
            print(f"Error saving final results: {e}")
            time.sleep(1)


if __name__ == "__main__":
    import tyro
    tyro.cli(evaluate)
