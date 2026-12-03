import io
import os
import json
import logging
import numpy as np
from omegaconf import DictConfig
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from PIL import Image
import random
import re

from openpi.training import config as _config
from openpi.training.data_loader import Dataset
from mme_vla_suite.shared.mem_buffer import MemoryBuffer, MemoryBufferRecurrent
from scripted_control.compiler import format_vla_prompt, jitter_points_in_text
import pickle

random.seed(0)
logger = logging.getLogger(__name__)


def _decode_jpeg_if_needed(data: dict) -> None:
    """Transparently decode compact JPEG-encoded RGB fields into uint8 arrays."""
    if "image" not in data and "image_jpeg" in data:
        with Image.open(io.BytesIO(data.pop("image_jpeg"))) as img:
            data["image"] = np.asarray(img.convert("RGB"), dtype=np.uint8)
    if "wrist_image" not in data and "wrist_image_jpeg" in data:
        with Image.open(io.BytesIO(data.pop("wrist_image_jpeg"))) as img:
            data["wrist_image"] = np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_vector_file(vector_path: str, step_idx: int) -> tuple[dict, int]:
    with open(vector_path, "rb") as f:
        return np.load(f, allow_pickle=True).item(), step_idx
    
    

class SampleDataset(Dataset):
    def __init__(self, dataset_path: str):
        self.dataset_path = dataset_path
        self.stats = json.load(open(os.path.join(self.dataset_path, "meta", "stats.json")))
    
    def __len__(self):
        if "execution_samples" in self.stats:
            return self.stats["execution_samples"]
        else:
            return self.stats["total_samples"]
    
    def __getitem__(self, idx):
        with open(os.path.join(self.dataset_path,  "data", f"{idx}.pkl"), "rb") as f:
            return pickle.load(f)


class RoboMMEDataset(Dataset):
    def __init__(
        self,
        dataset_path: str,
        data_config: _config.DataConfig,
        history_config: DictConfig | None,
        action_horizon: int,
        compute_norm_stats: bool = False,
        *,
        use_scripted_prompts: bool = False,
        scripts_manifest_path: str | None = None,
        turn0_sample_prob: float = 0.70,
        grounding_jitter_px: int = 8,
        only_tasks: tuple[str, ...] = (),
        exclude_tasks: tuple[str, ...] = (),
    ):
        self.history_config = history_config
        self.use_scripted_prompts = use_scripted_prompts
        self.turn0_sample_prob = turn0_sample_prob
        self.grounding_jitter_px = grounding_jitter_px
        self.only_tasks = set(only_tasks)
        self.exclude_tasks = set(exclude_tasks)
        
        self.action_horizon = action_horizon
        self.dataset = SampleDataset(dataset_path)
        self.feature_dir = Path(self.dataset.dataset_path) / "features"

        # Optional scripted manifest + episode index for Phase 1 macro-scripts & done_head labels
        self.scripts_manifest: dict | None = None
        self.episode_index: dict | None = None
        self._load_scripted_metadata(dataset_path, scripts_manifest_path)
        self._valid_indices: list[int] | None = self._build_filtered_indices()

        if self.history_config is not None:
            self.img_emb_dim = self.history_config.memory_feature.img.input_dim
            self.pos_emb_dim = self.history_config.memory_feature.pos.input_dim
            self.state_emb_dim = self.history_config.memory_feature.state.input_dim
            self.num_views = self.history_config.num_views
            self.streaming_obs_horizon = self.history_config.streaming_obs_horizon
        
            if self.history_config.representation_type == "perceptual":
                self.mem_buffer = MemoryBuffer(
                    num_views=self.num_views,
                    img_emb_dim=self.img_emb_dim,
                    pos_emb_dim=self.pos_emb_dim,
                    state_emb_dim=self.state_emb_dim,
                    token_drop_stride=self.streaming_obs_horizon // 2,
                )
            elif self.history_config.representation_type == "recurrent":
                self.mem_buffer = MemoryBufferRecurrent(
                    num_views=self.num_views,
                    img_emb_dim=self.img_emb_dim,
                    pos_emb_dim=self.pos_emb_dim,
                    state_emb_dim=self.state_emb_dim,
                    input_obs_horizon=self.streaming_obs_horizon,
                    max_recur_steps=self.history_config.recurrent_memory.max_recur_steps,
                    max_video_steps=self.history_config.recurrent_memory.max_pretraj_steps,
                )
            else:
                # symbolic memory does not need mem_buffer
                self.mem_buffer = None
        else:
            logger.info("=== Do not use history ===")
        
        self.compute_norm_stats = compute_norm_stats
        
        if not compute_norm_stats:
            self.state_norm_stats = data_config.norm_stats['state']
            self.use_quantiles = data_config.use_quantile_norm

    def _load_scripted_metadata(self, dataset_path: str, scripts_manifest_path: str | None) -> None:
        meta_dir = Path(dataset_path) / "meta"
        ep_idx_path = meta_dir / "episode_index.json"
        if ep_idx_path.exists():
            with ep_idx_path.open("r", encoding="utf-8") as f:
                self.episode_index = json.load(f)

        manifest_path = (
            Path(scripts_manifest_path)
            if scripts_manifest_path is not None
            else (meta_dir / "scripts_manifest.json")
        )
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as f:
                self.scripts_manifest = json.load(f)
            logger.info(
                f"Loaded scripts manifest ({self.scripts_manifest.get('num_episodes', 0)} episodes) from {manifest_path}"
            )
        elif self.use_scripted_prompts:
            raise FileNotFoundError(
                f"use_scripted_prompts=True but scripts manifest not found at {manifest_path}"
            )

    def _build_filtered_indices(self) -> list[int] | None:
        if not self.only_tasks and not self.exclude_tasks:
            return None
        if self.episode_index is None:
            raise ValueError("Task filtering requires meta/episode_index.json in the dataset directory.")

        # Use episode_index step counts to filter sample indices without loading every .pkl from disk.
        valid_indices: list[int] = []
        cursor = 0
        for g_str in sorted(self.episode_index.keys(), key=int):
            info = self.episode_index[g_str]
            n_exec = int(info["num_timesteps"]) - int(info["exec_start_idx"])
            env_id = info["env_id"]
            keep = True
            if self.only_tasks and env_id not in self.only_tasks:
                keep = False
            if env_id in self.exclude_tasks:
                keep = False
            if keep:
                valid_indices.extend(range(cursor, cursor + n_exec))
            cursor += n_exec

        if cursor != len(self.dataset):
            # Fallback to direct scan if dataset was built differently
            valid_indices = []
            for idx in range(len(self.dataset)):
                sample = self.dataset[idx]
                env_id = sample.get("env_id")
                if env_id is None:
                    e_info = self.episode_index.get(str(int(sample["epis_idx"].item())), {})
                    env_id = e_info.get("env_id", "")
                if self.only_tasks and env_id not in self.only_tasks:
                    continue
                if env_id in self.exclude_tasks:
                    continue
                valid_indices.append(idx)

        logger.info(
            f"Filtered dataset from {len(self.dataset)} -> {len(valid_indices)} samples "
            f"(only_tasks={sorted(self.only_tasks)}, exclude_tasks={sorted(self.exclude_tasks)})"
        )
        return valid_indices

    def _resolve_script_and_done(self, data: dict) -> tuple[str | None, float, float]:
        """Look up active compiled script segment and done_head label for this timestep."""
        if not self.use_scripted_prompts or self.scripts_manifest is None:
            return None, 0.0, 0.0

        manifest_key = None
        if "env_id" in data and "episode_id" in data:
            manifest_key = f"{data['env_id']}:{int(data['episode_id'])}"
        elif self.episode_index is not None:
            ep_info = self.episode_index.get(str(int(data["epis_idx"].item())))
            if ep_info is not None:
                manifest_key = ep_info["manifest_key"]

        if manifest_key is None:
            return None, 0.0, 0.0
        ep_rec = self.scripts_manifest["episodes"].get(manifest_key)
        if ep_rec is None:
            return None, 0.0, 0.0

        step_idx = int(data["step_idx"].item())
        covering = [
            seg for seg in ep_rec["segments"] if seg["start_step"] <= step_idx <= seg["end_step"]
        ]
        if not covering:
            # Fallback to primary turn0 segment
            seg = ep_rec["segments"][0]
        else:
            primary = [s for s in covering if s["segment_type"] in ("turn0", "pre_reveal", "post_reveal", "branch_turn0")]
            suffixes = [s for s in covering if s["segment_type"] == "suffix"]
            if primary and suffixes:
                seg = random.choice(primary) if random.random() < self.turn0_sample_prob else random.choice(suffixes)
            elif primary:
                seg = random.choice(primary)
            else:
                seg = random.choice(suffixes)

        compiled = seg["compiled_script"]
        if self.grounding_jitter_px > 0:
            compiled = jitter_points_in_text(compiled, noise_range=self.grounding_jitter_px)
        done_label = 1.0 if step_idx >= int(seg["done_start_step"]) else 0.0
        return compiled, done_label, 1.0
        
    def _gather_history_feat(self, indices_to_load: list[int], epis_idx: int):
        history_feats = {}
        history_paths = []
        for idx in indices_to_load:
            history_feats[idx] = {}
            history_paths.append(
                os.path.join(self.feature_dir, f"episode_{epis_idx}", f"token_emb_{idx}.npy")
            )
        
        if self.history_config.representation_type == "recurrent":
            # load_vector_fn = load_vector_file_lru4096 if self.use_lru else load_vector_file
            load_vector_fn = load_vector_file
            max_workers = min(48, max(4, len(history_paths)))
        else:
            # load_vector_fn = load_vector_file_lru1024 if self.use_lru else load_vector_file
            load_vector_fn = load_vector_file
            max_workers = min(36, max(4, len(history_paths)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_path = {
                executor.submit(load_vector_fn, path, idx): path
                for path, idx in zip(history_paths, indices_to_load)
            }
            for future in as_completed(future_to_path):
                np_dict, idx = future.result()
                history_feats[idx] = np_dict
        return history_feats
    
    
    def prepare_token_drop(self, epis_idx, step_idx):
        token_budget = self.history_config.budget
        kept_indices = json.load(open(os.path.join(self.feature_dir, f"episode_{epis_idx}", "kept_indices.json")))
        
        return self.mem_buffer.prepare_token_dropping(
            step_idx, token_budget, self._gather_history_feat, 
            kept_indices=kept_indices, epis_idx=epis_idx)
        

    def prepare_frame_sampling(self,  epis_idx,  step_idx):
        token_per_image = self.history_config.token_per_image
        token_budget = self.history_config.budget

        return self.mem_buffer.prepare_frame_sampling(
            step_idx, token_budget, token_per_image, self._gather_history_feat, 
            epis_idx=epis_idx)


    
    def prepare_token_recurrent(self, epis_idx, step_idx, exec_start_idx):      
        self.mem_buffer.exec_start_idx = exec_start_idx
        
        return self.mem_buffer.prepare_token_recurrent(
            step_idx, exec_start_idx, self._gather_history_feat,
            epis_idx=epis_idx)
        
    
    def __len__(self):
        if self._valid_indices is not None:
            return len(self._valid_indices)
        return len(self.dataset)
    
    
    def _normalize_state(self, state):
        if self.compute_norm_stats:
            return state
        else:
            if self.use_quantiles:
                return (state - self.state_norm_stats.q01) / (self.state_norm_stats.q99 - self.state_norm_stats.q01 + 1e-6) * 2.0 - 1.0
            else:
                return (state - self.state_norm_stats.mean) / (self.state_norm_stats.std + 1e-6)
    
    def _truncated_gaussian_noise(self, max_val: int, std: float = None) -> int:
        """Generate truncated Gaussian noise centered at 0, clamped to [-max_val, max_val]."""
        if std is None:
            std = max_val / 2.5  # ~95% of samples within range before clamping
        noise = random.gauss(0, std)
        noise = max(-max_val, min(max_val, noise))  # clamp to [-max_val, max_val]
        return int(round(noise))

    def add_grounding_augmentation(self, subgoal: str, noise_range: int = 8) -> str:
        if not subgoal:
            return subgoal
        return jitter_points_in_text(subgoal, noise_range=noise_range)
        

    def __getitem__(self, idx):
        real_idx = self._valid_indices[idx] if self._valid_indices is not None else idx
        data = self.dataset[real_idx]
        _decode_jpeg_if_needed(data)
        
        data["actions"] = data["actions"][:self.action_horizon]
        
        # During online evaluation, the ground-truth subgoal may change earlier than when it was recorded.
        # To make the model robust to this temporal shift and avoid train/test distribution mismatch,
        # we randomly sample from either subgoal or subgoal_online (early change).
        if self.history_config is not None \
            and self.history_config.representation_type == "symbolic" \
            and self.history_config.symbolic_memory.type in ["simple_subgoal", "grounded_subgoal"] \
            and random.random() < 0.5: 
            data["simple_subgoal"] = data["simple_subgoal_online"]
            data["grounded_subgoal"] = data["grounded_subgoal_online"]
        data.pop("simple_subgoal_online", None)
        data.pop("grounded_subgoal_online", None)
        
        if self.history_config is not None and self.history_config.representation_type == "symbolic":
            data["grounded_subgoal"] = self.add_grounding_augmentation(data["grounded_subgoal"], noise_range=8)
            data["simple_subgoal"] = self.add_grounding_augmentation(data["simple_subgoal"], noise_range=8)

        # Phase 1 scripted macro-prompt + built-in done_head supervision (keeps FrameSamp+Modul active!)
        compiled_script, done_label, done_mask = self._resolve_script_and_done(data)
        if compiled_script is not None:
            data["prompt"] = format_vla_prompt(data["prompt"], compiled_script)
        data["done_label"] = np.float32(done_label)
        data["done_mask"] = np.float32(done_mask)
 
        
        if self.history_config is not None:
            # use history
            epis_idx = data["epis_idx"].item()
            step_idx = data["step_idx"].item()
            exec_start_idx = data["exec_start_idx"].item()

            if self.history_config.representation_type == "perceptual":
                if self.history_config.perceptual_memory.type == "token_dropping":
                    (
                        static_img_emb,
                        static_pos_emb,
                        static_state_emb,
                        static_mask, # >=64
                    ) = self.prepare_token_drop(epis_idx, step_idx)
                else:
                    (
                        static_img_emb,
                        static_pos_emb,
                        static_state_emb,
                        static_mask, # slow >=64, mid >=16,fast >=4
                    ) = self.prepare_frame_sampling(epis_idx, step_idx)
                
                data["static_image_emb"] = static_img_emb
                data["static_pos_emb"] = static_pos_emb
                data["static_state_emb"] = self._normalize_state(static_state_emb)
                data["static_mask"] = static_mask

            elif self.history_config.representation_type == "recurrent":             
                recur_img_emb, recur_pos_emb, recur_state_emb, recur_mask = (
                    self.prepare_token_recurrent(
                        epis_idx, step_idx, exec_start_idx)
                )

                data["recur_image_emb"] = recur_img_emb
                data["recur_pos_emb"] = recur_pos_emb
                data["recur_state_emb"] = self._normalize_state(recur_state_emb)
                data["recur_mask"] = recur_mask  # 1 ~ max_exec_steps

            elif self.history_config.representation_type == "symbolic":
                pass
            else:
                raise ValueError(
                    f"Not supported representation type: {self.history_config.representation_type}"
                )
        
        
        for key in [
            "static_image_emb",
            "static_pos_emb",
            "static_state_emb",
            "static_mask",
            
            "recur_image_emb",
            "recur_pos_emb",
            "recur_state_emb",
            "recur_mask",
            
            "simple_subgoal",
            "grounded_subgoal",
            "prompt"
        ]:
            if key not in data:
                data[key] = None        

        return data