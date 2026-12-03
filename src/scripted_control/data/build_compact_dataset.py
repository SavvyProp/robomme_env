"""Disk-lean RoboMME dataset builder for Phase 1 Scripted Hierarchical Control.

Reduces uncompressed disk footprint by ~10x compared to the default `build_robomme_dataset.py`:
  - Features (`features/episode_*/token_emb_*.npy`): saves ONLY `image_emb_4x4` (bf16, 16x2048)
    and `state_emb` (fp32, 8) instead of 8x8 + 4x4 + 2x2 + fp32 pos_emb (~66 KB vs ~600 KB/frame).
    `pos_emb_4x4` is computed deterministically in RAM during data loading via `PosEmb3DNumpy`.
  - Samples (`data/*.pkl`): stores JPEG-encoded `image_jpeg` and `wrist_image_jpeg` (~30 KB
    combined vs ~393 KB raw uint8) plus `env_id` and `episode_id` for split hygiene and
    manifest lookup.
  - Stratified 200-episode Option A subset fits in ~8.5 GB total on disk (full 1,600 episodes
    fits in ~66 GB vs ~700 GB default).

Can be run in two ways:
  1. Full build on GPU box (extracts 4x4 SigLIP features + JPEG .pkl + scripts_manifest.json).
  2. `--skip-features` on a CPU-only machine to verify manifest + JPEG .pkl build first.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import pickle
import shutil
import time
from typing import Any

import numpy as np
from PIL import Image

from scripted_control.data.compress_robomme import (
    CompressedEpisode,
    compress_h5_directory,
    write_manifest_and_audit,
)

ACTION_CHUNK_HORIZON = 20


def encode_rgb_jpeg(image: np.ndarray, quality: int = 95) -> bytes:
    """Encode an HxWx3 uint8 RGB array as JPEG bytes."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def decode_rgb_jpeg(jpeg_bytes: bytes) -> np.ndarray:
    """Decode JPEG bytes back to an HxWx3 uint8 RGB numpy array."""
    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _get_action_chunk(ep_grp: Any, idx: int, horizon: int = ACTION_CHUNK_HORIZON) -> np.ndarray:
    chunk: list[np.ndarray] = []
    last_action: np.ndarray | None = None
    for i in range(horizon):
        key = f"timestep_{idx + i}"
        if key in ep_grp:
            action = ep_grp[key]["action"]["joint_action"][()]
            chunk.append(action)
            last_action = action
        else:
            assert last_action is not None
            chunk.append(last_action)
    return np.stack(chunk, axis=0)


def _encode_episode_siglip_4x4(
    images: list[np.ndarray],
    siglip_tokenizer: Any,
    batch_size: int = 64,
) -> np.ndarray:
    """Batch-encode an episode's front RGB frames into `(T, 1, 16, 2048)` bf16/fp16 4x4 tokens."""
    import einops
    import jax
    import jax.numpy as jnp

    from mme_vla_suite.shared.data_utils import pool_tokens_to_size
    from openpi.shared import image_tools

    t_total = len(images)
    outputs: list[np.ndarray] = []
    for start in range(0, t_total, batch_size):
        batch_np = np.stack(images[start : start + batch_size], axis=0)  # (b, h, w, 3)
        batch_jnp = jnp.array(batch_np.astype(np.float32) / 255.0 * 2.0 - 1.0)
        batch_jnp = image_tools.resize_with_pad(batch_jnp, 224, 224)
        batch_jnp = batch_jnp[:, None, ...]  # (b, 1, 224, 224, 3)
        tokens_256 = siglip_tokenizer(batch_jnp)  # (b, 1, 256, 2048)
        pooled_4x4 = pool_tokens_to_size(tokens_256, 16)  # (b, 1, 16, 2048)
        outputs.append(np.asarray(jax.device_get(pooled_4x4)))
    return np.concatenate(outputs, axis=0)  # (T, 1, 16, 2048)


def build_compact_dataset(
    *,
    raw_data_path: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    target_total_episodes: int | None = 200,
    only_tasks: list[str] | None = None,
    exclude_tasks: list[str] | None = None,
    done_window_frames: int = 5,
    reveal_mode: str = "split",
    include_branch_pairing: bool = False,
    compact_4x4_only: bool = True,
    jpeg_rgb: bool = True,
    jpeg_quality: int = 95,
    skip_features: bool = False,
    siglip_batch_size: int = 64,
    overwrite: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Build the compact scripted RoboMME dataset (manifest + JPEG .pkl + 4x4-only features)."""
    import h5py

    raw_dir = pathlib.Path(raw_data_path)
    out_dir = pathlib.Path(output_dir)
    if out_dir.exists():
        if overwrite:
            shutil.rmtree(out_dir)
        else:
            raise FileExistsError(f"{out_dir} already exists; pass --overwrite to replace it.")

    feature_dir = out_dir / "features"
    data_dir = out_dir / "data"
    meta_dir = out_dir / "meta"
    for d in (feature_dir, data_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1) Fast text-only pass: compress + select stratified episodes + write manifest & audit
    t0 = time.perf_counter()
    selected_episodes: list[CompressedEpisode] = compress_h5_directory(
        raw_dir,
        only_tasks=only_tasks,
        exclude_tasks=exclude_tasks,
        target_total_episodes=target_total_episodes,
        done_window_frames=done_window_frames,
        reveal_mode=reveal_mode,  # type: ignore[arg-type]
        include_branch_pairing=include_branch_pairing,
        seed=seed,
    )
    manifest = write_manifest_and_audit(
        selected_episodes,
        meta_dir / "scripts_manifest.json",
        meta_dir / "audit_samples.txt",
    )
    print(
        f"[1/2] Compressed & selected {len(selected_episodes)} episodes in "
        f"{time.perf_counter() - t0:.1f}s -> {meta_dir / 'audit_samples.txt'}"
    )

    # Group selected episodes by task so we open each .h5 once
    selected_by_env: dict[str, list[CompressedEpisode]] = {}
    for ep in selected_episodes:
        selected_by_env.setdefault(ep.env_id, []).append(ep)

    siglip_tokenizer = None
    if not skip_features:
        import jax
        from mme_vla_suite.shared.siglip_tokenizer import SigLipTokenizer

        tok = SigLipTokenizer(inference_batch_size=siglip_batch_size)
        siglip_tokenizer = jax.jit(tok.__call__)

    h5_by_env = {p.stem.split("_")[-1]: p for p in sorted(raw_dir.iterdir()) if p.suffix == ".h5"}

    global_epis_idx = 0
    exec_sample_id = 0
    total_sample_id = 0
    episode_index: dict[str, dict[str, Any]] = {}

    for env_id in sorted(selected_by_env.keys()):
        h5_path = h5_by_env[env_id]
        eps = sorted(selected_by_env[env_id], key=lambda e: e.episode_id)
        print(f"[2/2] Processing {env_id}: {len(eps)} episodes from {h5_path.name}")

        with h5py.File(h5_path, "r") as f:
            for ep in eps:
                ep_grp = f[f"episode_{ep.episode_id}"]
                num_ts = ep.num_timesteps
                exec_start_idx = ep.exec_start_idx

                front_images: list[np.ndarray] = []
                wrist_images: list[np.ndarray] = []
                states: list[np.ndarray] = []
                subgoals_per_step: list[tuple[str, str, str, str]] = []

                last_sg = ("", "", "", "")
                for step_idx in range(num_ts):
                    ts = ep_grp[f"timestep_{step_idx}"]
                    front_images.append(ts["obs"]["front_rgb"][()])
                    wrist_images.append(ts["obs"]["wrist_rgb"][()])
                    joint_state = ts["obs"]["joint_state"][()]
                    gripper_state = ts["obs"]["gripper_state"][()]
                    states.append(np.concatenate([joint_state, gripper_state[:1]], axis=0, dtype=np.float32))

                    if not bool(ts["info"]["is_completed"][()]):
                        last_sg = (
                            ts["info"]["simple_subgoal"][()].decode().lower(),
                            ts["info"]["grounded_subgoal"][()].decode().lower(),
                            ts["info"]["simple_subgoal_online"][()].decode().lower(),
                            ts["info"]["grounded_subgoal_online"][()].decode().lower(),
                        )
                    subgoals_per_step.append(last_sg)

                # Extract & write compact 4x4 SigLIP features (or full if requested)
                ep_feat_dir = feature_dir / f"episode_{global_epis_idx}"
                ep_feat_dir.mkdir(parents=True, exist_ok=True)
                if not skip_features:
                    emb_4x4 = _encode_episode_siglip_4x4(
                        front_images, siglip_tokenizer, batch_size=siglip_batch_size
                    )
                    for step_idx in range(num_ts):
                        feat_dict: dict[str, Any] = {
                            "image_emb_4x4": emb_4x4[step_idx],  # (1, 16, 2048) bf16
                            "state_emb": states[step_idx],       # (8,) fp32
                        }
                        if not compact_4x4_only:
                            # Explicitly compute PosEmb3D only if full format requested
                            from mme_vla_suite.shared.posemb_3d import PosEmb3DNumpy

                            pe = PosEmb3DNumpy(dim=768)
                            feat_dict["pos_emb_4x4"] = pe(np.array([step_idx], dtype=np.int32), 4)
                        np.save(ep_feat_dir / f"token_emb_{step_idx}.npy", feat_dict)

                # Write per-execution-step .pkl files
                for step_idx in range(num_ts):
                    is_demo = step_idx < exec_start_idx
                    total_sample_id += 1
                    if is_demo:
                        continue

                    action_chunk = _get_action_chunk(ep_grp, step_idx, horizon=ACTION_CHUNK_HORIZON)
                    simple_sg, grounded_sg, simple_sg_on, grounded_sg_on = subgoals_per_step[step_idx]

                    frame_dict: dict[str, Any] = {
                        "state": states[step_idx],
                        "actions": action_chunk,
                        "is_demo": np.array([False], dtype=np.bool_),
                        "exec_start_idx": np.array([exec_start_idx], dtype=np.int32),
                        "step_idx": np.array([step_idx], dtype=np.int32),
                        "epis_idx": np.array([global_epis_idx], dtype=np.int32),
                        "env_id": env_id,
                        "episode_id": int(ep.episode_id),
                        "prompt": ep.task_goal,
                        "simple_subgoal": simple_sg,
                        "grounded_subgoal": grounded_sg,
                        "simple_subgoal_online": simple_sg_on,
                        "grounded_subgoal_online": grounded_sg_on,
                    }
                    if jpeg_rgb:
                        frame_dict["image_jpeg"] = encode_rgb_jpeg(front_images[step_idx], quality=jpeg_quality)
                        frame_dict["wrist_image_jpeg"] = encode_rgb_jpeg(
                            wrist_images[step_idx], quality=jpeg_quality
                        )
                    else:
                        frame_dict["image"] = front_images[step_idx]
                        frame_dict["wrist_image"] = wrist_images[step_idx]

                    with (data_dir / f"{exec_sample_id}.pkl").open("wb") as pf:
                        pickle.dump(frame_dict, pf, protocol=pickle.HIGHEST_PROTOCOL)
                    exec_sample_id += 1

                episode_index[str(global_epis_idx)] = {
                    "env_id": env_id,
                    "episode_id": int(ep.episode_id),
                    "manifest_key": f"{env_id}:{ep.episode_id}",
                    "exec_start_idx": exec_start_idx,
                    "num_timesteps": num_ts,
                }
                global_epis_idx += 1

    stats = {
        "execution_samples": exec_sample_id,
        "total_samples": total_sample_id,
        "num_episodes": global_epis_idx,
        "compact_4x4_only": compact_4x4_only,
        "jpeg_rgb": jpeg_rgb,
        "features_computed": not skip_features,
    }
    with (meta_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    with (meta_dir / "episode_index.json").open("w", encoding="utf-8") as f:
        json.dump(episode_index, f, indent=2)

    print(
        f"Done! Built {global_epis_idx} episodes ({exec_sample_id} execution samples) in {out_dir} "
        f"(elapsed {time.perf_counter() - t0:.1f}s)."
    )
    return {"stats": stats, "manifest": manifest}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build disk-lean scripted RoboMME dataset (4x4 SigLIP + JPEG).")
    parser.add_argument("--raw-data-path", type=str, default="data/robomme_data_h5")
    parser.add_argument("--output-dir", type=str, default="data/robomme_scripted_200")
    parser.add_argument("--target-total-episodes", type=int, default=200, help="0 = use all episodes")
    parser.add_argument("--only-tasks", type=str, default="")
    parser.add_argument("--exclude-tasks", type=str, default="")
    parser.add_argument("--done-window-frames", type=int, default=5)
    parser.add_argument("--reveal-mode", choices=["split", "branch"], default="split")
    parser.add_argument("--include-branch-pairing", action="store_true")
    parser.add_argument("--no-compact-4x4", action="store_true")
    parser.add_argument("--no-jpeg-rgb", action="store_true")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--skip-features", action="store_true", help="CPU-only test mode (skips SigLIP)")
    parser.add_argument("--siglip-batch-size", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_compact_dataset(
        raw_data_path=args.raw_data_path,
        output_dir=args.output_dir,
        target_total_episodes=None if args.target_total_episodes <= 0 else args.target_total_episodes,
        only_tasks=[t for t in args.only_tasks.split(",") if t] or None,
        exclude_tasks=[t for t in args.exclude_tasks.split(",") if t] or None,
        done_window_frames=args.done_window_frames,
        reveal_mode=args.reveal_mode,
        include_branch_pairing=args.include_branch_pairing,
        compact_4x4_only=not args.no_compact_4x4,
        jpeg_rgb=not args.no_jpeg_rgb,
        jpeg_quality=args.jpeg_quality,
        skip_features=args.skip_features,
        siglip_batch_size=args.siglip_batch_size,
        overwrite=args.overwrite,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
