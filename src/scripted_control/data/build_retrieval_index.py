"""Seed the Turn-0 Episodic Lookup Bank (FAISS + SQLite) from a built scripted dataset.

Reads `meta/scripts_manifest.json` + `meta/episode_index.json` and extracts the Turn-0 visual
embedding from either:
  - cached `features/episode_<g>/token_emb_<exec_start_idx>.npy` (mean-pooled SigLIP 4x4), OR
  - fast RGB grid descriptor from the first execution `.pkl` if `--descriptor-mode rgb` is used.

Strictly respects `--exclude-tasks` so held-out tasks have zero entries on unseen-task splits.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import pickle
from typing import Literal

import numpy as np

from scripted_control.data.build_compact_dataset import decode_rgb_jpeg
from scripted_control.retriever import (
    EpisodicRetriever,
    RetrievalEntry,
    compute_fast_rgb_descriptor,
    pool_siglip_4x4,
)


def build_turn0_retrieval_index(
    dataset_dir: str | pathlib.Path,
    output_store_dir: str | pathlib.Path,
    *,
    descriptor_mode: Literal["siglip_4x4", "rgb"] = "siglip_4x4",
    exclude_tasks: list[str] | None = None,
    policy_version: str = "phase1_sft",
) -> int:
    ds_dir = pathlib.Path(dataset_dir)
    manifest = json.loads((ds_dir / "meta" / "scripts_manifest.json").read_text(encoding="utf-8"))
    ep_index = json.loads((ds_dir / "meta" / "episode_index.json").read_text(encoding="utf-8"))
    excluded = set(exclude_tasks or ())

    # If using rgb mode, map (epis_idx -> first execution sample pkl)
    first_pkl_by_epis: dict[int, pathlib.Path] = {}
    if descriptor_mode == "rgb":
        for pkl_path in sorted((ds_dir / "data").glob("*.pkl"), key=lambda p: int(p.stem)):
            with pkl_path.open("rb") as f:
                sample = pickle.load(f)
            e_idx = int(np.asarray(sample["epis_idx"]).item())
            if e_idx not in first_pkl_by_epis:
                first_pkl_by_epis[e_idx] = pkl_path

    retriever = EpisodicRetriever(output_store_dir)
    added = 0
    for global_epis_str, info in sorted(ep_index.items(), key=lambda kv: int(kv[0])):
        env_id = info["env_id"]
        if env_id in excluded:
            continue
        ep_record = manifest["episodes"].get(info["manifest_key"])
        if ep_record is None:
            continue

        global_epis = int(global_epis_str)
        exec_start = int(info["exec_start_idx"])

        if descriptor_mode == "siglip_4x4":
            feat_path = ds_dir / "features" / f"episode_{global_epis}" / f"token_emb_{exec_start}.npy"
            if not feat_path.exists():
                raise FileNotFoundError(f"Missing SigLIP feature file: {feat_path}")
            feat = np.load(feat_path, allow_pickle=True).item()
            emb = pool_siglip_4x4(feat["image_emb_4x4"])
        else:
            pkl_path = first_pkl_by_epis[global_epis]
            with pkl_path.open("rb") as f:
                sample = pickle.load(f)
            img = decode_rgb_jpeg(sample["image_jpeg"]) if "image_jpeg" in sample else sample["image"]
            emb = compute_fast_rgb_descriptor(img)

        entry = RetrievalEntry(
            entry_id=f"turn0:{info['manifest_key']}",
            env_id=env_id,
            task_goal=ep_record["task_goal"],
            working_script=ep_record["turn0_script"],
            physical_tag="turn0",
            policy_version=policy_version,
            status="verified",
            metadata={
                "primary_construct": ep_record["primary_construct"],
                "stratum_key": ep_record["stratum_key"],
            },
        )
        retriever.add(entry, emb)
        added += 1

    retriever.save()
    retriever.close()
    print(f"Indexed {added} Turn-0 entries ({descriptor_mode}) into {output_store_dir}")
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed Turn-0 FAISS+SQLite retrieval index from compact dataset.")
    parser.add_argument("--dataset-dir", type=str, default="data/robomme_scripted_200")
    parser.add_argument("--output-store-dir", type=str, default="data/robomme_scripted_200/retrieval_index")
    parser.add_argument("--descriptor-mode", choices=["siglip_4x4", "rgb"], default="rgb")
    parser.add_argument("--exclude-tasks", type=str, default="")
    parser.add_argument("--policy-version", type=str, default="phase1_sft")
    args = parser.parse_args()

    build_turn0_retrieval_index(
        args.dataset_dir,
        args.output_store_dir,
        descriptor_mode=args.descriptor_mode,
        exclude_tasks=[t for t in args.exclude_tasks.split(",") if t] or None,
        policy_version=args.policy_version,
    )


if __name__ == "__main__":
    main()
