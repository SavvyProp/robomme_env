# Scripted Hierarchical Control for RoboMME — Project Design & Implementation Plan

This document captures the research motivation, architectural decisions, repo-specific design tradeoffs, and phased roadmap for implementing **Scripted Hierarchical Control** in this codebase (`mme_vla_suite` + `openpi` + `scripted_control`).

---

## 1. Core Thesis & Motivation

Standard hierarchical Vision-Language-Action (VLA) systems pair a slow frontier Vision-Language Model (**System 2**) with a fast low-level motor policy (**System 1**) that executes one short, atomic subtask at a time (e.g., `pick up the container at <y, x>`).

For example, **Chen et al. (`arXiv:2611.06184`, *Can Astra Solve RoboMME without Breaking the Bank?*)** achieve 79.13% on RoboMME under a frozen simulator clock by combining GPT-6 Astra (System 2), a fine-tuned Qwen3-VL-4B binary completion monitor (System 1.5), and a stateless atomic $\pi_{0.5}$ policy (System 1). Because System 1 has no perceptual memory and only executes single atomic subgoals, the system still requires **~3.63 frontier planner calls per episode** (~80.8s/ep) and an extra fine-tuned 4B VLM monitor running after every action chunk.

**Core Idea:** Instead of passing atomic subgoals to a stateless VLA, pair a **frozen frontier VLM (System 2)** with RoboMME's memory-equipped **`FrameSamp+Modul` $\pi_{0.5}$ (System 1)** through a **compiled semantic script interface** (`Atomic`, `Sequence`, `Repeat`, `Branch`, `WaitUntil`):

1. **Collapse frontier calls toward ~1.0–1.2/episode:** Multi-step sequences, bounded counting loops, and event waits execute locally inside System 1 using its `FrameSamp+Modul` perceptual memory.
2. **Preserve zero-shot transfer to unseen tasks:** Online System 2 uses a single fixed, task-agnostic global prompt with zero RoboMME task heuristics.
3. **Eliminate the separate System 1.5 VLM monitor:** Mid-episode replanning (for active visual reveals and failure recovery) is driven by a tiny built-in **`done_head`** on System 1's Action Expert plus a zero-training **stall/timeout backup trigger**.
4. **Create a clean path to unpaused-clock execution & RL:** Minimizing mid-trajectory frontier calls directly addresses wall-clock latency collapse when moving from frozen-clock evaluation to a live unpaused simulator clock in later phases.

---

## 2. Canonical Script Grammar & RoboMME Coverage

System 2 outputs a bounded 2-level JSON AST (`MacroScript -> list[StepNode] -> AtomicAction`), which a deterministic compiler (`src/scripted_control/compiler.py`) renders into canonical strings. Both offline dataset relabeling and online System 2 inference pass through this exact compiler so System 1 never sees phrasing drift.

| Construct | Canonical Compiled Form | RoboMME Tasks |
| :--- | :--- | :--- |
| **`Atomic`** | `DO: <action>` | Single-step actions, pre-reveal steps, mid-episode recovery |
| **`Sequence`** | `DO: [<step_1> -> <step_2> -> ...]` | `VideoUnmask`, `VideoUnmaskSwap`, `VideoPlaceButton`, `VideoPlaceOrder`, `MoveCube`, `InsertPeg`, `PatternLock`, `RouteStick` |
| **`Repeat`** | `REPEAT <N>: [<body>] THEN: [<end>]` (or nested inside `DO: [...]`) | `BinFill`, `PickXtimes`, `SwingXtimes`, `VideoRepick` |
| **`WaitUntil`** | `DO: [... -> WAIT UNTIL [<event>, count=<N>]: [<action>]]` | `StopCube` |
| **`Branch`** *(optional 1-call mode)* | `IF [<cue>]: [<branch_A>] ELSE: [<branch_B>]` | `ButtonUnmask`, `ButtonUnmaskSwap`, `PickHighlight`, and future RL failure recoveries |

**Why a bounded 2-level AST (`MacroScript` → `StepNode` → `AtomicAction`)?**
* Composable top-level sequences handle tasks with both prefixes and suffixes around loops (e.g., `SwingXtimes`: `pick cube -> REPEAT N: [right -> left] -> put down -> press button`) or pre-wait preparation (`StopCube`: `move to button -> WAIT UNTIL ...`).
* A flat, bounded wire schema avoids recursive `$defs`/union rejections across **both** Gemini (`google-genai` `response_schema`) and OpenAI (`strict: true` Structured Outputs).

---

## 3. Architecture & Key Design Decisions

### 3.1 System 1: `FrameSamp+Modul` $\pi_{0.5}$ + Built-In `done_head`
* **Why `FrameSamp+Modul` fits well:** In `src/mme_vla_suite/models/integration/history_pi0.py` and `history_gemma.py`, the 300M Action Expert attends to the PaliGemma language/vision prefix *and* receives 512-token perceptual history modulation (`MemoryAttention` + `MemoryRMSNorm`) across all 18 layers. This lets System 1 read compiled macro-scripts via `tokenized_prompt` while using 32 evenly sampled past frames (`4×4` tokens + 3D spatiotemporal `PosEmb3D`) to track loop counts, cube passes, and recent visual state.
* **Bridging the repo's perceptual-vs-symbolic split:** In baseline RoboMME, `perceptual-framesamp-modul` ignored subgoal fields and capped `max_token_len` at `64`. We keep `representation_type: perceptual` + `integration_type: modulation` active, raise `max_token_len` to **`256`**, and inject compiled scripts into `prompt` as `Task: <goal>; Script: <compiled_script>`.
* **Built-in `done_head` (SeqVLA-style, `arXiv:2509.14138`):** Rather than training and serving a separate 4B System 1.5 VLM, we attach a single linear head (`nnx.Linear(1024, 1)`) onto the mean-pooled Action Expert hidden states (`suffix_out[:, -action_horizon:]`), trained jointly with:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{flow\_mse}} + \lambda_{\text{done}} \cdot \mathcal{L}_{\text{pos\_weighted\_BCE}}$$
  At inference (`sample_actions_with_done`), `done_prob` is computed on the final denoising step with **zero extra transformer forward passes** and returned alongside `actions` over WebSocket.

### 3.2 Mid-Task Feedback Without a Separate System 1.5 VLM
Eliminating a standalone 4B VLM monitor does **not** restrict the system to 1-turn open-loop execution:
* **Low-level closed-loop control** still runs every 16 steps from fresh front/wrist RGB and updated `FrameSamp` history.
* **High-level mid-episode replanning** is handled by `LocalWakeupMonitor` (`src/scripted_control/triggers.py`), combining patterns from **SeqVLA** (`arXiv:2509.14138`), **Hu et al.** (`arXiv:2606.10267`), **Robo-MLT** (`arXiv:2611.13039`), and **RoboHarness-Zero** (`arXiv:2611.30550`):
  1. **`done_head` hysteresis trigger:** Fires when `done_prob >= threshold` for 2 consecutive chunks (after a cooldown), allowing clean 2-turn handoffs on the 3 active-reveal tasks (`ButtonUnmask`, `ButtonUnmaskSwap`, `PickHighlight`: Turn 0 presses the reveal button(s) with `expects_replan=true`, `done_head` wakes System 2 once with the reveal clip, and Turn 1 emits the remaining full `Sequence`). Across all 16 tasks, clean episodes average **~1.19 calls/episode** (`13×1 + 3×2`) with zero synthetic cross-demo coordinate mismatches.
  2. **Stall & timeout backup triggers:** A zero-training sliding-window check on arm joint spread (`q_t[:7]`) and front-image delta wakes System 2 if the robot stalls or hits a step cap. Crucially, the stall detector is **automatically suppressed during `WAIT UNTIL` scripts** so waiting in `StopCube` never triggers false replans.

### 3.3 System 2: Provider-Agnostic Planner & Optional Turn-0 Retrieval
* **Dual-provider support (`src/scripted_control/planner.py`):** Supports both **Gemini (`google-genai`)** and **OpenAI (`openai`)** via `--args.scripted-provider=gemini|openai`. Sends uniformly subsampled inline JPEG frames (avoiding slow File API upload polling), enforces the strict JSON schema, normalizes all `[0, 1000]` `<y, x>` points to `(256, 256)`, and compiles to canonical text.
* **Optional Turn-0 Episodic Lookup (`src/scripted_control/retriever.py`):** Hybrid FAISS + SQLite bank (with exact NumPy fallback) strictly gated by a cosine similarity threshold (`min_similarity=0.82`), an episode-local `tried_ids` blocklist, and `exclude_envs` isolation for unseen-task splits. Kept behind `--args.use-retrieval` for clean ablations.

### 3.4 Offline Dataset Relabeling & Disk-Lean Option A Pipeline
* **Offline per-family merger vs. online task-agnostic planner:** While online System 2 has zero task-specific logic, the offline dataset relabeler (`src/scripted_control/data/compress_robomme.py`) uses **4 clean family handlers** to translate RoboMME's existing HDF5 `grounded_subgoal` + `is_subgoal_boundary` annotations without brittle heuristics:
  1. **Sequence (8 tasks):** Uses `is_subgoal_boundary` so consecutive identical moves (`PatternLock`) are preserved.
  2. **Repeat (4 tasks):** Strips ordinals (`first/second/...`, `for the Nth time`), folds contiguous repeated blocks generically, and keeps `<y, x>` inside loop bodies *only* when invariant across iterations (e.g., keeping the bin/target/button coords while dropping distinct cube coords in `BinFill`).
  3. **WaitUntil (`StopCube`):** Parses target pass count `N` from `task_goal` and folds `remain static -> press button...`.
  4. **Active Reveal (3 tasks):** Splits after the *last* button-press span (handling 2 buttons in `ButtonUnmaskSwap`, 1 in `ButtonUnmask`/`PickHighlight`) for `done_head` supervision, with optional 50/50 balanced cross-demo `Branch` pairing (`--include-branch-pairing`).
* **Sidecar manifest + suffix supervision:** All compiled scripts and `done_start_step` boundaries live in a ~5–10 MB `meta/scripts_manifest.json`. During SFT (`src/mme_vla_suite/training/dataset.py`), each sample draws ~70% primary scripts and ~30% mid-episode suffix scripts (so recovery replans are in-distribution), labels `done=1` on the last 5 frames of each segment, and applies **multi-point `<y, x>` Gaussian jitter** (fixing the original dataloader's bug where augmentation was skipped whenever `len(matches) > 1`).
* **Disk-lean storage (~10× reduction) & Option A subset:**
  * Default RoboMME preprocessing stores ~650–700 GB uncompressed (`8×8`/`4×4`/`2×2` embeddings + `fp32` `pos_emb` + raw uint8 `.pkl` RGBs).
  * `build_compact_dataset.py` stores **only `image_emb_4x4`** (recomputing `pos_emb_4x4` in RAM via `PosEmb3DNumpy` inside DataLoader workers) and **JPEG-compressed RGBs** in `.pkl`.
  * **Option A (Phase 1 pilot):** 200 stratified episodes (~12–13/task covering every mode and count `N`), fitting in **~8.5 GB** on disk, warm-started via **full fine-tuning at low LR (`2e-5`)** from the released `Yinpei/perceptual-framesamp-modul` checkpoint (`MMEVLAWeightLoader` loads existing weights while freshly initializing `done_head`).

---

## 4. Phased Implementation Roadmap

### Phase 1 (Implemented — Frozen-Clock SFT + `done_head` Pilot)
* **Goal:** Validate macro-script obedience, `done_head` + stall/timeout replanning, and frontier call-count collapse (~1.0–1.3 calls/ep vs. 3.63 in `arXiv:2611.06184`) on the standard RoboMME test split under a frozen simulator clock.
* **Status:** All code, compact preprocessor, full-FT warm-start config (`mme_vla_suite_scripted`), frozen-clock eval harness, GPU launch scripts, and CPU unit tests (`tests/test_phase1_scripted.py`) are built and passing locally.
* **Key Ablations to Run on GPU Machine:**
  1. Vanilla `perceptual-framesamp-modul` baseline (0 S2 calls).
  2. Phase 1 scripted (`--args.pure-one-turn`, strictly 1.00 S2 calls/ep).
  3. Phase 1 scripted with `done_head` + stall/timeout triggers (Gemini and/or OpenAI).
  4. `+ Turn-0 retrieval` (`--args.use-retrieval`).

### Phase 1.5 (Scaling & Unseen-Task Generalization)
* **Full-data scaling:** Re-run `build_compact_dataset.py` with `TARGET_EPISODES=0` (all 1,600 demos, ~66 GB with `4×4` + JPEG) once Option A validates the pipeline.
* **Leave-One-Task-Out Unseen Transfer Split:** Train on 12 seen tasks (3 per memory suite) using `--exclude-tasks=...` and evaluate cold on the 4 held-out tasks with zero held-out entries in the retrieval bank.
  * *Important hygiene rule:* For the unseen split, initialize from **`pi05_base`** (not `perceptual-framesamp-modul`, which was already trained on all 16 tasks).
* **Optional Counterfactual Hinge Loss:** Add a contrastive flow-matching margin on decision-critical frames (corrupting target/count/branch in the script) if evaluation shows System 1 ignoring script instructions in favor of visual priors.

### Phase 2 (Unpaused-Clock Runtime + RL Co-Evolution & Best-of-$K$ Critic)
1. **Unpaused-Clock Runtime & Anti-"Phantom Progress" Guard:**
   * Decouple ManiSkill `env.step()` from async System 2 API calls (stepping `hold_still = current_robot_state` during S2 latency).
   * Freeze `MME_VLA_Policy.step_idx` and skip `MemoryBuffer.add_buffer()` during `hold_still` waits so idle frames never dilute `FrameSamp`'s 32-frame temporal window or distort `PosEmb3D` timestamps.
2. **Multi-Script Proposals & Local Learned Critic $V(o_t, p_t, z)$:**
   * Prompt System 2 for $K = 3\text{--}4$ diverse candidate scripts per wake-up.
   * Train an ensemble critic $V(o_t, p_t, z)$ fusing current RGB (or 2-frame retry delta), 8-D proprioception `p_t` (available from `env_runner` even though base `FrameSamp+Modul` currently sets `use_state_emb: false`), and candidate script `z` on empirical returns $R_t = \gamma^{T-t}\cdot\text{Success} - \lambda\cdot(\text{remaining S2 calls})$. Running the critic as a standalone PyTorch module on the client GPU avoids JAX FSDP complexity.
3. **System 1 RL via RECAP / Advantage-Conditioned Flow Matching:**
   * Slice harvested multi-turn episodes at every System 2 wake-up into 1-turn segments.
   * *Repo-specific note:* `HistoryPi0` in `mme_vla_suite` is a pure JAX flow-matching model without an autoregressive LM decoding head. Use **RECAP / advantage-conditioned flow matching** (conditioning System 1 on quantized advantage/return tokens or advantage-weighted flow MSE mixed with SFT replay) rather than text-token GRPO (which would first require adding and supervising an autoregressive LM head).
   * Optionally add simulator state-snapshot replay after verifying serialization of both ManiSkill physics state and `robomme_benchmark`'s Python-side task state trackers.
4. **Memory-Policy Synchronization:**
   * Promote only verified successful segments into the retrieval bank and call `EpisodicRetriever.mark_policy_outdated(new_policy_version)` whenever a new System 1 checkpoint is adopted.

---

## 5. Repository Code Map & GPU Execution Commands

| Component | Path |
| :--- | :--- |
| Reference Phase 1 hyperparameters | `configs/phase1_scripted.yaml` |
| AST schema, compiler, prompt, dual planner, retriever, triggers | `src/scripted_control/{schema,compiler,global_prompt,planner,retriever,triggers}.py` |
| 4-family merger, compact builder, Turn-0 indexer | `src/scripted_control/data/{compress_robomme,build_compact_dataset,build_retrieval_index}.py` |
| System 1 `done_head`, `max_token_len=256`, `PosEmb3DNumpy`, JPEG/manifest loader | `src/mme_vla_suite/` + `scripts/train.py` |
| Frozen-clock eval + `ScriptedFrontierPredictor` | `examples/robomme/{subgoal_predictor,eval}.py` |
| CPU unit test suite (11 tests covering all 16 tasks) | `tests/test_phase1_scripted.py` |
| Turnkey GPU build / train / eval scripts | `scripts/{build,train,eval}_scripted_phase1*.sh` |

### Quick-Start on the GPU Machine
```bash
# 1. Verify tests locally
python3 -m pytest tests/test_phase1_scripted.py -v

# 2. Build compact ~8.5 GB stratified 200-episode dataset + audit report
CUDA_VISIBLE_DEVICES=0 bash scripts/build_scripted_phase1_data.sh
cat data/robomme_scripted_200/meta/audit_samples.txt

# 3. Full fine-tuning warm-started from perceptual-framesamp-modul
WANDB_API_KEY=... bash scripts/train_scripted_phase1.sh

# 4. Frozen-clock evaluation (Gemini or OpenAI)
PROVIDER=gemini GEMINI_API_KEY=... bash scripts/eval_scripted_phase1.sh
PROVIDER=openai OPENAI_API_KEY=... MODEL_NAME=gpt-4o bash scripts/eval_scripted_phase1.sh
```
