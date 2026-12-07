# Motion-Aware Kinematic Graphs for Cross-Embodiment Motif Learning

Abstract: Preview Image. 

## Table of Contents

1. [Installation](#0-installation)
2. [Data preparation](#1-data-preparation): [ManiSkill](#11-maniskill), [robomimic](#12-robomimic), [Real-robot data](#13-real-robot-data)
3. [Method](#2-method): [Overview](#21-overview), [Additional data](#22-additional-data-kinematic-graphs-joint-trajectories-calibration)
4. [Training & evaluation](#3-training--evaluation): [ManiSkill](#31-maniskill), [robomimic](#32-robomimic), [Real robots](#33-real-robots), [Perception steering](#34-perception-steering)
5. [Pretrained checkpoints](#4-pretrained-checkpoints)
6. [Baseline training: GR00T N1.5](#5-baseline-training-gr00t-n15)
7. [Repository layout](#repository-layout), [Troubleshooting](#troubleshooting), [Acknowledgements](#acknowledgements)

## 0. Installation

|               |                                                                                   |
| ------------- | --------------------------------------------------------------------------------- |
| OS            | Linux x8664                                                                       |
| Python / CUDA | Python 3.10.16, PyTorch 2.6.0 + CUDA 12.4, NVIDIA driver >= 550                   |
| GPU           | one GPU with >= 24 GB (developed on an A100-80GB)                                 |
| CPU           | >= 24 cores recommended: the benchmarks run 3 simulator workers                   |
| Disk          | ManiSkill about 25 GB of data, robomimic about 40 GB, about 3 GB per training run |

**Main environment** (data processing, training, benchmarks):

```bash
git clone <repo-url> && cd <repo>
bash scripts/setup_env.sh        # conda env kgraph, packages, ManiSkill fork + patch, robot assets, pretrained weights
conda activate kgraph
bash scripts/check_setup.sh      # imports, fork, assets, pretrained weights, GPU and rendering
```

`scripts/setup_env.sh` can be run again safely. It creates the env `kgraph`, clones the ManiSkill fork `https://github.com/Johnathan218/ManiSkill.git` at `52e1eb21dbe1fee29d18df223dc913d06b043481` into `../ManiSkill`, and downloads the xArm6 and WidowX AI assets. It also caches the pretrained encoders: T5-base, DINOv2 ViT-B/14, Depth-Anything-V2 metric, plus OWLv2 and SAM for the optional `--detector owlv2`. The fork is ManiSkill 3.0.0b21 plus the `*_wristcam` robots and motion-planning solutions for the xArm6 and WidowX AI.

Variables: `CONDA_ENV` (`kgraph`), `MANISKILL_ROOT` (`../ManiSkill`), `MS_ASSET_DIR` (`~/.maniskill`), `MS_COMMIT`, `SKIP_PRETRAINED=1`, `SKIP_DETECTOR=1`. On an offline machine, copy `~/.cache/huggingface/hub` and `~/.cache/torch/hub` from a machine with internet access and set `HF_HUB_OFFLINE=1`.

**robosuite environment** (robomimic data generation and simulator):

```bash
bash scripts/setup_robosuite_env.sh
```

MimicGen needs robosuite 1.4.1 and MuJoCo 2.3.2, which cannot share an env with the main packages. The script creates the env `robosuite` with OSMesa rendering and robomimic 0.3.0 (three small compatibility patches). It clones MimicGen (`c0fbff22ba40060f05a917a80817f3f5c20731e7`) into `../mimicgen` and runs a headless render test of the four arms. The robomimic benchmark driver finds this env next to the main one; otherwise set `SIM_PYTHON`. Variables: `SIM_ENV`, `MIMICGEN_ROOT`, `MIMICGEN_COMMIT`.

**GR00T environment** (only for the baseline): `bash scripts/setup_gr00t_env.sh`, see [Baseline training](#5-baseline-training-gr00t-n15).

ManiSkill rendering uses the CPU renderer lavapipe, so the pixels do not depend on the GPU. `scripts/prepare_data.sh` and the ManiSkill benchmark stop unless `VK_FALLBACK_ROOT` or `VK_ICD_FILENAMES` selects lavapipe; see [Troubleshooting](#troubleshooting) to install it, with or without root. Rendering on the host GPU is a separate protocol (`HOST_RENDERER=1`).

## 1. Data preparation

Every pipeline writes a LeRobot v2.1 dataset per robot (`demo_data/<benchmark>/lerobot/<robot>`). This is all a standard visuomotor policy needs, for example the [GR00T baseline](#5-baseline-training-gr00t-n15). The remaining steps add what the method needs (primitive labels, joint trajectories, a frame cache) and write `processed/` and `frame_cache/`.

### 1.1 ManiSkill

Three robots and six tasks, all with a wrist camera and a third-view camera:

| Robot (`robot_uids`) | Transfer tasks (K demos) | Seen tasks (50 demos) |
| --- | --- | --- |
| Franka Panda (`panda_wristcam`) | PushCube, PlaceSphere | PullCube, LiftPegUpright, PickCube, StackCube |
| UFactory xArm6 + Robotiq (`xarm6_robotiq_wristcam`) | PullCube, LiftPegUpright | PushCube, PlaceSphere, PickCube, StackCube |
| WidowX AI (`widowxai_wristcam`) | PickCube, StackCube | PushCube, PlaceSphere, PullCube, LiftPegUpright |

```bash
export MANISKILL_ROOT=$PWD/../ManiSkill
export VK_FALLBACK_ROOT=<dir>/root               # no-root lavapipe; with a system lavapipe: export VK_ICD_FILENAMES=<lvp_icd json>
bash scripts/prepare_data.sh                     # each step is skipped when its output exists
```

| Step                 | Script                                                                         | Output under `demo_data/maniskill/`                                                      |
| -------------------- | ------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| 1 generate           | ManiSkill motion planner (`mani_skill/examples/motionplanning/<robot>/run.py`) | `source/h5/<robot>/<task>/`: 50 successful demos per robot-task pair                     |
| 2 replay             | `mani_skill/trajectory/replay_trajectory.py -o rgb -c pd_ee_delta_pose`        | 256x256 third-view + wrist images, joint positions, TCP pose, delta end-effector actions |
| 3 convert            | `data/process/maniskill_to_lerobot.py`                                         | `lerobot/<robot>`: state = TCP pose (position, quaternion wxyz) + gripper                |
| 4 canonicalize       | `data/process/trajectory_canonicalization.py`                                  | `build/canonical/<robot>`: actions relative to the first frame                           |
| 5 segment            | `data/process/segment_primitives.py`                                           | `build/prim/segments.json`: rule-based motion segments                                   |
| 6 label              | `data/process/label_primitives.py`                                             | `build/prim/<robot>`: per-frame primitive labels                                         |
| 7 joint trajectories | `data/process/append_qpos.py`                                                  | `processed/<robot>`: adds `action.qpos`                                                  |
| 8 frame cache        | `data/process/prextract_frames.py`                                             | `frame_cache/<robot>`: decoded frames for training                                       |

The script ends with a summary per robot. Variables: `RAW`, `NUM_TRAJ` (50), `NUM_PROCS` (10), `REPLAY_ENVS` (10), `ROBOTS`, `TASKS`, `CACHE_WORKERS` (12), `REBUILD_GRAPHS`. To use demos generated elsewhere, put them at `$RAW` in the same layout; steps 1-2 are then skipped.

**A new task or robot.**

* Add a motion-planning solution to the ManiSkill fork (`mani_skill/examples/motionplanning/<robot>/`) and pass the robot and the task id with `ROBOTS` / `TASKS`.
* Add the instruction to `TASK_DESCRIPTIONS` in `data/process/maniskill_to_lerobot.py`; otherwise the task id is used as the instruction.
* For a new robot, add its gripper columns of `obs/agent/qpos` to `gripper_idx` in `scripts/prepare_data.sh` (Panda `7,8`, xArm6 `6`, WidowX AI `6,7`).
* The benchmark driver reads instructions, gripper columns and gripper ranges from `eval/maniskill_spec.json`.
* For the method, also add the robot to [the kinematic graphs](#22-additional-data-kinematic-graphs-joint-trajectories-calibration).

### 1.2 robomimic

Lift, PickPlaceCan and NutAssemblySquare in robosuite. The target robot is the Franka Panda with the first K = 50 of the 200 robomimic proficient-human demos per task. The source robots IIWA, UR5e and Kinova3 each get 100 MimicGen demos per task, generated from the Panda demos. Run from the main env; the script switches to the robosuite env for the simulator steps:

```bash
bash scripts/prepare_robomimic_data.sh           # each step is skipped when its output exists
```

| Step                                                                          | Env       | Output under `demo_data/robomimic/`          |
| ----------------------------------------------------------------------------- | --------- | -------------------------------------------- |
| 1 download robomimic PH (low-dim)                                             | robosuite | `source/robomimic/<task>_ph_low_dim.hdf5`    |
| 2 render the Panda demos at 256x256 (agentview, eye-in-hand)                  | robosuite | `source/robomimic/<task>_ph_256.hdf5`        |
| 3 MimicGen for IIWA, UR5e, Kinova3 (`data/process/robomimic/mimicgen_run.py`) | robosuite | `source/mimicgen/rs_<arm>_<task>_256.hdf5`   |
| 4 ManiSkill trajectory layout (`data/process/robomimic/to_maniskill_h5.py`)   | main      | `source/h5/`, `source/h5_qpos/`              |
| 5 convert (`pipeline.py to_lerobot`)                                          | main      | `lerobot/<robot>`, `meta/gripper_range.json` |
| 6-9 canonicalize, segment + label, joint trajectories, frame cache            | main      | `processed/<robot>`, `frame_cache/<robot>`   |

The robot keys are `rs_panda`, `rs_iiwa`, `rs_ur5e` and `rs_kinova3`. MimicGen ships no task configs for Lift and PickPlaceCan; `data/process/robomimic/mimicgen_ext.py` adds them. Variables: `SIM_ENV`, `MAIN_ENV`, `N_PANDA` (200), `N_GEN` (100), `PH_DIR` (an existing robomimic download), `CACHE_WORKERS`.

### 1.3 Real-robot data

Record every demonstration at one fixed rate (20 Hz in the benchmarks) and write one HDF5 file per robot and task, in the ManiSkill trajectory layout that the pipelines read:

```plaintext
demo_data/real/source/h5/<robot>/<task>/motionplanning/trajectory.rgb.pd_ee_delta_pose.physx_cpu.h5
  traj_<i>/
    actions                               [T, 7]     3 position, 3 rotation, 1 gripper command (delta end-effector)
    obs/extra/tcp_pose                    [T+1, 7]   TCP position + quaternion wxyz, robot base frame
    obs/extra/gripper_width               [T+1, 1]   gripper opening
    obs/sensor_data/third_view_camera/rgb [T+1, 256, 256, 3] uint8
    obs/sensor_data/hand_camera/rgb       [T+1, 256, 256, 3] uint8
    success                               [T]        last entry true for a successful demo
    obs/agent/qpos                        [T+1, dof] joint positions incl. gripper joints   (method only)
    env_states/actors/<object>            [T+1, 7]   object pose, position + quaternion wxyz (method only)
```

Then describe the robots and tasks in a spec file (copy `config/real/spec_example.json`: instruction per task, gripper range per robot) and convert:

```bash
python data/process/real/pipeline.py config/real/my_spec.json to_lerobot     # -> demo_data/real/lerobot/<robot>
```

This LeRobot dataset is enough for the [GR00T baseline](#5-baseline-training-gr00t-n15). Compute the TCP pose by forward kinematics from the robot's URDF, so that recording and deployment use the same TCP. Keep the cameras, resolution and control rate the same at deployment. The method needs the two extra signals marked above and a one-time calibration; see [2.2](#22-additional-data-kinematic-graphs-joint-trajectories-calibration) and [`docs/REAL_ROBOT.md`](docs/REAL_ROBOT.md).

## 2. Method

### 2.1 Overview

| Stage | Model | What it learns |
| --- | --- | --- |
| 1 | Graph-routed motif tokenizer (`model/stage1_graph.py`) | Discrete action motifs. Each robot is a kinematic graph whose nodes and edges also encode the joint trajectories inside the window; the graph routes every motif token to the codebook. |
| 2 | Motif predictor (`model/stage2_3.py`) | Predicts the motif tokens from images and language, on top of the frozen stage-1 tokenizer. |
| 3 | E-LoRA policy (`model/stage3_elora.py`) | Flow-matching action head conditioned on the predicted motifs, with embodiment-specific LoRA updates selected through the kinematic graph, and geometry tokens from the wrist view (`model/geometry_tokens.py`). |

At test time, perception steering ([3.4](#34-perception-steering)) can move the predicted end-effector path towards the target object located in the robot's own cameras. Nothing is trained for this.

Main settings (`config/models/model_graph_elora_geod.yaml`): codebook size 128, model dim 256, graph MPNN with 3 layers and hidden size 128, temporal node features of size 32, E-LoRA rank 4 on the DiT feed-forward layers, 16-layer DiT action head with 4 inference steps and a 16-action horizon.

### 2.2 Additional data: kinematic graphs, joint trajectories, calibration

Compared with a standard policy, the method needs:

| Item | Used by | Source |
| --- | --- | --- |
| Joint positions of every joint, gripper joints included, per frame | stage 1 (`action.qpos`) | simulator / robot encoders; training only, not needed at deployment |
| Object pose per frame | primitive labels (steps 5-6) | simulator / marker or pose tracking; or label the primitives by hand ([`docs/REAL_ROBOT.md`](docs/REAL_ROBOT.md)) |
| Kinematic graph and joint layout per robot | stage 1 | built from the URDF (copies in `assets/urdf/`): `assets/kinematic_graphs/<robot>.json`, `qpos_layout.json` |
| Wrist-camera intrinsics and hand-eye transform, table height | geometry tokens, steering | `assets/wrist_camera/*.json` (`intrinsic_cv`, `T_tcp_cam_cv`), `plane_z` |

The graphs and camera files of the benchmark robots are included: ManiSkill `{panda,xarm6,widowxai}.json` (15 / 21 / 12 nodes), robosuite `rs_{panda,iiwa,ur5e,kinova3}.json`, `wrist_cameras.json` and `wrist_cameras_rs.json`. To rebuild and compare them:

```bash
REBUILD_GRAPHS=1 bash scripts/prepare_data.sh    # ManiSkill: writes demo_data/maniskill/build/graph_rebuild, prints identical / DIFFERS
python eval/check_graph_nodes.py                 # samples nodes of each graph and checks them against the URDF
# robosuite (robosuite env, PYTHONPATH=$PWD)
python data/process/robomimic/build_kinematic_graphs.py --out <dir>
python data/process/robomimic/build_qpos_layout_rs.py --graph_dir <dir> --layout <dir>/qpos_layout.json
python data/process/robomimic/wrist_camera_calib.py --out <dir>/wrist_cameras_rs.json
```

A new robot also needs an embodiment tag (`data/embodiment_tags.py`), data configs with the suffixes `_rel`, `_rel_prim`, `_rel_prim_q`, `_rel_prim_geo` (`data/data_config.py`) and an entry in a dataset yaml with its K-shot table (`config/dataset/`). [`docs/REAL_ROBOT.md`](docs/REAL_ROBOT.md) walks through all of it.

## 3. Training & evaluation

Training runs three stages: stage 1 for 20 epochs (effective batch 8 x 16), stage 2 for 30 epochs (8 x 16), and stage 3 for 60 epochs (16 x 4), all with seed 42. Each benchmark has a chain script that trains the three stages and runs the benchmark. Each stage resumes from its `last.pth` and is retried up to `MAX_TRIES` times, `WAIT` seconds apart. After an interruption, run the same command again: finished stages are skipped. `CHAIN_DONE` or `CHAIN_FAILED` in the run folder marks the end.

The benchmark protocol is the same everywhere: a policy seed of 7 with a SHA-256 seed per request, 4 denoising steps, and the whole 16-action chunk executed per prediction at 20 Hz with 256x256 cameras. The first prediction of every pair is repeated to check that it reproduces exactly. Each benchmark writes `<out>/SUMMARY.json` with per-pair and total successes, plus one result file, an episode journal and a per-step trace per pair.

### 3.1 ManiSkill

Each robot sees K demonstrations (K = 1, 3, 5, 10, 50) of its two transfer tasks and 50 of every other task. **Transfer** = 6 transfer pairs x 50 episodes (300); **Global** = all 18 pairs x 50 episodes (900). Environment seeds 2025-2074, `pd_ee_delta_pose` control.

```bash
K=5 GPU=0 bash scripts/train_chain.sh                                                  # one K: stages 1-3, Transfer plain + steered
KS="1 3 5 10 50" GPU=0 nohup bash scripts/run_experiment.sh >> runs/sweep.log 2>&1 &   # all K, Transfer + Global, result table
```

Output: `runs/tgraph_k<K>/{outputs_stage1,outputs_stage2,outputs_stage3_elora_geod}` and `eval_results/tgraph_k<K>{,_steer,_global,_global_steer}`. Variables: `K`, `GPU`, `OUT`, `NAME`, `GLOBAL` (1 adds Global), `MAX_TRIES` (8), `WAIT` (600), `CONDA_SH` + `CONDA_ENV`, `S1_EXTRA` / `S3_EXTRA` (extra Hydra overrides).

Evaluating a checkpoint by hand:

```bash
CKPT=runs/tgraph_k5/outputs_stage3_elora_geod/epoch_0060.pth
python eval/run_percept_steering.py --ckpt $CKPT --name tgraph_k5       --out eval_results/tgraph_k5       --steer 0
python eval/run_percept_steering.py --ckpt $CKPT --name tgraph_k5_steer --out eval_results/tgraph_k5_steer --steer 1.0
python eval/run_percept_steering.py --ckpt $CKPT --name tgraph_k5_global --out eval_results/tgraph_k5_global --steer 0 \
  --all-pairs --reuse tgraph_k5          # Global; --reuse copies the 6 transfer pairs of a finished run
```

Options: `--episodes` (50), `--pairs 0 3`, `--workers` (3), `--policy-seed` (7), `--retries`, `--step-limit` (smoke tests).

Running the three stages by hand

From the repository root with `PYTHONPATH=$PWD`:

```bash
python src/train_stage_1_graph.py --config-name train_stage1_graph dataset=dataset_maniskill_prim_q K=5 seed=42 \
  output_dir=runs/tgraph_k5/outputs_stage1 train.epochs=20 train.grad_accum_steps=16 batch_size=8 \
  dataset.drop_video=true num_robots=3 tasks_num=6 \
  models.stage1.hard_training=true models.stage1.graph_temporal=true +train.resume_from=auto

python src/train_stage_2.py dataset=dataset_maniskill_prim_q +K=5 seed=42 output_dir=runs/tgraph_k5/outputs_stage2 \
  models.stage2.vq_vae_ckpt=runs/tgraph_k5/outputs_stage1/epoch_0020.pth \
  train.epochs=30 train.grad_accum_steps=16 batch_size=8 tasks_num=6 +train.resume_from=auto

python src/train_stage_3.py dataset=dataset_maniskill_prim_q dataset.data_config_suffix=_geo \
  models=model_graph_elora_geod +K=5 seed=42 output_dir=runs/tgraph_k5/outputs_stage3_elora_geod \
  models.stage2.vq_vae_ckpt=runs/tgraph_k5/outputs_stage1/epoch_0020.pth \
  models.stage3.mkl_ckpt=runs/tgraph_k5/outputs_stage2/epoch_0030.pth \
  train.epochs=60 train.grad_accum_steps=4 train.ckpt_interval=60 batch_size=16 dataset.num_workers=10 tasks_num=6 \
  models.stage1.graph_temporal=true +train.resume_from=auto
```

Stages 1-2 read the joint trajectories (`data_config_suffix=_q`, the dataset default); stage 3 reads the raw TCP pose for the geometry tokens (`_geo`). `scripts/train_chain_robomimic.sh` lists the robomimic overrides.



### 3.2 robomimic

The Panda with K = 50 demos per task, plus the MimicGen demos of IIWA, UR5e and Kinova3. The benchmark runs the Panda on the three tasks, 150 episodes each (450): episode seeds 2025-2174, horizon 400 steps, `OSC_POSE` delta control.

```bash
K=50 GPU=0 bash scripts/train_chain_robomimic.sh      # stages 1-3, then the benchmark plain and steered
```

This uses the four robosuite graphs, `wrist_cameras_rs.json`, a table plane at z = 0.8 and 16 embodiment slots. Output: `runs/robomimic_k<K>/`, `eval_results/robomimic_k<K>{,_steer}`. By hand:

```bash
CKPT=runs/robomimic_k50/outputs_stage3_elora_geod/epoch_0060.pth
python eval/run_percept_steering_rs.py --ckpt $CKPT --name robomimic_k50 --out eval_results/robomimic_k50 --steer 0 --episodes 150
```

Each worker starts `eval/robosuite_sim_server.py` in the robosuite env and talks to it over a unix socket. The simulator is built from the `env_args` of the robomimic hdf5, with the arm swapped per pair. Success is robosuite's `_check_success()`. `--all-pairs` runs all four arms, and `--targets` sets which pairs count as K-shot targets in the summary.

### 3.3 Real robots

[`docs/REAL_ROBOT.md`](docs/REAL_ROBOT.md) is the step-by-step guide:

1. Write the trajectory files of [1.3](#13-real-robot-data).
2. Run the spec-driven adapter (`data/process/real/pipeline.py`: `graphs`, `to_lerobot`, `segment`, `label`, `qpos`).
3. Register the robots ([2.2](#22-additional-data-kinematic-graphs-joint-trajectories-calibration)).
4. Train the same three stages with your dataset yaml and calibration (`geometry_cfg.calib`, `plane_z`).
5. Deploy with `experiment/inference_wrapper.py`. It loads the stage-3 checkpoint and normalizes observations with the checkpoint's `experiment_cfg/metadata.json`. It returns a chunk of 16 actions in the units of the recorded actions.

The robot-side control loop is not part of this repository. On hardware, steering works best with the text-prompted detector (`--detector owlv2`, `eval/object_locator.py`) or with colour thresholds tuned to the objects and lighting.

### 3.4 Perception steering

With `--steer k > 0`, the target object is located from the robot's own cameras before each chunk is executed. Colour segmentation finds it, then a ray / known-height plane intersection from the calibrated wrist camera or the fixed third-view camera gives its position. The chunk's planned xy endpoint is moved towards it with gain k over its first steps. While the gripper is open the target is the approach point; while it holds an object, the place point.

* ManiSkill: grasp targets for PlaceSphere, StackCube and PickCube, the contact line for PushCube and PullCube, across the peg axis for LiftPegUpright.
* robomimic: approach steering on Lift (handed back to the policy within 6 cm height / 2 cm of the object), a place servo towards the bin on PickPlaceCan, no steering on NutAssemblySquare.

On ManiSkill you can swap the detector and the depth source; the defaults produced the reported results:

* `--detector color` (default) or `owlv2`: an OWLv2 box from a text prompt, refined by box-prompted SAM.
* `--depth plane` (default) or `da2`: Depth-Anything-V2 metric depth.

## 4. Pretrained checkpoints

The ManiSkill checkpoints for K = 1, 3, 5, 10, 50 are on Hugging Face at [G7xHp2Qv/GRAFT](https://huggingface.co/G7xHp2Qv/GRAFT). Download them into `weights/`:

```bash
hf download G7xHp2Qv/GRAFT --local-dir weights      # older huggingface_hub: huggingface-cli download
```

```plaintext
weights/maniskill/k<K>/
  outputs_stage1/             epoch_0020.pth, config.json         stage-1 tokenizer (its config defines the architecture)
  outputs_stage2/             epoch_0030.pth, config.json         stage-2 motif predictor
  outputs_stage3_elora_geod/  epoch_0060.pth, config.json         stage-3 policy
                              experiment_cfg/metadata.json        per-robot normalization statistics
```

```bash
python eval/run_percept_steering.py --ckpt weights/maniskill/k5/outputs_stage3_elora_geod/epoch_0060.pth \
  --name released_k5 --out eval_results/released_k5 --steer 0          # --steer 1.0 for the steered numbers
```

Keep the three folders side by side. The stage-3 config records the stage-1 and stage-2 checkpoints; when those paths do not exist, `experiment/inference_wrapper.py` looks for them next to the stage-3 folder. Always use the `metadata.json` that ships with a checkpoint: the statistics depend on the exact demonstrations, and statistics from other demonstrations make the policy send wrong actions. The benchmarks run in simulation and read no dataset.

**Config strictness.** The model code accepts the released class names and options only: an unknown class name raises `ValueError` and an unknown option raises `TypeError`, so nothing is dropped silently. The `config.json` beside each checkpoint is the one used; the `cfg` stored inside a `.pth` file is not read.

**Reproducibility.** Fixed: the data pipelines, the K-shot selection, all seeds (training 42, environments 2025 onwards, policy 7, MimicGen 1), the optimizer and schedules, the benchmark protocols, the software renderer (lavapipe is required; each benchmark manifest and per-pair result records the ICD file, the library hash, the Vulkan device and the package versions under `renderer`), the pinned packages and the ManiSkill and MimicGen commits. Not bit-exact:

* regenerated demonstrations (motion-planning and MimicGen success depend on the host);
* some CUDA kernels;
* renderer library versions.

Expect results within the usual seed-to-seed spread.

## 5. Baseline training: GR00T N1.5

[`docs/BASELINE_TRAINING.md`](docs/BASELINE_TRAINING.md) fine-tunes NVIDIA's GR00T N1.5 on the datasets of [Data preparation](#1-data-preparation), or on your own LeRobot data. It evaluates the result on the same benchmarks and covers:

* the GR00T environment;
* the data format and data config;
* picking robots, tasks and episodes;
* fine-tuning options (full, frozen parts, LoRA, several GPUs);
* simulation benchmarks through a policy server;
* deployment on a robot.

```bash
bash scripts/setup_gr00t_env.sh
BENCH=maniskill K=5 GPU=0 bash scripts/train_gr00t_baseline.sh      # subset -> fine-tune per robot -> benchmark
```

## Repository layout

```plaintext
assets/          kinematic graphs + joint layout, wrist-camera calibration
config/          Hydra configs: train_stage{1_graph,2,3}.yaml, dataset/, models/, optim/, real/ (spec example)
data/            datasets, transforms, data configs, embodiment tags; process/ = data pipelines (robomimic/, real/)
model/           stage 1 (graph-routed tokenizer), stage 2 (motif predictor), stage 3 (E-LoRA policy), modules/
src/             training entry points of the three stages
eval/            benchmark drivers (ManiSkill, robomimic), steering locator, graph check, remote-policy client
experiment/      inference wrapper (checkpoint loading, normalization, action decoding)
baselines/gr00t/ GR00T N1.5 data config, subset tool, fine-tuning launcher, policy server
scripts/         environment setup, data preparation, training chains
docs/            REAL_ROBOT.md, BASELINE_TRAINING.md
```

## Troubleshooting

**Software Vulkan renderer.** ManiSkill demo replay and the ManiSkill benchmark render on the CPU with Mesa lavapipe.

* With root: `apt install libvulkan1 mesa-vulkan-drivers`, then `export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`.
* Without root: `bash scripts/vulkan_lavapipe_noroot.sh <dir>`, then `export VK_FALLBACK_ROOT=<dir>/root`.

Keep one of the two variables exported in the shell that runs the commands. `scripts/prepare_data.sh`, `scripts/train_chain.sh` and `eval/run_percept_steering.py` read it, check that the ICD file is lavapipe, and set `MS_RENDER_BACKEND=pci:0` and the library path themselves (`scripts/renderer_env.sh`). They stop with an error when neither variable is set. `scripts/check_setup.sh` runs in its own shell and exports nothing to yours.

**Host renderer (separate protocol).** `HOST_RENDERER=1` (or `--host-renderer` for the benchmark driver) renders on whatever Vulkan device the host has, usually the GPU. The pixels differ slightly from lavapipe, so the demonstrations, the trained models and the benchmark numbers are not those of the reference protocol. The results record `"renderer": {"protocol": "host", ...}`, and `--reuse` refuses to mix the two protocols.

**Time on one A100.** ManiSkill, per K:

* training: stage 1 6.5 h, stage 2 3 h, stage 3 15-17 h;
* Transfer benchmark: 1.4 h plain + 1.1 h steered;
* Global benchmark: 2.2 h + 2.2 h.

robomimic: stage 1 about 3 h, stage 2 about 5 h, stage 3 about 1 day, benchmark under 1 h per run. Data generation takes a few hours on CPU for each benchmark.

## Acknowledgements

Parts of this code are derived from MIT-licensed code (see `LICENSE`) and from the GR00T data and action-head code (NVIDIA, Apache-2.0; see the headers of the respective files). We also thank the authors of UniVLA, [GR00T](https://github.com/NVIDIA/Isaac-GR00T), [ManiSkill 3](https://github.com/haosulab/ManiSkill), [robosuite](https://github.com/ARISE-Initiative/robosuite), [robomimic](https://github.com/ARISE-Initiative/robomimic) and [MimicGen](https://github.com/NVlabs/mimicgen).
