# Baseline training: fine-tuning GR00T N1.5

This guide fine-tunes NVIDIA's [GR00T N1.5](https://huggingface.co/nvidia/GR00T-N1.5-3B) on the simulation data built in [Data preparation](../README.md#1-data-preparation), or on your own data in the same format, and evaluates it on the ManiSkill and robomimic benchmarks. It uses NVIDIA's training code unchanged (`scripts/gr00t_finetune.py` of [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T), tag `n1.5-release`). This repository adds a data config, a subset tool, a policy server and a one-command chain.

| File | Purpose |
| --- | --- |
| `scripts/setup_gr00t_env.sh` | conda env `gr00t`: Isaac-GR00T, flash-attn, `nvidia/GR00T-N1.5-3B` weights |
| `baselines/gr00t/data_config.py` | `SimDataConfig`: maps the LeRobot datasets of this repository onto GR00T's inputs |
| `baselines/gr00t/make_subset.py` | picks robots, tasks and episodes (or the K-shot split of the benchmarks) |
| `baselines/gr00t/finetune.py` | runs NVIDIA's fine-tuning script with this repository importable |
| `baselines/gr00t/server.py` | serves fine-tuned checkpoints to the benchmark drivers and to a robot |
| `scripts/train_gr00t_baseline.sh` | subset, fine-tune, serve and benchmark in one command |

## 1. Environment

GR00T needs its own env, because its pins (PyTorch 2.5.1, flash-attn 2.7.1) differ from the main env. The benchmarks still run in the main env (`kgraph`) and query the model over a local socket.

```bash
bash scripts/setup_gr00t_env.sh       # env gr00t, ../Isaac-GR00T at n1.5-release, flash-attn, GR00T-N1.5-3B weights (about 5 GB)
conda activate gr00t
export GR00T_ROOT=$PWD/../Isaac-GR00T PYTHONPATH=$PWD
```

Variables: `GR00T_ENV` (default `gr00t`), `GR00T_ROOT` (`../Isaac-GR00T`), `GR00T_COMMIT`, `SKIP_WEIGHTS=1`.

If `import pyarrow.parquet` fails with an `undefined symbol` error (or fine-tuning stops with `KeyError: 'observation'` from `fastparquet`), a system `libarrow` on `LD_LIBRARY_PATH` shadows the one of `pyarrow`: remove that directory from `LD_LIBRARY_PATH` in the `gr00t` env.

NVIDIA lists Ubuntu 20.04/22.04 with Python 3.10 and CUDA 12.4, and H100, L40, RTX 4090 and A6000 GPUs for fine-tuning. On a 24 GB GPU, add `--no-tune-diffusion-model` or lower `--batch-size`.

## 2. Data

### 2.1 Format

GR00T reads LeRobot v2.1 datasets with a `meta/modality.json`. The data pipelines of this repository write exactly that in step "convert" (`data/process/maniskill_to_lerobot.py`, `data/process/robomimic/pipeline.py to_lerobot`):

```plaintext
demo_data/<benchmark>/lerobot/<robot>/
  data/chunk-000/episode_000000.parquet      observation.state [8], action [7 or 8], annotation.human.task_description, ...
  videos/chunk-000/observation.images.image/episode_000000.mp4         third-view camera, 256x256, 20 fps
  videos/chunk-000/observation.images.wrist_image/episode_000000.mp4   wrist camera
  meta/info.json, episodes.jsonl, episodes_stats.jsonl, tasks.jsonl, modality.json
```

`SimDataConfig` uses these keys:

| GR00T key | Columns | Meaning |
| --- | --- | --- |
| `video.image`, `video.wrist_image` | the two videos | cropped to 95 %, resized to 224x224, colour jitter during training |
| `state.position` | state 0-2 | TCP position in the robot base frame (m) |
| `state.rotation` | state 3-6 | TCP orientation, quaternion wxyz |
| `state.gripper` | state 7 | gripper opening, normalized to [0, 1] |
| `action.position`, `action.rotation` | action 0-2, 3-5 | delta end-effector command (`pd_ee_delta_pose` on ManiSkill, `OSC_POSE` on robosuite) |
| `action.gripper` | action 6 (6-7 on the WidowX AI) | gripper command |
| `annotation.human.task_description` | task index | the instruction |

The model sees the current frame and predicts 16 future actions. States and actions are min-max normalized with statistics GR00T computes from the dataset (`meta/stats.json`, written on first use). The statistics are stored in every checkpoint (`experiment_cfg/metadata.json`) and used again at inference.

**Your own data.** Any dataset with this layout works: a new simulator task converted with `data/process/maniskill_to_lerobot.py`, or real-robot recordings converted as in [Real-robot data](../README.md#13-real-robot-data). Other state or action layouts need their own data config: copy `SimDataConfig`, change the keys to those of your `modality.json` and pass `--data-config <module>:<Class>`.

### 2.2 Choosing robots, tasks and episodes

`baselines/gr00t/make_subset.py` writes a new dataset with the selected episodes. Parquet files are rewritten and videos are symlinked, so a subset takes little disk space.

```bash
# the K-shot split of the ManiSkill benchmark (first K demos of each robot's two transfer tasks, 50 of the others)
python baselines/gr00t/make_subset.py --src demo_data/maniskill/lerobot --out demo_data/maniskill/gr00t/k5 --K 5

# the robomimic benchmark: the Panda with the first 50 demos per task
python baselines/gr00t/make_subset.py --src demo_data/robomimic/lerobot --out demo_data/robomimic/gr00t/k50 \
  --K 50 --dataset dataset_robomimic_prim_q --robots rs_panda

# one robot, one task, the first 50 demos
python baselines/gr00t/make_subset.py --src demo_data/maniskill/lerobot --out demo_data/maniskill/gr00t/panda_push \
  --robots panda --tasks "Push the cube across the surface to the target location." --episodes 50
```

The task strings are those in `meta/tasks.jsonl` of each robot.

## 3. Fine-tuning

One model per robot. The command follows NVIDIA's post-training recipe for a new embodiment: the vision tower and the language model stay frozen, while the projectors and the diffusion transformer of the action head are trained. All robots in this repository use the tag `new_embodiment`.

```bash
CUDA_VISIBLE_DEVICES=0 python baselines/gr00t/finetune.py \
  --dataset-path demo_data/maniskill/gr00t/k5/panda \
  --data-config baselines.gr00t.data_config:SimDataConfig \
  --output-dir runs/gr00t_maniskill_k5/panda \
  --max-steps 10000 --save-steps 1000 --batch-size 32 --video-backend decord --report-to tensorboard
```

| Option | Default | Notes |
| --- | --- | --- |
| `--max-steps`, `--save-steps` | 10000, 1000 | checkpoints in `<output-dir>/checkpoint-<step>/`, the last five are kept |
| `--batch-size`, `--gradient-accumulation-steps` | 32, 1 | per GPU |
| `--learning-rate`, `--weight-decay`, `--warmup-ratio` | 1e-4, 1e-5, 0.05 | AdamW with a cosine schedule |
| `--tune-llm`, `--tune-visual` | off | also train the language model / the vision tower |
| `--no-tune-projector`, `--no-tune-diffusion-model` | | freeze those parts (less memory) |
| `--lora-rank`, `--lora-alpha`, `--lora-full-model` | 0, 16, off | LoRA instead of full fine-tuning of the action head (or of the whole model) |
| `--base-model-path` | `nvidia/GR00T-N1.5-3B` | a local copy of the weights also works |
| `--resume` | off | continue from the last checkpoint in `--output-dir` |
| `--num-gpus` | 1 | several GPUs: `torchrun --standalone --nproc_per_node=<n> baselines/gr00t/finetune.py --num-gpus <n> ...` |

**Disk space.** Every checkpoint holds the weights (7 GB) and the optimizer state (8 GB), and the script keeps the last five, so a 10000-step run with `--save-steps 1000` takes about 80 GB per robot (the final weights included). A larger `--save-steps` keeps fewer checkpoints; the server only needs the weights and `experiment_cfg/` of the last one, so `optimizer.pt` can be deleted once training is done.

`python baselines/gr00t/finetune.py --help` lists every option. With `--report-to tensorboard`, the logs are in `<output-dir>/runs/`.

Several datasets can be passed to `--dataset-path`; they are mixed into one training set (`--balance-dataset-weights`, `--balance-trajectory-weights`) and share one set of normalization statistics, so they must have the same state and action layout. The WidowX AI has two gripper action columns, the other ManiSkill robots one.

## 4. Evaluation in simulation

The policy server loads one checkpoint per robot in the `gr00t` env. The benchmark drivers run in the main env with `--policy remote`:

```bash
# terminal 1 (env gr00t)
python baselines/gr00t/server.py --port 8101 \
  --ckpt panda=runs/gr00t_maniskill_k5/panda/checkpoint-10000 \
         xarm6=runs/gr00t_maniskill_k5/xarm6/checkpoint-10000 \
         widowxai=runs/gr00t_maniskill_k5/widowxai/checkpoint-10000

# terminal 2 (env kgraph): the 6 ManiSkill transfer pairs, 50 episodes each
python eval/run_percept_steering.py --policy remote --remote 127.0.0.1:8101 --ckpt runs/gr00t_maniskill_k5 \
  --name gr00t_maniskill_k5 --out eval_results/gr00t_maniskill_k5 --steer 0
```

For robomimic, start the server with `--ckpt rs_panda=<checkpoint>` and run `eval/run_percept_steering_rs.py` with the same `--policy remote --remote ...` options and `--steer 0 --episodes 150`.

The benchmark protocol is the same as for the method (environment seeds, a per-request policy seed, all 16 predicted actions executed before the next query). The server uses 4 denoising steps (`--denoising-steps`). On ManiSkill, `--steer 1.0` adds the training-free perception steering to the baseline's actions. `--all-pairs` runs all 18 robot-task pairs.

**One command.** `scripts/train_gr00t_baseline.sh` runs the subset, the fine-tuning of every robot, the server and the benchmark. Each step is skipped when its output exists, so after an interruption you can run the same command again:

```bash
BENCH=maniskill K=5 GPU=0 bash scripts/train_gr00t_baseline.sh     # panda, xarm6, widowxai -> eval_results/gr00t_maniskill_k5
BENCH=robomimic K=50 GPU=0 bash scripts/train_gr00t_baseline.sh    # rs_panda               -> eval_results/gr00t_robomimic_k50
```

Variables: `BENCH`, `K`, `GPU`, `ROBOTS`, `STEPS` (10000), `BATCH` (32), `SAVE` (1000, checkpoint interval), `OUT`, `NAME`, `EPISODES`, `STEER`, `PORT`, `GR00T_ENV`, `MAIN_ENV`, `GR00T_ROOT`, `EXTRA` (extra options of the fine-tuning script, for example `EXTRA="--lora-rank 32"`).

## 5. On a real robot

`baselines/gr00t/server.py` is also the deployment entry point. The robot-side client (stdlib only, `eval/remote_policy.py`) sends the current observation and receives the next 16 actions:

```python
from eval.remote_policy import RemotePolicyClient

policy = RemotePolicyClient("gpu-host:8101", robot="panda")    # the robot key given to --ckpt
actions = policy.predict(image, wrist_image,                   # [256, 256, 3] uint8 each
                         state,                                # [8]: tcp xyz, quaternion wxyz, gripper opening in [0, 1]
                         "Pick up the cube.", seed=0, n=16)    # -> [16, action_dim] delta ee commands
```

The observation must match the training data: the same cameras and resolution, the TCP pose in the robot base frame, the gripper opening normalized with the same range, and the instruction string used in training. The server listens on `127.0.0.1` by default; start it with `--host 0.0.0.0` to accept connections from the robot computer, and set the same `REMOTE_POLICY_KEY` environment variable on both sides.

Without the server, `gr00t.model.policy.Gr00tPolicy` can be used directly in a control loop (see `baselines/gr00t/server.py` for the observation dictionary).
