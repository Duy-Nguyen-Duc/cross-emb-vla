# Running the method on real-robot data

This guide takes recordings of real robots through the whole pipeline: data conversion, the three training stages, deployment and the optional perception steering. It complements the short "Real-robot data" section of the README.

**What has been checked.** Every command of steps 2 to 7 was run with this repository on synthetic recordings of two placeholder robots (`real_franka`, `real_ur`): the data pipeline, a few iterations of stages 1, 2 and 3, and one prediction with `experiment/inference_wrapper.py`. Nothing here has been run on hardware. The recording (step 1), the robot-side control loop (step 7) and the steering on hardware (step 8) are not part of the repository and are described as requirements.

## Overview

| Step | What | Script |
| --- | --- | --- |
| 1 | Record demonstrations and write one trajectory file per robot and task | yours |
| 2 | Describe robots and tasks in a spec file | `config/real/spec_example.json` |
| 3 | Build the kinematic graphs and the joint layout from the URDFs | `data/process/real/pipeline.py <spec> graphs` |
| 4 | Convert, canonicalize, label primitives, append joint trajectories, cache frames | `data/process/real/pipeline.py`, `trajectory_canonicalization.py`, `prextract_frames.py` |
| 5 | Register the robots: embodiment tags, data configs, dataset yaml, wrist-camera calibration | edits in `data/`, `config/`, `assets/` |
| 6 | Train stages 1, 2 and 3 | `src/train_stage_{1_graph,2,3}.py` |
| 7 | Deploy with `InferenceWrapper` | `experiment/inference_wrapper.py` + your control loop |
| 8 | Optional: perception steering | reference implementation in `eval/run_percept_steering.py` |

All commands run from the repository root in the main environment (`conda activate kgraph`) with `export PYTHONPATH=$PWD`.

## What the method needs from a real robot

The method reads more than images, end-effector state, actions and an instruction.

**Per frame, all signals at one fixed rate (20 Hz in the benchmarks):**

| Signal | Used by | Notes |
| --- | --- | --- |
| Third-view and wrist RGB, 256x256 | stages 2-3, steering | resize before writing; the wrist intrinsics must describe the stored 256x256 image |
| TCP pose in the robot base frame: position (m) + quaternion **wxyz** | relative actions, geometry tokens, steering | compute it by forward kinematics from the same URDF as the kinematic graph |
| Gripper opening | state | any monotone signal (width in m, or a joint angle); it is mapped to [0, 1] with a fixed range per robot |
| Action: 3 position commands, 3 rotation commands, 1 gripper command | stage 3 | the delta end-effector command sent to the controller at that step |
| Joint positions of every non-fixed joint of the URDF, gripper joints included | stage 1 (motion-aware graph) | in the joint order printed in step 3; when the gripper reports only a width, convert it to the URDF joint values, mimic joints included |
| Pose of the manipulated object: position + quaternion wxyz, base frame | primitive labels | from fiducial markers, motion capture or a pose estimator; see "Primitive labels without object tracking" for the alternative |
| Task instruction | stages 2-3 | one string per task |

**Once per robot and setup:**

| Item | Used by |
| --- | --- |
| URDF including the gripper | kinematic graph, joint layout |
| Wrist-camera intrinsics and hand-eye transform (camera in the TCP frame) | geometry tokens, steering |
| Height of the table plane in the robot base frame | geometry tokens, steering |
| Physical range of the gripper opening signal | state normalization, also at deployment |
| Third-view camera intrinsics and pose in the base frame | steering only |

The joint positions are needed only for training stage 1. The deployed policy reads images, TCP pose, gripper opening and the instruction.

## Step 1: write the trajectory files

Write one HDF5 file per robot and task:

```plaintext
demo_data/real/source/h5/<robot>/<task>/motionplanning/trajectory.rgb.pd_ee_delta_pose.physx_cpu.h5
```

The file name and the `motionplanning` folder are fixed (they are the ManiSkill names that the pipeline expects). `<robot>` and `<task>` are your names. Each episode is a group `traj_<i>`, numbered from 0:

```plaintext
traj_0/
  actions                              [T, 7]   float32  3 position, 3 rotation, 1 gripper command
  obs/extra/tcp_pose                   [T+1, 7] float32  position + quaternion wxyz, robot base frame
  obs/extra/gripper_width              [T+1, 1] float32  gripper opening signal
  obs/agent/qpos                       [T+1, dof] float32  joint positions, joint order of step 3
  obs/sensor_data/third_view_camera/rgb [T+1, 256, 256, 3] uint8
  obs/sensor_data/hand_camera/rgb       [T+1, 256, 256, 3] uint8
  env_states/actors/<object>           [T+1, 7] float32  object position + quaternion wxyz, base frame
  success                              [T]      bool     last entry true for a successful demo
```

Rules that the later steps rely on:

- Observations may have `T` or `T+1` rows; the first `T` are used. Observation `t` is the state before action `t` is executed.
- Episodes whose last `success` entry is false are dropped.
- The gripper command (`actions[:, 6]`) must take one fixed value while the gripper is commanded open, for example `1.0`. A frame counts as "closed" when the command differs from that value by more than `1e-3`. Binarize a continuous teleoperation signal before writing.
- The episodes of one task are used in file order. The K-shot split keeps the first K episodes, so put the episodes you want as the K shots first.
- Compress the image datasets (`compression="gzip", compression_opts=1`).
- Use the same TCP definition, base frame and control rate in the recordings, in the calibration and on the robot at deployment.

A minimal writer:

```python
import h5py, numpy as np

with h5py.File(path, "w") as f:
    for i, ep in enumerate(episodes):          # ep: dict of arrays of one demonstration
        g = f.create_group(f"traj_{i}")
        g.create_dataset("actions", data=ep["actions"].astype(np.float32))                 # [T, 7]
        g.create_dataset("obs/extra/tcp_pose", data=ep["tcp_pose_wxyz"].astype(np.float32))
        g.create_dataset("obs/extra/gripper_width", data=ep["gripper_width"].reshape(-1, 1).astype(np.float32))
        g.create_dataset("obs/agent/qpos", data=ep["qpos"].astype(np.float32))
        for cam in ("third_view_camera", "hand_camera"):
            g.create_dataset(f"obs/sensor_data/{cam}/rgb", data=ep[cam], compression="gzip", compression_opts=1)
        g.create_dataset("env_states/actors/cube", data=ep["object_pose_wxyz"].astype(np.float32))
        g.create_dataset("success", data=np.ones(len(ep["actions"]), bool))
```

`data/process/robomimic/to_maniskill_h5.py` is a complete example of such a converter.

## Step 2: the spec file

Copy `config/real/spec_example.json` and edit it. All later adapter commands read it.

```json
{
  "root": "demo_data/real",
  "graph_dir": "assets/kinematic_graphs",
  "fps": 20,
  "teleop": true,
  "qpos_width": 14,
  "max_episodes_per_task": 1000,
  "base_camera": "third_view_camera",
  "wrist_camera": "hand_camera",
  "robots": {
    "real_franka": {"urdf": "/abs/path/franka_with_gripper.urdf", "grip_open": 1.0, "gripper_lo": 0.0, "gripper_hi": 0.08},
    "real_ur": {"urdf": "/abs/path/ur5e_with_gripper.urdf", "grip_open": 1.0, "gripper_lo": 0.0, "gripper_hi": 0.085}
  },
  "tasks": {
    "PickCube": {"instruction": "Pick up the cube.", "object": "cube"},
    "PushCube": {"instruction": "Push the cube forward.", "object": "cube"}
  }
}
```

| Field | Meaning |
| --- | --- |
| `root` | data folder; the trajectory files of step 1 are under `<root>/source/h5` |
| `robots.<name>.urdf` | absolute path of the URDF with the gripper |
| `robots.<name>.grip_open` | value of the gripper command while the gripper is commanded open |
| `robots.<name>.gripper_lo`, `gripper_hi` | physical range of `obs/extra/gripper_width`; the state is `(width - lo) / (hi - lo)` |
| `tasks.<name>.instruction` | language instruction; it must be unique per task |
| `tasks.<name>.object` | name of the object dataset under `env_states/actors` |
| `teleop` | `true` for human teleoperation: motion segments are also cut at gripper events, because the arm keeps moving while the gripper closes |
| `qpos_width` | number of padded joint columns, at least the largest joint count of all robots |
| `fps` | recording rate |

The robot and task names are the folder names of step 1. A robot does not need every task: pairs without a trajectory file are skipped.

## Step 3: kinematic graphs and joint layout

```bash
python data/process/real/pipeline.py config/real/my_spec.json graphs
```

This writes `assets/kinematic_graphs/<robot>.json` for every robot of the spec and adds the robots to `assets/kinematic_graphs/qpos_layout.json`. The existing entries of that file are kept. For every robot it prints the node count and the joint order, for example:

```plaintext
real_franka: 15 nodes, 9 joints in obs/agent/qpos order: ['panda_joint1', ..., 'panda_finger_joint1', 'panda_finger_joint2']
```

Check three things:

1. **Joint order.** The columns of `obs/agent/qpos` in your trajectory files must follow exactly this order (breadth-first over the URDF, fixed joints skipped). If your recording uses another order, reorder the columns in step 1.
2. **Units and limits.** Stage 1 normalizes every joint with the URDF limits stored in `qpos_layout.json`. Revolute joints must be in radians, prismatic joints in metres. A joint without limits gets `[-pi, pi]` (or `[0, 0.1]` when prismatic).
3. **Gripper nodes.** A node is flagged as part of the gripper when its joint name contains one of `finger`, `gripper`, `knuckle`, `jaw`, `hand`, `tcp`, `tool`, `carriage`, `pad`. Open `assets/kinematic_graphs/<robot>.json` and compare the `is_gripper` column of `node_feats` (see `node_feature_names`) with the robot. Rename the URDF joints if a gripper joint is missed.

`eval/check_graph_nodes.py` only knows the ManiSkill robots, so it does not cover new robots.

## Step 4: data pipeline

```bash
SPEC=config/real/my_spec.json
ROOT=demo_data/real
ROBOTS="real_franka real_ur"

# 4.1 LeRobot v2.1 dataset per robot: state = tcp pose + gripper opening in [0, 1]
python data/process/real/pipeline.py $SPEC to_lerobot

# 4.2 actions relative to the first frame of the window, plus episode progress
python data/process/trajectory_canonicalization.py --dataset_path $ROOT/lerobot --save_path $ROOT/build/canonical \
  --in_rotation_type quat --out_action_type rel --out_rotation_type quat

# 4.3 rule-based motion segments, then per-frame primitive labels
python data/process/real/pipeline.py $SPEC segment
python data/process/real/pipeline.py $SPEC label

# 4.4 joint trajectories (action.qpos, zero-padded to qpos_width)
python data/process/real/pipeline.py $SPEC qpos

# 4.5 decoded frames for stages 2 and 3
python data/process/prextract_frames.py --dataset_root $ROOT/processed --out_root $ROOT/frame_cache \
  --robots $ROBOTS --format webp --workers 12 && touch $ROOT/frame_cache/PREXTRACT_DONE
```

| Step | Output | What to check |
| --- | --- | --- |
| 4.1 | `lerobot/<robot>`, `meta/gripper_range.json` | episode count per task; "gripper normalized from [lo, hi]" shows your range |
| 4.2 | `build/canonical/<robot>` | "All tasks completed successfully." |
| 4.3 | `build/prim/segments.json`, `build/prim/<robot>`, `PRIMITIVES_REPORT.json` | `segment` prints the most common primitive sequence per robot and task; it should read like the task, for example `REACH GRASP CARRY` for a pick and `REACH PUSH` for a push |
| 4.4 | `processed/<robot>`, `build_stats.json` | "action width 18 -> 32" for `qpos_width` 14, and `max \|state - tcp\|` close to 0 |
| 4.5 | `frame_cache/<robot>` | `PREXTRACT_DONE` |

Training reads `processed/` and `frame_cache/`. `build/` can be deleted afterwards.

**Primitive labels.** The seven primitives are REACH, PRESHAPE, GRASP, CARRY, REORIENT, PUSH and RELEASE. The rules in `data/process/segment_primitives.py` use only the TCP pose, the gripper command and the object pose: the distance between object and TCP, whether the object moved (more than 5 mm inside a segment), whether it is held (gripper closed and the object more than 1 cm above its start height) and how the TCP moved. The thresholds at the top of that file were set for simulated data:

- `V_MOVE` (0.4 mm per step) and `W_MOVE` (0.15 degrees per step) decide when the arm counts as moving. Raise them if sensor noise creates segments while the arm is still.
- `MIN_SEG_LEN` and `MIN_SEG_ROT` drop very short segments.
- Smooth a noisy object pose before writing it, otherwise the 5 mm and 1 cm tests fire on noise.

If the printed sequences do not match the tasks, look at the per-segment records in `segments.json` before training.

**Primitive labels without object tracking.** The labels are stored per frame as `action.prim_id` (0 REACH, 1 PRESHAPE, 2 GRASP, 3 CARRY, 4 REORIENT, 5 PUSH, 6 RELEASE) and `action.prim_prog` (progress inside the primitive, 0 to 1). When no object pose is available, label the segments by hand, write `<root>/build/prim/segments.json` yourself and run `label`. The file maps `"<robot>/<task>"` to a list with one record per episode, in file order:

```json
{"real_franka/PickCube": [
  {"key": "traj_0", "T": 80, "items": [
    {"t0": 0,  "t1": 30, "kind": "move",    "label": "REACH"},
    {"t0": 32, "t1": 33, "kind": "gripper", "label": "GRASP"},
    {"t0": 40, "t1": 80, "kind": "move",    "label": "LIFT"}]}]}
```

`T` is the number of actions of the episode, `t0` and `t1` are frame indices. Allowed labels: `REACH`, `APPROACH` (both REACH), `CLOSE_EMPTY` (PRESHAPE), `GRASP`, `LIFT`, `TRANSPORT`, `LOWER` (all CARRY), `REORIENT`, `PUSH`, `RELEASE`, `RETREAT` (both RELEASE). Gripper items overwrite move items on the frames they share, and unlabelled frames continue the previous primitive. This hand-written path was not run in the check described at the top. Stage 1 requires the labels; training without them is not supported by this repository.

## Step 5: register the robots

**5.1 Embodiment tags** (`data/embodiment_tags.py`). Add one tag per robot in three places. Use ids that are not taken (0, 1, 3 and 10 to 13 are used).

```python
EMBODIMENT_TAGS = {
    ...
    "real_franka_rel": "real_franka_rel",
    "real_ur_rel": "real_ur_rel",
}

class EmbodimentTag(Enum):
    ...
    REAL_FRANKA_REL = "real_franka_rel"
    REAL_UR_REL = "real_ur_rel"

EMBODIMENT_TAG_MAPPING = {
    ...
    EmbodimentTag.REAL_FRANKA_REL.value: 4,
    EmbodimentTag.REAL_UR_REL.value: 5,
}
```

The ids are slots of the action head. Keep them below `models.stage3.flow_matching_cfg.max_num_embodiments` (10 by default), or raise that value in the stage-3 command. Do not change an id after training.

**5.2 Data configs** (`data/data_config.py`). Add three entries per robot to `DATA_CONFIG_MAP`:

```python
    'real_franka_rel': PANDAWithRELDataConfig(),
    'real_franka_rel_prim_q': PANDAWithRELPrimQDataConfig(),
    'real_franka_rel_prim_geo': PANDAWithRELPrimGeoDataConfig(),
```

The class names say "PANDA" but hold nothing specific to that robot. `_prim_q` adds the joint trajectories (stages 1 and 2), `_prim_geo` adds the raw TCP pose for the geometry tokens (stage 3), and the plain tag is the default at deployment.

**5.3 Dataset config.** Create `config/dataset/dataset_real_prim_q.yaml` from `config/dataset/dataset_robomimic_prim_q.yaml` and replace its first part:

```yaml
data_config_suffix: "_q"
dataset_path:
  - ./demo_data/real/processed/real_franka
  - ./demo_data/real/processed/real_ur
embodiment_tag:
  - real_franka_rel
  - real_ur_rel
data_config:
  - real_franka_rel_prim${dataset.data_config_suffix}
  - real_ur_rel_prim${dataset.data_config_suffix}
video_backend:
  - decord
  - decord

# few-shot pairs: per robot, instruction -> number of demos kept (the first K); null keeps everything
modifiy_tasks_num:
  - "Pick up the cube.": ${K}
  - null

drop_video: false
frame_cache_root: ./demo_data/real/frame_cache
```

Keep the remaining lines of the template (from `window_size:` on). The four lists must have one entry per robot, in the same order. The keys of `modifiy_tasks_num` must equal the instructions of the spec, character by character.

**5.4 Wrist-camera calibration.** Create `assets/wrist_camera/wrist_cameras_real.json` with one entry per robot. The keys are the robot names of the spec (the graph names):

```json
{
  "real_franka": {
    "width": 256, "height": 256,
    "intrinsic_cv": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
    "T_tcp_cam_cv": [[r11, r12, r13, tx], [r21, r22, r23, ty], [r31, r32, r33, tz], [0, 0, 0, 1]]
  }
}
```

- `intrinsic_cv` is the pinhole matrix of the stored 256x256 wrist image. If you calibrated at the native resolution and then cropped or resized, transform the intrinsics accordingly. The training pipeline applies its own centre crop (0.95) and resize to 224 on top; that part is handled by the model.
- `T_tcp_cam_cv` is the pose of the camera in the TCP frame, from a hand-eye calibration. The camera frame is the OpenCV one: x right, y down, z forward. The TCP frame is the one of `obs/extra/tcp_pose`.
- The table height is passed as `plane_z` in the stage-3 command (step 6), in metres in the robot base frame. All robots of one training run share this value, so define the base frames such that the table is at the same height, or shift the recorded z coordinates.

The geometry tokens use a monocular depth model (Depth-Anything-V2 metric), so no depth sensor is needed.

## Step 6: training

Set the variables once. `NR` is the number of robots, `NT` the number of tasks, `ROBOTS` maps every graph name to its embodiment tag.

```bash
DS=dataset_real_prim_q; K=5; OUT=runs/real_k$K; NR=2; NT=2
ROBOTS='{real_franka:real_franka_rel,real_ur:real_ur_rel}'
S1=$OUT/outputs_stage1; S2=$OUT/outputs_stage2; S3=$OUT/outputs_stage3_elora_geod
export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0
```

**Stage 1: motion-aware graph-routed motif tokenizer.**

```bash
python src/train_stage_1_graph.py --config-name train_stage1_graph dataset=$DS K=$K seed=42 output_dir=$S1 \
  train.epochs=20 train.grad_accum_steps=16 batch_size=8 dataset.drop_video=true +train.resume_from=auto \
  num_robots=$NR tasks_num=$NT models.stage1.hard_training=true models.stage1.graph_temporal=true \
  "~models.stage1.robots" "+models.stage1.robots=$ROBOTS"
```

**Stage 2: motif predictor.**

```bash
python src/train_stage_2.py dataset=$DS +K=$K seed=42 output_dir=$S2 \
  models.stage2.vq_vae_ckpt=$S1/epoch_0020.pth \
  train.epochs=30 train.grad_accum_steps=16 batch_size=8 tasks_num=$NT +train.resume_from=auto
```

**Stage 3: E-LoRA policy with geometry tokens.**

```bash
python src/train_stage_3.py dataset=$DS dataset.data_config_suffix=_geo models=model_graph_elora_geod \
  +K=$K seed=42 output_dir=$S3 "~models.stage1.robots" "+models.stage1.robots=$ROBOTS" \
  models.stage3.geometry_cfg.calib=assets/wrist_camera/wrist_cameras_real.json \
  +models.stage3.geometry_cfg.plane_z=0.0 \
  models.stage2.vq_vae_ckpt=$S1/epoch_0020.pth models.stage3.mkl_ckpt=$S2/epoch_0030.pth \
  train.epochs=60 train.grad_accum_steps=4 train.ckpt_interval=60 batch_size=16 dataset.num_workers=10 \
  tasks_num=$NT models.stage1.graph_temporal=true +train.resume_from=auto
```

Notes:

- Replace `plane_z=0.0` by your table height. Add `models.stage3.flow_matching_cfg.max_num_embodiments=16` when an embodiment id is 10 or larger.
- The epochs, batch sizes and gradient accumulation are those of the simulation benchmarks (about 900 demonstrations of 3 robots). They are a starting point for real data, not tuned values.
- Each stage resumes from its `last.pth` when the same command is run again.
- For a quick check of the whole setup before the long runs, add `train.epochs=1 train.iters_per_epoch=5` to each command and use the resulting `epoch_0001.pth` files in the next stage.
- `scripts/train_chain_robomimic.sh` shows the same three commands wrapped with retries and a lock file.

Stage 3 writes `config.json` and `experiment_cfg/metadata.json` (the normalization statistics of every robot) next to the checkpoint. Keep the three output folders side by side; the deployment needs all of them.

## Step 7: deployment

`experiment/inference_wrapper.py` loads the checkpoint, normalizes the observation with `experiment_cfg/metadata.json` and returns one chunk of 16 actions in the units of the recorded actions.

```python
from pathlib import Path
import numpy as np, torch
from experiment.inference_wrapper import InferenceWrapper

policy = InferenceWrapper(Path("runs/real_k5/outputs_stage3_elora_geod/epoch_0060.pth"), device="cuda:0")
policy.set_robot_uid("real_franka_rel")              # key of EMBODIMENT_TAGS

G_LO, G_HI = 0.0, 0.08                               # the gripper range of the spec
while not done:
    rgb_third, rgb_wrist = read_cameras()            # uint8 [256, 256, 3], same cameras and resize as in the recordings
    tcp = read_tcp_pose()                            # [7] position + quaternion wxyz, base frame, same FK as in the recordings
    grip = np.clip((read_gripper_width() - G_LO) / (G_HI - G_LO), 0.0, 1.0)
    obs = {
        "video.image": rgb_third[None], "video.wrist_image": rgb_wrist[None],
        "state.position": tcp[None, :3].astype(np.float32),
        "state.rotation": tcp[None, 3:7].astype(np.float32),
        "state.gripper": np.array([[grip]], np.float32),
        "annotation.human.task_description": ["Pick up the cube."],
    }
    with torch.inference_mode():
        out = policy.get_action(obs)
    chunk = np.concatenate([out["action.position"], out["action.rotation"],
                            np.asarray(out["action.gripper"]).reshape(16, 1)], axis=1)   # [16, 7]
    for a in chunk:                                  # same controller and rate as in the recordings
        send_delta_ee_command(a)
```

`read_cameras`, `read_tcp_pose`, `read_gripper_width` and `send_delta_ee_command` are yours. `eval/run_percept_steering_rs.py` (function `run_pair`) is the reference for this loop.

- The instruction must be one of the training instructions, unchanged.
- The benchmarks execute the whole chunk of 16 actions before the next prediction and use 4 denoising steps.
- The other entries of `out` (`action.rel_state_*`, `action.progress`, ...) are training targets and are not executed.
- Use the `metadata.json` written by the training run. Statistics computed from other demonstrations make the policy send wrong actions.
- The joint positions are not an input at deployment.

## Step 8: perception steering (optional)

Steering is training-free: before a chunk is executed, the target object is located from the cameras and the horizontal endpoint of the chunk is moved toward it. The reference implementation is `eval/run_percept_steering.py` (`color_mask`, `Camera`, `ObjectLocator`, `gripper_holding` and `Steering`); it is written against the simulator observations and has to be ported to your robot interface. It needs:

| Input | Source on a real robot |
| --- | --- |
| Object pixel in the wrist or third-view image | a detector. Two are included. The default thresholds fixed colours (`color_mask`), which fits flat-coloured simulator objects. `eval/object_locator.py` (`--detector owlv2`) finds the object from a text prompt with OWLv2 and refines the box to a silhouette with SAM; it needs only a prompt per object (`prompt` in its `TARGETS` table) and is the one to start from on hardware. |
| Object position in the base frame | intersection of the camera ray with the horizontal plane at the object's known height: wrist camera pose = TCP pose x `T_tcp_cam_cv`, third-view pose from an extrinsic calibration |
| Current TCP position | forward kinematics, as in step 7 |
| Interaction per task | the tables `TARGETS` (colour, half size, shape) and `INTERACTIONS` (grasp, push with its direction and standoff, placement target) at the top of the file |
| Controller scale `mu` | metres moved by the TCP per unit of position command, see below |

The correction for a chunk with position commands `a_1 ... a_H` is

```plaintext
planned = mu * sum_j a_j[xy]
delta   = (target - tcp)[xy] - planned
a_j[xy] += clip(k * delta / (J * mu), -0.5, 0.5)     for the first J = 4 commands, k = 1
```

and it is applied only when the target is within 30 cm of the TCP. Height, rotation and gripper commands are not changed.

**Controller scale.** In simulation the values are constants in the evaluation scripts (`STEER_GAIN`). For a real controller, fit it from your own recordings as the least-squares slope between the TCP displacement over one chunk and the summed commands:

```python
import h5py, numpy as np
H, X, Y = 16, [], []
with h5py.File(trajectory_file) as f:
    for k in f:
        a, p = f[k]["actions"][:, :2], f[k]["obs/extra/tcp_pose"][:, :2]
        for t in range(0, len(a) - H + 1, H):
            X.append(a[t:t + H].sum(0)); Y.append(p[t + H] - p[t])
X, Y = np.concatenate(X), np.concatenate(Y)
print("mu =", float((X * Y).sum() / (X * X).sum()))
```

This needs `T+1` pose rows per episode. Use only free-space motion (for example the first chunk of each episode): chunks in which the arm is in contact or blocked move less than commanded and bias the estimate downward.

## Checklist before training

- [ ] `graphs` printed the joint order, and `obs/agent/qpos` follows it, in radians and metres.
- [ ] Gripper joints are flagged in the graph.
- [ ] `segment` prints primitive sequences that match the tasks.
- [ ] `qpos` reports `max |state - tcp|` close to 0.
- [ ] Instructions are identical in the spec, in `modifiy_tasks_num` and at deployment.
- [ ] Embodiment ids are unique and below `max_num_embodiments`.
- [ ] `wrist_cameras_real.json` uses the robot names of the spec, intrinsics of the 256x256 image and the OpenCV camera frame.
- [ ] `plane_z` is the table height in the base frame of every robot.
- [ ] The short run with `train.iters_per_epoch=5` passes for all three stages, and `InferenceWrapper` returns a `[16, 3]` position chunk.
