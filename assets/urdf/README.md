# Robot URDFs

Unmodified copies of the URDFs that `assets/kinematic_graphs/<robot>.json` and `qpos_layout.json` are built from.
They are here for reference and to rebuild the graphs; the meshes they name are not included, so they cannot be
simulated from this folder.

| File | Source | License |
| --- | --- | --- |
| `panda/panda_v2.urdf` | ManiSkill fork `52e1eb21`, `mani_skill/assets/robots/panda/` | Apache-2.0 (ManiSkill) |
| `xarm6/xarm6_robotiq.urdf` | ManiSkill `xarm6` asset (same file in the fork and in the download) | Apache-2.0 (asset `LICENSE`) |
| `widowxai/wxai_base.urdf` | `TrossenRobotics/ManiSkill-WidowX_AI` v0.1.0, based on `trossen_arm_description` | see the upstream repositories |

Rebuild the graphs from these copies:

```bash
MANISKILL_ASSETS=assets/urdf MANISKILL_DATA=assets/urdf python data/process/build_kinematic_graphs.py --out <dir>
```

The robosuite arms (`rs_*`) have no URDF: their graphs come from the compiled MuJoCo model
(`data/process/robomimic/build_kinematic_graphs.py`).
