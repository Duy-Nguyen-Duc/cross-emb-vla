# Real-robot adapter: applies the data-processing scripts to recordings in the trajectory layout of docs/REAL_ROBOT.md.
#   python data/process/real/pipeline.py config/real/spec_example.json graphs|to_lerobot|segment|label|qpos
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

H5_NAME = "trajectory.rgb.pd_ee_delta_pose.physx_cpu.h5"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("cmd", choices=["graphs", "to_lerobot", "segment", "label", "qpos"])
    args = ap.parse_args()
    spec = json.load(open(args.spec))
    root, graphs = Path(spec["root"]), Path(spec.get("graph_dir", "assets/kinematic_graphs"))
    robots, tasks = spec["robots"], spec["tasks"]
    instr = {t: v["instruction"] for t, v in tasks.items()}
    task_of = {v: k for k, v in instr.items()}
    have = {r: [t for t in tasks if (root / "source/h5" / r / t / "motionplanning" / H5_NAME).exists()] for r in robots}

    if args.cmd == "graphs":
        from data.process.build_qpos_layout import active_joint_order, parse_joints
        from model.kinematic_graph import parse_urdf
        graphs.mkdir(parents=True, exist_ok=True)
        lp = graphs / "qpos_layout.json"
        layout = json.load(open(lp)) if lp.exists() else {}
        for r, v in robots.items():
            g = parse_urdf(v["urdf"], robot=r, bidirectional=True)
            g.save(str(graphs / f"{r}.json"))
            order = active_joint_order(*parse_joints(v["urdf"]))
            layout[r] = {"joints": [j["name"] for j in order], "type": [j["type"] for j in order],
                         "lower": [j["lower"] for j in order], "upper": [j["upper"] for j in order],
                         "mimic": [j["mimic"] for j in order], "urdf": v["urdf"]}
            print(f"{r}: {g.num_nodes} nodes, {len(order)} joints in obs/agent/qpos order: {layout[r]['joints']}")
        json.dump(layout, open(lp, "w"), indent=1)
    elif args.cmd == "to_lerobot":
        import data.process.maniskill_to_lerobot as m
        m.TASK_DESCRIPTIONS.update(instr)
        for r, v in robots.items():
            sys.argv = ["maniskill_to_lerobot.py", "--demo_root", str(root / "source/h5"), "--robot", r,
                        "--out_root", str(root / "lerobot"), "--tasks", *have[r],
                        "--max_episodes_per_task", str(spec.get("max_episodes_per_task", 1000)), "--fps", str(spec.get("fps", 20)),
                        "--base_camera", spec.get("base_camera", "third_view_camera"),
                        "--wrist_camera", spec.get("wrist_camera", "hand_camera"),
                        "--gripper_norm", "fixed", f"--gripper_lo={v['gripper_lo']}", f"--gripper_hi={v['gripper_hi']}"]
            m.main()
            (root / "lerobot" / r / "meta/gripper_range.json").write_text(json.dumps({"lo": v["gripper_lo"], "hi": v["gripper_hi"]}) + "\n")
    elif args.cmd == "segment":
        import data.process.segment_primitives as s
        s.H5 = root / "source/h5"
        s.OBJ = {t: v["object"] for t, v in tasks.items()}
        s.GRIP_OPEN = {r: v["grip_open"] for r, v in robots.items()}
        s.SPLIT_AT_GRIPPER = bool(spec.get("teleop", True))
        out = {}
        for r in robots:
            for t in have[r]:
                out[f"{r}/{t}"] = [s.segment_episode(r, t, ep) for ep in s.load(r, t)]
                g = Counter(" ".join(e["coarse"]) for e in out[f"{r}/{t}"])
                print(f"{r} {t}: {len(out[f'{r}/{t}'])} episodes, {len(g)} primitive sequences, most common: {g.most_common(1)[0]}")
        (root / "build/prim").mkdir(parents=True, exist_ok=True)
        json.dump(out, open(root / "build/prim/segments.json", "w"))
    elif args.cmd == "label":
        import data.process.label_primitives as l
        l.TASK_OF.clear(); l.TASK_OF.update(task_of)
        sys.argv = ["label_primitives.py", "--src", str(root / "build/canonical"), "--dst", str(root / "build/prim"),
                    "--segments", str(root / "build/prim/segments.json"), "--robots", *robots]
        l.main()
    else:
        import data.process.append_qpos as a
        a.TASK_OF = dict(task_of)
        sys.argv = ["append_qpos.py", "--src", str(root / "build/prim"), "--dst", str(root / "processed"),
                    "--h5", str(root / "source/h5"), "--layout", str(graphs / "qpos_layout.json"),
                    "--robots", *robots, "--width", str(spec.get("qpos_width", 14))]
        a.main()


if __name__ == "__main__":
    main()
