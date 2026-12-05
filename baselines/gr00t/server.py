# Serves fine-tuned GR00T N1.5 checkpoints to the benchmark drivers (eval/remote_policy.py). One checkpoint per robot;
# runs in the gr00t env, the simulator side runs in the main env.
#     python baselines/gr00t/server.py --ckpt panda=runs/gr00t/k5_panda/checkpoint-20000 \
#         xarm6=runs/gr00t/k5_xarm6/checkpoint-20000 widowxai=runs/gr00t/k5_widowxai/checkpoint-20000 --port 8101
# Request: robot key, image and wrist image [256, 256, 3] uint8, state [8] (tcp position, quaternion wxyz, gripper),
# instruction, seed, n. Reply: [n, action_dim] delta end-effector actions in the dataset's action space.
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
GR00T_ROOT = Path(os.environ.get('GR00T_ROOT', REPO.parent / 'Isaac-GR00T'))
sys.path[:0] = [str(REPO), str(GR00T_ROOT)]

from eval.remote_policy import serve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', nargs='+', required=True, help='robot=checkpoint directory (with experiment_cfg/)')
    ap.add_argument('--data-config', default='baselines.gr00t.data_config:SimDataConfig')
    ap.add_argument('--embodiment-tag', default='new_embodiment')
    ap.add_argument('--denoising-steps', type=int, default=4)
    ap.add_argument('--port', type=int, default=8101)
    ap.add_argument('--host', default='127.0.0.1', help='0.0.0.0 to accept connections from other machines')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    from gr00t.experiment.data_config import load_data_config
    from gr00t.model.policy import Gr00tPolicy

    ckpts = dict(c.split('=', 1) for c in args.ckpt)
    policies = {}
    for robot, path in ckpts.items():
        cfg = load_data_config(args.data_config)
        policies[robot] = Gr00tPolicy(model_path=str(Path(path).resolve()), embodiment_tag=args.embodiment_tag,
                                      modality_config=cfg.modality_config(), modality_transform=cfg.transform(),
                                      denoising_steps=args.denoising_steps, device=args.device)
    horizon = len(load_data_config(args.data_config).action_indices)
    info = dict(kind='gr00t_n1.5', checkpoints=ckpts, denoising_steps=args.denoising_steps, action_horizon=horizon)

    def handler(req):
        assert req['n'] <= horizon, (req['n'], horizon)
        s = np.asarray(req['state'], np.float32)
        obs = {'video.image': np.asarray(req['image'], np.uint8)[None],
               'video.wrist_image': np.asarray(req['wrist'], np.uint8)[None],
               'state.position': s[None, :3], 'state.rotation': s[None, 3:7], 'state.gripper': s[None, 7:],
               'annotation.human.task_description': [req['instruction']]}
        torch.manual_seed(req['seed'])
        a = policies[req['robot']].get_action(obs)
        out = np.concatenate([np.asarray(a['action.position']), np.asarray(a['action.rotation']),
                              np.asarray(a['action.gripper']).reshape(horizon, -1)], axis=1)
        return out[:req['n']].astype(np.float32)

    serve(handler, info, args.port, host=args.host)


if __name__ == '__main__':
    main()
