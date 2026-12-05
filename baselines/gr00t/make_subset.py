# Writes a subset of a LeRobot v2.1 dataset of this repository for fine-tuning: selected robots, selected tasks,
# and either the K-shot split of a dataset config (the first K episodes of each transfer task, all others kept)
# or the first N episodes of every task. Episodes are re-indexed 0..N-1; videos are symlinked, not copied.
#     python baselines/gr00t/make_subset.py --src demo_data/maniskill/lerobot --out demo_data/maniskill/gr00t/k5 --K 5
#     python baselines/gr00t/make_subset.py --src demo_data/maniskill/lerobot --out demo_data/maniskill/gr00t/panda_push \
#         --robots panda --tasks "Push the cube across the surface to the target location." --episodes 50
import argparse
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def kshot_split(dataset_yaml, K):
    """{robot folder name: {task: K}} from modifiy_tasks_num of config/dataset/<dataset_yaml>.yaml."""
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({'K': K, 'batch_size': 1, 'window_size': 1, 'balance_tasks': False,
                            'dataset': OmegaConf.load(ROOT / 'config/dataset' / f'{dataset_yaml}.yaml')})
    OmegaConf.resolve(cfg)
    return {Path(str(p)).name: dict(mod or {}) for p, mod in zip(cfg.dataset.dataset_path, cfg.dataset.modifiy_tasks_num)}


def build(src: Path, dst: Path, limits: dict, tasks=None, episodes=None):
    info = json.loads((src / 'meta/info.json').read_text())
    eps = [json.loads(line) for line in open(src / 'meta/episodes.jsonl')]
    stats = {json.loads(line)['episode_index']: line for line in open(src / 'meta/episodes_stats.jsonl')}
    by_task = {}
    for e in eps:
        by_task.setdefault(e['tasks'][0], []).append(e)
    if tasks:
        missing = set(tasks) - set(by_task)
        assert not missing, f'{src.name}: unknown task(s) {missing}; available: {sorted(by_task)}'
        by_task = {t: es for t, es in by_task.items() if t in tasks}
    for task, k in limits.items():
        if task in by_task:
            by_task[task] = by_task[task][:int(k)]
    if episodes:
        by_task = {t: es[:episodes] for t, es in by_task.items()}
    keep = sorted((e for es in by_task.values() for e in es), key=lambda e: e['episode_index'])
    if not keep:
        print(f'{src.name}: no episodes selected, skipped')
        return
    (dst / 'meta').mkdir(parents=True, exist_ok=True)
    for f in ('tasks.jsonl', 'modality.json'):
        if (src / 'meta' / f).exists():
            (dst / 'meta' / f).write_text((src / 'meta' / f).read_text())
    chunk = info['chunks_size']
    vkeys = [k for k, v in info['features'].items() if v['dtype'] == 'video']
    index, new_eps, new_stats = 0, [], []
    for new, e in enumerate(keep):
        old = e['episode_index']
        d = pd.read_parquet(src / info['data_path'].format(episode_chunk=old // chunk, episode_index=old))
        d['episode_index'] = new
        d['index'] = range(index, index + len(d))
        index += len(d)
        out = dst / info['data_path'].format(episode_chunk=new // chunk, episode_index=new)
        out.parent.mkdir(parents=True, exist_ok=True)
        d.to_parquet(out, index=False)
        for vk in vkeys:
            v = dst / info['video_path'].format(episode_chunk=new // chunk, video_key=vk, episode_index=new)
            v.parent.mkdir(parents=True, exist_ok=True)
            if v.is_symlink() or v.exists():
                v.unlink()
            os.symlink((src / info['video_path'].format(episode_chunk=old // chunk, video_key=vk, episode_index=old)).resolve(), v)
        new_eps.append(dict(e, episode_index=new, source_episode_index=old))
        s = json.loads(stats[old])
        s['episode_index'] = new
        new_stats.append(s)
    (dst / 'meta/episodes.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in new_eps))
    (dst / 'meta/episodes_stats.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in new_stats))
    n = len(keep)
    info.update(total_episodes=n, total_frames=index, total_videos=n * len(vkeys),
                total_chunks=(n + chunk - 1) // chunk, splits={'train': f'0:{n}'})
    (dst / 'meta/info.json').write_text(json.dumps(info, indent=4) + '\n')
    counts = {t[:30]: len(es) for t, es in by_task.items()}
    print(f'{src.name}: {n} episodes, {index} frames -> {dst} {counts}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', type=Path, required=True, help='folder with one LeRobot dataset per robot')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--robots', nargs='+', help='robot folders to export (default: all)')
    ap.add_argument('--tasks', nargs='+', help='instructions of the tasks to keep (default: all)')
    ap.add_argument('--K', type=int, help='K-shot split of --dataset: first K episodes of each transfer task')
    ap.add_argument('--dataset', default='dataset_maniskill_prim_q', help='dataset config that defines the K-shot split')
    ap.add_argument('--episodes', type=int, help='keep the first N episodes of every task')
    args = ap.parse_args()
    src = args.src if args.src.is_absolute() else ROOT / args.src
    out = args.out if args.out.is_absolute() else ROOT / args.out
    robots = args.robots or sorted(p.name for p in src.iterdir() if (p / 'meta/info.json').exists())
    split = kshot_split(args.dataset, args.K) if args.K is not None else {}
    for robot in robots:
        build(src / robot, out / robot, split.get(robot, {}), args.tasks, args.episodes)


if __name__ == '__main__':
    main()
