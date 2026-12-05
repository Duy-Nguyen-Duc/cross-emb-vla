# Runs NVIDIA's GR00T N1.5 fine-tuning script (scripts/gr00t_finetune.py of the Isaac-GR00T checkout in GR00T_ROOT)
# with the data configs of this repository importable. Unlike calling that script directly with --num-gpus 1, the GPU
# chosen with CUDA_VISIBLE_DEVICES is kept. All options are the script's own (python baselines/gr00t/finetune.py -h).
#     CUDA_VISIBLE_DEVICES=0 python baselines/gr00t/finetune.py --dataset-path demo_data/maniskill/gr00t/k5/panda \
#         --data-config baselines.gr00t.data_config:SimDataConfig --output-dir runs/gr00t/k5_panda
# Several GPUs: torchrun --standalone --nproc_per_node=<n> baselines/gr00t/finetune.py --num-gpus <n> ...
import importlib.util
import os
import sys
from pathlib import Path

import tyro

REPO = Path(__file__).resolve().parents[2]
GR00T_ROOT = Path(os.environ.get('GR00T_ROOT', REPO.parent / 'Isaac-GR00T'))


def load_script():
    script = GR00T_ROOT / 'scripts/gr00t_finetune.py'
    if not script.exists():
        raise SystemExit(f'{script} not found: run scripts/setup_gr00t_env.sh or set GR00T_ROOT')
    spec = importlib.util.spec_from_file_location('gr00t_finetune', script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == '__main__':
    sys.path[:0] = [str(REPO), str(GR00T_ROOT)]
    ft = load_script()
    config = tyro.cli(ft.ArgsConfig)
    for key, value in vars(config).items():
        print(f'{key}: {value}')
    ft.main(config)
