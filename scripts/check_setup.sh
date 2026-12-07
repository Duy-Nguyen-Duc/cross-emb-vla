#!/bin/bash
# Checks the installation (inside the conda env).
#   bash scripts/check_setup.sh
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
MANISKILL_ROOT=${MANISKILL_ROOT:-$ROOT/../ManiSkill}
fail=0
ok() { echo "  OK   $*"; }
bad() { echo "  FAIL $*"; fail=1; }
export PYTHONPATH=$ROOT PYTHONNOUSERSITE=1

echo "python / torch"
python - <<'PY' && ok "torch cu124 import" || bad "torch import"
import sys, torch
assert sys.version_info[:2] == (3, 10), sys.version
assert torch.__version__.startswith("2.6.0"), torch.__version__
print("   ", torch.__version__, "cuda available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY
python - <<'PY' && ok "repository imports + CPU forward of the motion-aware stage 1" || bad "repository imports"
import torch, model.stage1_graph as s1, model.stage3_elora, model.geometry_tokens, data.data_config as dc
m = s1.build_model(dict(class_name="Stage1KinematicGraph", text_encoder="table", graph_temporal=True)).eval()
b = dict(rel_state=torch.randn(2, 32, 8), progress=torch.rand(2, 32), embodiment_id=torch.tensor([1, 0]),
         language=["Pick up the cube.", "Push the cube across the surface to the target location."], qpos=torch.randn(2, 32, 12))
with torch.no_grad(): out = m(b)
assert tuple(out["recon"].shape) == (2, 32, 8) and "panda_rel_prim_q" in dc.DATA_CONFIG_MAP
PY

echo "ManiSkill fork"
[ -d "$MANISKILL_ROOT" ] && ok "checkout at $MANISKILL_ROOT" || bad "no checkout at $MANISKILL_ROOT (set MANISKILL_ROOT)"
c=$(git -C "$MANISKILL_ROOT" rev-parse HEAD 2> /dev/null); [ "$c" = 52e1eb21dbe1fee29d18df223dc913d06b043481 ] && ok "commit $c" || bad "commit $c != 52e1eb21"
grep -q MS_RENDER_BACKEND "$MANISKILL_ROOT/mani_skill/envs/utils/system/backend.py" 2> /dev/null && ok "renderer patch applied" || bad "renderer patch not applied (scripts/setup_env.sh)"
python -c "import mani_skill, os; p = os.path.realpath(mani_skill.__file__); assert p.startswith(os.path.realpath('$MANISKILL_ROOT')), p" 2> /dev/null && ok "mani_skill imports from the fork" || bad "mani_skill imports from elsewhere"
for r in panda_wristcam xarm6_robotiq_wristcam widowxai_wristcam; do
  python -c "import mani_skill.agents.robots; from mani_skill.agents.registration import REGISTERED_AGENTS as R; assert '$r' in R, list(R)[:5]" 2> /dev/null && ok "robot $r registered" || bad "robot $r missing"
done
A=${MS_ASSET_DIR:-$HOME/.maniskill}
[ -f "$A/data/robots/widowxai/wxai_base.urdf" ] && ok "widowxai asset" || bad "widowxai asset missing: python -m mani_skill.utils.download_asset -y widowxai"
[ -f "$A/data/robots/widowxai/meshes/link_3.stl.convex.stl" ] && ok "widowxai convex collision meshes" || bad "widowxai convex collision meshes missing (motion planning never succeeds): rerun scripts/setup_env.sh"
[ -d "$A/data/robots/xarm6" ] && ok "xarm6 asset" || bad "xarm6 asset missing: python -m mani_skill.utils.download_asset -y xarm6"

echo "repository assets"
for f in assets/kinematic_graphs/panda.json assets/kinematic_graphs/xarm6.json assets/kinematic_graphs/widowxai.json assets/kinematic_graphs/qpos_layout.json assets/wrist_camera/wrist_cameras.json config/dataset/dataset_maniskill_prim_q.yaml eval/maniskill_spec.json; do
  [ -f "$f" ] && ok "$f" || bad "$f missing"
done

echo "pretrained caches"
python - <<'PY' && ok "t5-base, Depth-Anything-V2-Metric-Indoor-Small, dinov2_vitb14_reg" || bad "pretrained caches (run scripts/setup_env.sh with internet access, see README)"
import os; os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import T5EncoderModel, T5Tokenizer, AutoModelForDepthEstimation
import torch
T5EncoderModel.from_pretrained("t5-base"); T5Tokenizer.from_pretrained("t5-base")
AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg", skip_validation=True)
PY
python - <<'PY' && ok "Depth-Anything-V2 image processor (steering with --depth da2)" || echo "  [--] Depth-Anything-V2 image processor not cached: only needed for steering with --depth da2 (scripts/setup_env.sh)"
import os; os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoImageProcessor
AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
PY
python - <<'PY' && ok "owlv2-base-patch16-ensemble, sam-vit-base (steering with --detector owlv2)" || echo "  [--] OWLv2 / SAM not cached: only needed for steering with --detector owlv2 (scripts/setup_env.sh)"
import os; os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import Owlv2ForObjectDetection, Owlv2Processor, SamModel, SamProcessor
Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble"); Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble")
SamProcessor.from_pretrained("facebook/sam-vit-base"); SamModel.from_pretrained("facebook/sam-vit-base")
PY

echo "software Vulkan renderer (lavapipe)"
if . scripts/renderer_env.sh 2> /dev/null; then
  if [ "${HOST_RENDERER:-0}" = 1 ]; then echo "  WARN HOST_RENDERER=1: host Vulkan device, not the reference protocol (pixels differ from lavapipe)"
  else ok "lavapipe ICD $VK_ICD_FILENAMES"; fi
else
  bad "no lavapipe renderer: export VK_FALLBACK_ROOT or VK_ICD_FILENAMES (README, Troubleshooting), or HOST_RENDERER=1 for the host-renderer protocol"
fi
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-$(mktemp -d)} LP_NUM_THREADS=${LP_NUM_THREADS:-4}
python - <<'PY' 2> /dev/null && ok "PickCube-v1 / panda_wristcam renders 256x256 third-view + wrist rgb" || bad "ManiSkill rgb render (Vulkan / renderer setup)"
import gymnasium as gym, mani_skill.envs, numpy as np
env = gym.make("PickCube-v1", obs_mode="rgb", robot_uids="panda_wristcam", sim_backend="physx_cpu",
               sim_config=dict(control_freq=20, sim_freq=100), sensor_configs=dict(shader_pack="default", width=256, height=256),
               control_mode="pd_ee_delta_pose")
obs, _ = env.reset(seed=2025)
cams = obs["sensor_data"]
for c in ("third_view_camera", "hand_camera"):
    assert tuple(np.asarray(cams[c]["rgb"]).shape[-3:]) == (256, 256, 3), (c, np.asarray(cams[c]["rgb"]).shape)
env.close()
PY

echo "This script exports nothing to your shell: keep VK_FALLBACK_ROOT or VK_ICD_FILENAMES (or HOST_RENDERER=1) exported"
echo "for scripts/prepare_data.sh and the ManiSkill benchmark, which select the renderer from them."
[ $fail = 0 ] && echo "ALL CHECKS PASSED" || { echo "SOME CHECKS FAILED"; exit 1; }
