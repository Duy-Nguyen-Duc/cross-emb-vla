#!/bin/bash
# GR00T N1.5 baseline on a benchmark of this repository: K-shot LeRobot subset -> one fine-tune per robot (NVIDIA's
# recipe: projector + DiT trained, vision tower and language model frozen) -> policy server -> benchmark.
#   BENCH=maniskill K=5 GPU=0 bash scripts/train_gr00t_baseline.sh      # panda, xarm6, widowxai; 6 transfer pairs
#   BENCH=robomimic K=50 GPU=0 bash scripts/train_gr00t_baseline.sh     # rs_panda; Lift, PickPlaceCan, NutAssemblySquare
# Each step is skipped when its output exists; run the same command again after an interruption.
# Variables: BENCH (maniskill), K (5 / 50), GPU (0), ROBOTS, STEPS (10000), BATCH (32), SAVE (1000), OUT (runs/gr00t_<bench>_k<K>),
#   NAME (gr00t_<bench>_k<K>), EPISODES (50 / 150), STEER (0, ManiSkill only), PORT (8101), GR00T_ENV (gr00t),
#   MAIN_ENV (kgraph), GR00T_ROOT (../Isaac-GR00T), EXTRA (extra options of the fine-tuning script)
set -u
BENCH=${BENCH:-maniskill}; GPU=${GPU:-0}; STEPS=${STEPS:-10000}; BATCH=${BATCH:-32}; PORT=${PORT:-8101}; STEER=${STEER:-0}
GR00T_ENV=${GR00T_ENV:-gr00t}; MAIN_ENV=${MAIN_ENV:-kgraph}; EXTRA=${EXTRA:-}
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
export GR00T_ROOT=${GR00T_ROOT:-$ROOT/../Isaac-GR00T}
case $BENCH in
  maniskill) K=${K:-5}; ROBOTS=${ROBOTS:-panda xarm6 widowxai}; EPISODES=${EPISODES:-50}
             DATASET=dataset_maniskill_prim_q; EVAL=eval/run_percept_steering.py
             ( . scripts/renderer_env.sh ) || exit 1 ;;   # check only: the benchmark needs lavapipe (or HOST_RENDERER=1)
  robomimic) K=${K:-50}; ROBOTS=${ROBOTS:-rs_panda}; EPISODES=${EPISODES:-150}
             DATASET=dataset_robomimic_prim_q; EVAL=eval/run_percept_steering_rs.py ;;
  *) echo "BENCH must be maniskill or robomimic"; exit 1 ;;
esac
OUT=${OUT:-runs/gr00t_${BENCH}_k${K}}; NAME=${NAME:-gr00t_${BENCH}_k${K}}; DATA=demo_data/$BENCH/gr00t/k$K
mkdir -p "$OUT"
exec 9> "$OUT/.lock"
flock -n 9 || { echo "$OUT: this chain is already running, nothing launched"; exit 0; }
eval "$(conda shell.bash hook)"
export CUDA_VISIBLE_DEVICES=$GPU PYTHONNOUSERSITE=1 PYTHONPATH="$ROOT"
log() { echo "[$(date -u '+%F %T')] gr00t $BENCH K=$K gpu=$GPU $*"; }
fail() { log "$1 FAILED"; touch "$OUT/CHAIN_FAILED"; exit 1; }
env_python() { conda run -n "$1" python -c 'import sys; print(sys.executable)' 2> /dev/null; }
GR00T_PY=$(env_python "$GR00T_ENV"); MAIN_PY=$(env_python "$MAIN_ENV")
[ -n "$GR00T_PY" ] && [ -n "$MAIN_PY" ] || { echo "conda envs $GR00T_ENV / $MAIN_ENV not found"; exit 1; }
SAVE=${SAVE:-1000}; (( STEPS % SAVE == 0 )) || SAVE=$STEPS

[ -f "$DATA/DONE" ] || { "$MAIN_PY" baselines/gr00t/make_subset.py --src demo_data/$BENCH/lerobot --out "$DATA" \
    --K "$K" --dataset $DATASET --robots $ROBOTS && touch "$DATA/DONE"; } || fail "subset"

CKPTS=()
for robot in $ROBOTS; do
  ck=$OUT/$robot/checkpoint-$STEPS
  if [ ! -f "$ck/experiment_cfg/metadata.json" ]; then
    log "fine-tune $robot ($STEPS steps, batch $BATCH)"
    resume=False; ls -d "$OUT/$robot"/checkpoint-* > /dev/null 2>&1 && resume=True
    "$GR00T_PY" baselines/gr00t/finetune.py --dataset-path "$DATA/$robot" \
      --data-config baselines.gr00t.data_config:SimDataConfig --output-dir "$OUT/$robot" \
      --max-steps "$STEPS" --save-steps "$SAVE" --batch-size "$BATCH" --report-to tensorboard --video-backend decord \
      $( [ $resume = True ] && echo --resume ) $EXTRA >> "$OUT/train_$robot.log" 2>&1 9>&-
    [ -f "$ck/experiment_cfg/metadata.json" ] || fail "fine-tune $robot"
  fi
  CKPTS+=("$robot=$ck")
done

if [ ! -f "eval_results/$NAME/SUMMARY.json" ]; then
  log "policy server on port $PORT"
  "$GR00T_PY" baselines/gr00t/server.py --ckpt "${CKPTS[@]}" --port "$PORT" >> "$OUT/server.log" 2>&1 9>&- &
  SERVER=$!
  trap 'kill $SERVER 2> /dev/null' EXIT
  log "benchmark -> eval_results/$NAME"
  "$MAIN_PY" $EVAL --policy remote --remote 127.0.0.1:$PORT --ckpt "$OUT" --name $NAME \
    --out eval_results/$NAME --steer "$STEER" --episodes "$EPISODES" >> "$OUT/eval.log" 2>&1 9>&-
  [ -f "eval_results/$NAME/SUMMARY.json" ] || fail "benchmark"
fi
log "done: eval_results/$NAME/SUMMARY.json"; touch "$OUT/CHAIN_DONE"
