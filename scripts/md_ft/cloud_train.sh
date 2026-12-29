#!/usr/bin/env bash
# Cloud GPU (RTX 4090 / A100) training script for OpenOstr v17:
#   Stage 1A (omni1): Bootstrap omnidirectional walk + turn-in-place from microduck alpha_walking.onnx on v17 (1000 iters, ~45 min on 4090)
#   Stage 1B (omni2): Harden DR (wider structure springs, trunk mass, delay, pitch/tilt) & polish calm standing (800 iters, ~35 min on 4090)
#   Stage 2  (bend1): Closed-loop bend / bow / crouch / neck skill (--task bend) initialized from omni2 actor (1000 iters, ~40 min on 4090)
#
# Usage on cloud machine (after `bash scripts/setup_train.sh`):
#   bash scripts/md_ft/cloud_train.sh omni1
#   bash scripts/md_ft/cloud_train.sh omni2
#   bash scripts/md_ft/cloud_train.sh bend1
#   bash scripts/md_ft/cloud_train.sh all
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PY="${TRAIN_PY:-.venv-train/bin/python}"
OUT="${OUT_DIR:-runs/v17_custom}"
STAGE="${1:-all}"

run_omni1() {
    echo "=== [Stage 1A] omni1: Bootstrap omnidirectional walk + turn-in-place on v17 ==="
    "$PY" scripts/md_ft/train_md.py v17_omni1 \
        --out "$OUT" \
        --onnx models/microduck_policies/alpha_walking.onnx \
        --plant v17 \
        --default-pose configs/poses/v17_c0.json \
        --envs 4096 \
        --iterations 1000 \
        --critic-warmup 60 \
        --init-std 0.15 \
        --entropy 0.003 \
        --cmd-x -0.15 0.25 \
        --cmd-y -0.15 0.15 \
        --cmd-z -1.0 1.0 \
        --turn-frac 0.22 \
        --strafe-frac 0.18 \
        --back-frac 0.12 \
        --lin-var 0.02 \
        --lin-weight 3.0 \
        --ang-var 0.08 \
        --ang-weight 3.0 \
        --progress-weight 2.0 \
        --yaw-progress-weight 2.0 \
        --hip-roll-std 0.20 \
        --air-min 0.08 \
        --air-weight 3.0 \
        --pitch-weight 1.0 \
        --pitch-std 6.0 \
        --clamp-targets \
        --encoder-bias-deg 1.0 \
        --trunk-mass-scale 0.85 1.15 \
        --head-mass 115 135 \
        --head-com 5.0 \
        --lateral-scale 0.5 2.0 \
        --delay 0.02 0.04 \
        --seed 42 | tee "$OUT/v17_omni1.log"
    "$PY" scripts/md_ft/export_md.py "$OUT/v17_omni1/model_999.pt"
}

run_omni2() {
    echo "=== [Stage 1B] omni2: Harden DR + Sim2Real polish on v17 ==="
    "$PY" scripts/md_ft/train_md.py v17_omni2 \
        --out "$OUT" \
        --resume "$OUT/v17_omni1/model_999.pt" \
        --resume-critic-warmup 30 \
        --plant v17 \
        --default-pose configs/poses/v17_c0.json \
        --envs 4096 \
        --iterations 800 \
        --entropy 0.002 \
        --cmd-x -0.15 0.25 \
        --cmd-y -0.15 0.15 \
        --cmd-z -1.0 1.0 \
        --turn-frac 0.22 \
        --strafe-frac 0.18 \
        --back-frac 0.12 \
        --lin-var 0.02 \
        --lin-weight 3.0 \
        --ang-var 0.08 \
        --ang-weight 3.0 \
        --progress-weight 2.0 \
        --yaw-progress-weight 2.0 \
        --hip-roll-std 0.20 \
        --air-min 0.08 \
        --air-weight 3.5 \
        --pitch-weight 1.0 \
        --pitch-std 5.7 \
        --stand-neck 3.0 0.1 \
        --stand-com 2.0 5.0 \
        --clamp-targets \
        --encoder-bias-deg 1.0 \
        --trunk-mass-scale 0.82 1.18 \
        --head-mass 115 135 \
        --head-com 5.0 \
        --lateral-scale 0.4 4.0 \
        --struct-scale hip_pitch 0.7 4.0 \
        --tilt-pitch -6 6 \
        --tilt-rate 1.0 \
        --delay 0.02 0.05 \
        --seed 42 | tee "$OUT/v17_omni2.log"
    "$PY" scripts/md_ft/export_md.py "$OUT/v17_omni2/model_1799.pt"
}

run_bend1() {
    echo "=== [Stage 2] bend1: Closed-loop bend / bow / crouch / neck skill on v17 ==="
    local INIT_CKPT="$OUT/v17_omni2/model_1799.pt"
    local INIT_FLAG=(--init "$INIT_CKPT")
    if [ ! -f "$INIT_CKPT" ]; then
        echo "Note: $INIT_CKPT not found, falling back to warm-start from alpha_walking.onnx"
        INIT_FLAG=(--onnx models/microduck_policies/alpha_walking.onnx)
    fi
    "$PY" scripts/md_ft/train_md.py v17_bend1 \
        --out "$OUT" \
        --task bend \
        "${INIT_FLAG[@]}" \
        --plant v17 \
        --default-pose configs/poses/v17_c0.json \
        --envs 4096 \
        --iterations 1000 \
        --critic-warmup 60 \
        --init-std 0.15 \
        --entropy 0.003 \
        --bend-pitch -14 37 \
        --clamp-targets \
        --encoder-bias-deg 1.0 \
        --trunk-mass-scale 0.82 1.18 \
        --head-mass 115 135 \
        --head-com 5.0 \
        --lateral-scale 0.4 4.0 \
        --struct-scale hip_pitch 0.7 4.0 \
        --delay 0.02 0.05 \
        --seed 42 | tee "$OUT/v17_bend1.log"
    "$PY" scripts/md_ft/export_md.py "$OUT/v17_bend1/model_999.pt"
}

mkdir -p "$OUT"
case "$STAGE" in
    omni1) run_omni1 ;;
    omni2) run_omni2 ;;
    bend1) run_bend1 ;;
    all)   run_omni1 && run_omni2 && run_bend1 ;;
    *)     echo "Usage: $0 {omni1|omni2|bend1|all}" >&2; exit 2 ;;
esac
