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
#   bash scripts/md_ft/cloud_train.sh v3_all       # v3 omni walk + bend on v17_planA_11s
#   bash scripts/md_ft/cloud_train.sh v3_toprone   # Policy C: ground-roll (fallen -> prone) on v17_planA_11s
#   bash scripts/md_ft/cloud_train.sh v3_getup     # Policy B: prone -> standing get-up on v17_planA_11s
#   bash scripts/md_ft/cloud_train.sh v3_recover   # Both Policy C + Policy B on v17_planA_11s
#   bash scripts/md_ft/cloud_train.sh all
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PY="${TRAIN_PY:-.venv-train/bin/python}"
OUT="${OUT_DIR:-runs/v17_custom_v2}"
STAGE="${1:-all}"

run_omni1() {
    echo "=== [Stage 1A] omni1: Omnidirectional walk + turn-in-place on v17 (warm-start from w1@2899) ==="
    "$PY" scripts/md_ft/train_md.py v17_omni1 \
        --out "$OUT" \
        --init policies/md_v14_w1/model_2899.pt \
        --init-critic-warmup \
        --pose-surgery \
        --plant v17 \
        --default-pose configs/poses/v17_c0.json \
        --envs 4096 \
        --iterations 900 \
        --critic-warmup 40 \
        --init-std 0.15 \
        --entropy 0.004 \
        --cmd-x -0.15 0.25 \
        --cmd-y -0.15 0.15 \
        --cmd-z -1.0 1.0 \
        --turn-frac 0.20 \
        --strafe-frac 0.15 \
        --back-frac 0.10 \
        --lin-var 0.05 \
        --lin-weight 2.5 \
        --ang-var 0.25 \
        --ang-weight 4.0 \
        --progress-weight 3.0 \
        --yaw-progress-weight 3.5 \
        --hip-roll-std 0.22 \
        --air-min 0.08 \
        --air-weight 8.0 \
        --clamp-targets \
        --encoder-bias-deg 1.0 \
        --trunk-mass-scale 0.85 1.15 \
        --head-mass 115 135 \
        --head-com 5.0 \
        --lateral-scale 0.5 2.0 \
        --delay 0.02 0.04 \
        --seed 42 | tee "$OUT/v17_omni1.log"
    "$PY" scripts/md_ft/export_md.py "$OUT/v17_omni1/model_899.pt"
}

run_omni2() {
    echo "=== [Stage 1B] omni2: Harden DR + Sim2Real polish on v17 ==="
    "$PY" scripts/md_ft/train_md.py v17_omni2 \
        --out "$OUT" \
        --resume "$OUT/v17_omni1/model_899.pt" \
        --resume-critic-warmup 30 \
        --plant v17 \
        --default-pose configs/poses/v17_c0.json \
        --envs 4096 \
        --iterations 700 \
        --entropy 0.002 \
        --cmd-x -0.15 0.25 \
        --cmd-y -0.15 0.15 \
        --cmd-z -1.0 1.0 \
        --turn-frac 0.20 \
        --strafe-frac 0.15 \
        --back-frac 0.10 \
        --lin-var 0.04 \
        --lin-weight 2.5 \
        --ang-var 0.18 \
        --ang-weight 4.0 \
        --progress-weight 3.0 \
        --yaw-progress-weight 3.5 \
        --hip-roll-std 0.22 \
        --air-min 0.08 \
        --air-weight 8.0 \
        --pitch-weight 0.8 \
        --pitch-std 6.5 \
        --stand-neck 2.5 0.1 \
        --stand-com 1.5 5.0 \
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
    "$PY" scripts/md_ft/export_md.py "$OUT/v17_omni2/model_1599.pt"
}

run_bend1() {
    echo "=== [Stage 2] bend1: Closed-loop bend / bow / crouch / neck skill on v17 ==="
    local INIT_CKPT="$OUT/v17_omni2/model_1599.pt"
    local INIT_FLAG=(--init "$INIT_CKPT")
    if [ ! -f "$INIT_CKPT" ]; then
        echo "Note: $INIT_CKPT not found, falling back to warm-start from policies/md_v14_w1/model_2899.pt"
        INIT_FLAG=(--init policies/md_v14_w1/model_2899.pt --pose-surgery)
    fi
    "$PY" scripts/md_ft/train_md.py v17_bend1 \
        --out "$OUT" \
        --task bend \
        "${INIT_FLAG[@]}" \
        --plant v17 \
        --default-pose configs/poses/v17_c0.json \
        --envs 4096 \
        --iterations 900 \
        --critic-warmup 50 \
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
    "$PY" scripts/md_ft/export_md.py "$OUT/v17_bend1/model_899.pt"
}

run_v3_planA11() {
    echo "=== [v3] Straight-line yaw-lock + accurate turn speed on v17_planA_11s (433 g, 11 servos) ==="
    local OUT3="runs/v17_planA11_v3"
    mkdir -p "$OUT3"
    "$PY" scripts/md_ft/train_md.py v3_omni_planA11 \
        --out "$OUT3" \
        --init "$OUT/v17_omni2/model_1599.pt" \
        --init-critic-warmup \
        --plant v17_planA_11s \
        --default-pose configs/poses/v17_c0.json \
        --envs 4096 \
        --iterations 600 \
        --critic-warmup 30 \
        --init-std 0.12 \
        --entropy 0.002 \
        --cmd-x -0.15 0.25 \
        --cmd-y -0.15 0.15 \
        --cmd-z -1.0 1.0 \
        --turn-frac 0.20 \
        --strafe-frac 0.15 \
        --back-frac 0.10 \
        --lin-var 0.04 \
        --lin-weight 2.5 \
        --ang-var 0.06 \
        --ang-weight 4.5 \
        --progress-weight 3.0 \
        --yaw-progress-weight 3.0 \
        --straight-yaw-weight 2.5 \
        --hip-roll-std 0.22 \
        --air-min 0.08 \
        --air-weight 8.0 \
        --pitch-weight 0.8 \
        --pitch-std 6.5 \
        --stand-neck 2.5 0.1 \
        --stand-com 1.5 5.0 \
        --clamp-targets \
        --encoder-bias-deg 1.0 \
        --trunk-mass-scale 0.85 1.15 \
        --head-mass 78 102 \
        --head-com 5.0 \
        --lateral-scale 0.4 4.0 \
        --struct-scale hip_pitch 0.7 4.0 \
        --tilt-pitch -6 6 \
        --tilt-rate 1.0 \
        --delay 0.02 0.05 \
        --seed 42 | tee "$OUT3/v3_omni_planA11.log"
    "$PY" scripts/md_ft/export_md.py "$OUT3/v3_omni_planA11/model_599.pt"
}

run_v3_bend_planA11() {
    echo "=== [v3] Closed-loop bend / crouch / neck on v17_planA_11s (433 g, 11 servos) ==="
    local OUT3="runs/v17_planA11_v3"
    mkdir -p "$OUT3"
    "$PY" scripts/md_ft/train_md.py v3_bend_planA11 \
        --out "$OUT3" \
        --task bend \
        --init "$OUT/v17_bend1/model_899.pt" \
        --plant v17_planA_11s \
        --default-pose configs/poses/v17_c0.json \
        --envs 4096 \
        --iterations 400 \
        --critic-warmup 25 \
        --init-std 0.10 \
        --entropy 0.002 \
        --bend-pitch -14 37 \
        --clamp-targets \
        --encoder-bias-deg 1.0 \
        --trunk-mass-scale 0.85 1.15 \
        --head-mass 78 102 \
        --head-com 5.0 \
        --lateral-scale 0.4 4.0 \
        --struct-scale hip_pitch 0.7 4.0 \
        --delay 0.02 0.05 \
        --seed 42 | tee "$OUT3/v3_bend_planA11.log"
    "$PY" scripts/md_ft/export_md.py "$OUT3/v3_bend_planA11/model_399.pt"
}

run_v3_toprone_planA11() {
    echo "=== [v3] Policy C (toprone): ground-roll fallen -> prone on v17_planA_11s (433 g, 11 servos, v17_c0 pose) ==="
    local OUT3="runs/v17_planA11_v3"
    mkdir -p "$OUT3"
    "$PY" scripts/md_ft/train_md.py v3_toprone_planA11 \
        --out "$OUT3" \
        --task toprone \
        --init policies/v16_c1/policy_1499.npz \
        --pose-surgery \
        --plant v17_planA_11s \
        --default-pose configs/poses/v17_c0.json \
        --roll-start-deg 180 \
        --envs 4096 \
        --iterations 600 \
        --critic-warmup 30 \
        --init-std 0.20 \
        --entropy 0.004 \
        --clamp-targets \
        --excess-weight 1.0 \
        --encoder-bias-deg 1.0 \
        --trunk-mass-scale 0.85 1.15 \
        --head-mass 78 102 \
        --head-com 5.0 \
        --lateral-scale 0.4 4.0 \
        --struct-scale hip_pitch 0.7 4.0 \
        --torque-scale 0.65 1.05 \
        --backdrive-weight 0.5 \
        --limit-weight 0.3 \
        --error-weight 0.2 \
        --delay 0.02 0.05 \
        --seed 42 | tee "$OUT3/v3_toprone_planA11.log"
    "$PY" scripts/md_ft/export_md.py "$OUT3/v3_toprone_planA11/model_599.pt"
}

run_v3_getup_planA11() {
    echo "=== [v3] Policy B (velstand/getup): prone -> standing on v17_planA_11s (433 g, 11 servos, v17_c0 pose) ==="
    local OUT3="runs/v17_planA11_v3"
    mkdir -p "$OUT3"
    "$PY" scripts/md_ft/train_md.py v3_getup_planA11 \
        --out "$OUT3" \
        --task velstand \
        --init policies/v16_qb1/policy_1599.npz \
        --pose-surgery \
        --plant v17_planA_11s \
        --default-pose configs/poses/v17_c0.json \
        --envs 4096 \
        --iterations 600 \
        --critic-warmup 30 \
        --init-std 0.12 \
        --entropy 0.002 \
        --prone-weight 0.7 \
        --ramp-prone 0.4 \
        --air-min 0.08 \
        --air-weight 3.0 \
        --lin-var 0.05 \
        --ang-var 0.5 \
        --lin-weight 2.0 \
        --progress-weight 3.0 \
        --pitch-weight 1.0 \
        --pitch-std 5.7 \
        --cmd-x -0.1 0.3 \
        --clamp-targets \
        --excess-weight 1.0 \
        --encoder-bias-deg 1.0 \
        --trunk-mass-scale 0.85 1.15 \
        --head-mass 78 102 \
        --head-com 5.0 \
        --lateral-scale 0.4 4.0 \
        --struct-scale hip_pitch 0.7 4.0 \
        --torque-scale 0.6 1.0 \
        --backdrive-weight 1.0 \
        --limit-weight 0.5 \
        --error-weight 0.3 \
        --delay 0.02 0.05 \
        --seed 42 | tee "$OUT3/v3_getup_planA11.log"
    "$PY" scripts/md_ft/export_md.py "$OUT3/v3_getup_planA11/model_599.pt"
}

mkdir -p "$OUT"
case "$STAGE" in
    omni1)      run_omni1 ;;
    omni2)      run_omni2 ;;
    bend1)      run_bend1 ;;
    v3_omni)    run_v3_planA11 ;;
    v3_bend)    run_v3_bend_planA11 ;;
    v3_toprone) run_v3_toprone_planA11 ;;
    v3_getup)   run_v3_getup_planA11 ;;
    v3_recover) run_v3_toprone_planA11 && run_v3_getup_planA11 ;;
    v3_all)     run_v3_planA11 && run_v3_bend_planA11 ;;
    all)        run_omni1 && run_omni2 && run_bend1 ;;
    *)          echo "Usage: $0 {omni1|omni2|bend1|v3_omni|v3_bend|v3_toprone|v3_getup|v3_recover|v3_all|all}" >&2; exit 2 ;;
esac
