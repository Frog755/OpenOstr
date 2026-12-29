#!/usr/bin/env python3
"""Interactive 3D MuJoCo viewer for OpenOstr policies (omnidirectional walk/turn and closed-loop bend/crouch).

Usage (host .venv):
    PYTHONPATH="" .venv/bin/python scripts/md_ft/view_policy.py policies/v17_ws_ff35n3/policy_7699.npz --vx 0.15
    PYTHONPATH="" .venv/bin/python scripts/md_ft/view_policy.py runs/v17_custom_v2/v17_omni2/policy_1599.npz --demo
    PYTHONPATH="" .venv/bin/python scripts/md_ft/view_policy.py runs/v17_custom_v2/v17_bend1/policy_899.npz --demo
    PYTHONPATH="" .venv/bin/python scripts/md_ft/view_policy.py runs/v17_custom_v2/v17_bend1/policy_899.npz --pitch 30 --crouch -20
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "md_ft"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "foot_lift"))

import eval_md as E
from ostrbot.walk_env import BipedRefWalkEnv

OMNI_DEMO = [
    ("stand",      3.0, (0.0,   0.0,   0.0)),
    ("fwd +0.18",  5.0, (0.18,  0.0,   0.0)),
    ("turn +0.8",  5.0, (0.0,   0.0,   0.8)),
    ("turn -0.8",  5.0, (0.0,   0.0,  -0.8)),
    ("left +0.12", 5.0, (0.0,   0.12,  0.0)),
    ("right -0.12",5.0, (0.0,  -0.12,  0.0)),
    ("back -0.12", 5.0, (-0.12, 0.0,   0.0)),
    ("stand",      3.0, (0.0,   0.0,   0.0)),
]

BEND_DEMO = [
    ("neutral",       2.5, (0.0,              0.0,    0.0)),
    ("bow +25 deg",   4.0, (math.radians(25), -0.010, -0.20)),
    ("bow +35 deg",   4.0, (math.radians(35), -0.015, -0.30)),
    ("neutral",       2.5, (0.0,              0.0,    0.0)),
    ("crouch -30 mm", 4.0, (0.0,             -0.030,  0.0)),
    ("lean -10 deg",  3.5, (math.radians(-10), 0.0,   0.15)),
    ("neutral",       3.0, (0.0,              0.0,    0.0)),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", help="path to policy_*.npz")
    ap.add_argument("--vx", type=float, default=0.0, help="walk mode: forward velocity m/s")
    ap.add_argument("--vy", type=float, default=0.0, help="walk mode: lateral velocity m/s")
    ap.add_argument("--wz", type=float, default=0.0, help="walk mode: yaw rate rad/s")
    ap.add_argument("--pitch", type=float, default=0.0, help="bend mode: target trunk pitch deg (+ forward bow)")
    ap.add_argument("--crouch", type=float, default=0.0, help="bend mode: target trunk height delta mm (e.g. -25)")
    ap.add_argument("--neck", type=float, default=0.0, help="bend mode: target neck pitch deg")
    ap.add_argument("--demo", action="store_true", help="cycle through a multi-skill demo sequence")
    ap.add_argument("--ideal", action="store_true", help="disable backlash/springs/gyro noise (default: realistic)")
    ap.add_argument("--com-shift-mm", type=float, default=0.0, help="extra fore-aft CoM shift mm")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier (1.0 = realtime)")
    a = ap.parse_args()

    pol = E.load_policy(a.policy)
    meta = pol.meta
    task = meta.get("task", "walk")
    plant_tuple = (float(meta.get("kp_scale", 1.0)), meta.get("config", E.OLD_CONFIG), meta.get("default_pose"))
    cfg = E.base_cfg(plant_tuple, play=not a.ideal)
    if a.com_shift_mm != 0.0 and cfg.get("body", {}).get("measured"):
        cs = list(cfg["body"]["measured"].get("com_shift", [0.0, 0.0]))
        cs[0] = float(cs[0]) + a.com_shift_mm / 1000.0
        cfg["body"]["measured"]["com_shift"] = cs

    env = BipedRefWalkEnv(cfg, randomize=False)
    env.reset(seed=1, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    runner = E.Runner(env, pol, gyro_sigma=0.0 if a.ideal else 0.8, seed=1)

    if a.demo:
        schedule = BEND_DEMO if task == "bend" else OMNI_DEMO
    elif task == "bend":
        schedule = [("custom", 1e9, (math.radians(a.pitch), a.crouch / 1000.0, math.radians(a.neck)))]
    else:
        schedule = [("custom", 1e9, (a.vx, a.vy, a.wz))]

    print(f"[viewer] {a.policy} | task={task} | {'IDEAL' if a.ideal else 'REALISTIC'} | close window to exit")
    seg_idx, seg_t = 0, 0.0
    cur_cmd = np.zeros(3, dtype=np.float64)
    last_label = None

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = env.data.xpos[env.trunk]
        viewer.cam.distance = 0.55
        viewer.cam.elevation = -18.0
        viewer.cam.azimuth = 135.0
        while viewer.is_running():
            t0 = time.perf_counter()
            label, dur, tgt = schedule[seg_idx]
            if label != last_label:
                print(f"  -> [{label}] cmd={np.round(tgt, 3).tolist()}", flush=True)
                last_label = label
            # Smoothly slew command for bend mode (0.6s ramp), direct for walk
            tgt_arr = np.asarray(tgt, dtype=np.float64)
            if task == "bend":
                cur_cmd = cur_cmd + np.clip(tgt_arr - cur_cmd, -0.04, 0.04)
            else:
                cur_cmd = tgt_arr
            runner.step(cur_cmd)
            viewer.cam.lookat[0] = env.data.xpos[env.trunk, 0]
            viewer.cam.lookat[1] = env.data.xpos[env.trunk, 1]
            viewer.sync()
            seg_t += env.dt
            if seg_t >= dur:
                seg_t = 0.0
                seg_idx = (seg_idx + 1) % len(schedule)
            # Auto-reset if fallen in demo mode
            if E.tilt_of(env) > 75.0:
                print(f"  [fell at {label}, resetting...]", flush=True)
                env.reset(seed=1, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
                runner = E.Runner(env, pol, gyro_sigma=0.0 if a.ideal else 0.8, seed=1)
                cur_cmd[:] = 0.0
            sleep_s = env.dt / max(a.speed, 0.1) - (time.perf_counter() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
