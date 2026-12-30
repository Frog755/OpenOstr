#!/usr/bin/env python3
"""Interactive 3D MuJoCo viewer for OpenOstr policies (omnidirectional walk/turn, closed-loop bend/crouch,
and ground-roll + get-up recovery chain).

Usage (host .venv):
    PYTHONPATH="" .venv/bin/python scripts/md_ft/view_policy.py policies/v17_ws_ff35n3/policy_7699.npz --vx 0.15
    PYTHONPATH="" .venv/bin/python scripts/md_ft/view_policy.py runs/v17_planA11_v3/v3_omni_planA11/policy_599.npz --demo
    PYTHONPATH="" .venv/bin/python scripts/md_ft/view_policy.py runs/v17_planA11_v3/v3_bend_planA11/policy_399.npz --demo
    PYTHONPATH="" .venv/bin/python scripts/md_ft/view_policy.py runs/v17_planA11_v3/v3_omni_planA11/policy_599.npz \
        --mode recover --toprone policies/v16_c1/policy_1499.npz --getup policies/v16_qb1/policy_1599.npz --roll-deg 180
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
    ap.add_argument("--mode", choices=("auto", "recover"), default="auto", help="auto: single policy; recover: C->B->A chain")
    ap.add_argument("--toprone", default=None, help="recover mode: Policy C (toprone) .npz path")
    ap.add_argument("--getup", default=None, help="recover mode: Policy B (velstand/getup) .npz path")
    ap.add_argument("--roll-deg", type=float, default=180.0, help="recover mode: initial fallen roll deg (0=prone, 90=side, 180=supine)")
    ap.add_argument("--config", default=None, help="override CPU physics YAML config")
    ap.add_argument("--ideal", action="store_true", help="disable backlash/springs/gyro noise (default: realistic)")
    ap.add_argument("--com-shift-mm", type=float, default=0.0, help="extra fore-aft CoM shift mm")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier (1.0 = realtime)")
    a = ap.parse_args()

    if a.mode == "recover":
        import eval_recover as R
        if not a.toprone or not a.getup:
            ap.error("--mode recover requires --toprone and --getup")
        pol_a = E.load_policy(a.policy)
        pol_b = E.load_policy(a.getup)
        pol_c = E.load_policy(a.toprone)
        cfg_path = a.config or pol_a.meta.get("config", "configs/robot_v17_planA_11s_p8000.yaml")
        env = R.make_recovery_env(cfg_path, pol_b.meta.get("default_pose"), not a.ideal, a.com_shift_mm)
        def_b = np.asarray(pol_b.meta.get("default_pose", env.default), dtype=np.float64)
        roll_cycle = [a.roll_deg] if not a.demo else [180.0, 90.0, -135.0, 0.0]
        cycle_idx = 0

        def _reset_fallen(rdeg: float):
            R.drop_fallen_pose(env, roll_deg=rdeg, pitch_deg=90.0, random_joints=(abs(rdeg) > 120.0), seed=10 + cycle_idx)
            rn = R.MultiPolicyRunner(env, gyro_sigma=0.0 if a.ideal else 0.8, seed=1 + cycle_idx)
            phi0, _, _, _, _ = R._state_metrics(env, def_b)
            if phi0 > R.PRONE_COS:
                rn.set_policy(pol_b, handover=True)
                return rn, "GETUP(B)", 0.0, 0.0
            rn.set_policy(pol_c, handover=True)
            return rn, "TOPRONE(C)", 0.0, 0.0

        runner, phase, hold_s, phase_t = _reset_fallen(roll_cycle[0])
        print(f"[viewer] RECOVER C->B->A | roll={roll_cycle[0]:+.0f}deg | {cfg_path} | close window to exit", flush=True)
        print(f"  -> [{phase}]", flush=True)
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.lookat[:] = env.data.xpos[env.trunk]
            viewer.cam.distance = 0.55
            viewer.cam.elevation = -18.0
            viewer.cam.azimuth = 135.0
            while viewer.is_running():
                t0 = time.perf_counter()
                cmd = np.array([a.vx if a.vx != 0.0 else 0.15, a.vy, a.wz]) if (phase == "WALK(A)" and phase_t > 1.5) else np.zeros(3)
                runner.step(cmd)
                phase_t += env.dt
                phi, up, rate, pose_err, _ = R._state_metrics(env, def_b)
                if phase == "TOPRONE(C)":
                    hold_s = hold_s + env.dt if (phi > R.PRONE_COS and rate < R.STILL_RATE) else 0.0
                    if hold_s >= R.PRONE_HOLD_S:
                        phase, hold_s, phase_t = "GETUP(B)", 0.0, 0.0
                        runner.set_policy(pol_b, handover=True)
                        print(f"  -> [{phase}] (prone achieved)", flush=True)
                    elif phase_t > R.TOPRONE_MAX_S:
                        cycle_idx += 1
                        runner, phase, hold_s, phase_t = _reset_fallen(roll_cycle[cycle_idx % len(roll_cycle)])
                        print(f"  [C timeout, reset -> {phase}]", flush=True)
                elif phase == "GETUP(B)":
                    hold_s = hold_s + env.dt if (up > R.UPRIGHT_COS and pose_err < R.UPRIGHT_POSE_RAD) else 0.0
                    if hold_s >= R.UPRIGHT_HOLD_S:
                        phase, hold_s, phase_t = "WALK(A)", 0.0, 0.0
                        runner.set_policy(pol_a, handover=True)
                        print(f"  -> [{phase}] (standing achieved, walking in 1.5s)", flush=True)
                    elif phase_t > R.GETUP_MAX_S:
                        cycle_idx += 1
                        runner, phase, hold_s, phase_t = _reset_fallen(roll_cycle[cycle_idx % len(roll_cycle)])
                        print(f"  [B timeout, reset -> {phase}]", flush=True)
                else:
                    if E.tilt_of(env) > 45.0:
                        next_p = "GETUP(B)" if phi > R.PRONE_COS else "TOPRONE(C)"
                        runner.set_policy(pol_b if next_p == "GETUP(B)" else pol_c, handover=True)
                        phase, hold_s, phase_t = next_p, 0.0, 0.0
                        print(f"  -> [FALL -> {phase}]", flush=True)
                    elif a.demo and phase_t > 5.0:
                        cycle_idx += 1
                        rdeg = roll_cycle[cycle_idx % len(roll_cycle)]
                        runner, phase, hold_s, phase_t = _reset_fallen(rdeg)
                        print(f"  -> [DEMO DROP roll={rdeg:+.0f}deg -> {phase}]", flush=True)
                viewer.cam.lookat[0] = env.data.xpos[env.trunk, 0]
                viewer.cam.lookat[1] = env.data.xpos[env.trunk, 1]
                viewer.sync()
                sleep_s = env.dt / max(a.speed, 0.1) - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        return 0

    pol = E.load_policy(a.policy)
    meta = pol.meta
    task = meta.get("task", "walk")
    plant_tuple = (float(meta.get("kp_scale", 1.0)), a.config or meta.get("config", E.OLD_CONFIG), meta.get("default_pose"))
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
