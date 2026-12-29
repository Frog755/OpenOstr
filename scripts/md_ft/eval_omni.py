#!/usr/bin/env python3
"""Local realistic CPU evaluator for omnidirectional walk/turn and closed-loop bend/crouch policies.

Runs in the host .venv (Python 3.11 + MuJoCo 3.2.7, 2 ms physics with measured backlash, structure springs,
10-bit encoder quantization, and gyro noise).

Usage:
    PYTHONPATH="" .venv/bin/python scripts/md_ft/eval_omni.py POLICY.npz
    PYTHONPATH="" .venv/bin/python scripts/md_ft/eval_omni.py POLICY.npz --mode bend
    PYTHONPATH="" .venv/bin/python scripts/md_ft/eval_omni.py POLICY.npz --com-shift-mm -5
"""
from __future__ import annotations

import argparse
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "md_ft"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "foot_lift"))

import eval_md as E
from ostrbot.walk_env import BipedRefWalkEnv

OMNI_CMDS = [
    ("stand",      (0.0,   0.0,   0.0)),
    ("fwd +0.15",  (0.15,  0.0,   0.0)),
    ("fwd +0.25",  (0.25,  0.0,   0.0)),
    ("back -0.10", (-0.10, 0.0,   0.0)),
    ("back -0.15", (-0.15, 0.0,   0.0)),
    ("left +0.10", (0.0,   0.10,  0.0)),
    ("right -0.10",(0.0,  -0.10,  0.0)),
    ("left +0.15", (0.0,   0.15,  0.0)),
    ("turn +0.5",  (0.0,   0.0,   0.5)),
    ("turn -0.5",  (0.0,   0.0,  -0.5)),
    ("turn +1.0",  (0.0,   0.0,   1.0)),
    ("turn -1.0",  (0.0,   0.0,  -1.0)),
    ("arc +0.5",   (0.15,  0.0,   0.5)),
    ("arc -0.5",   (0.15,  0.0,  -0.5)),
]

BEND_CMDS = [
    ("neutral",        (0.0,                0.0,    0.0)),
    ("bow +15 deg",    (math.radians(15),   0.0,    0.0)),
    ("bow +25 deg",    (math.radians(25),  -0.010, -0.20)),
    ("bow +35 deg",    (math.radians(35),  -0.015, -0.30)),
    ("lean -10 deg",   (math.radians(-10),  0.0,    0.15)),
    ("crouch -20 mm",  (0.0,               -0.020,  0.0)),
    ("crouch -30 mm",  (0.0,               -0.030,  0.0)),
    ("bow+crouch",     (math.radians(25),  -0.025, -0.25)),
    ("neck nod +20",   (0.0,                0.0,    math.radians(20))),
    ("neck up -20",    (0.0,                0.0,    math.radians(-20))),
]


def _make_realistic_env(plant_tuple, play_mode: bool, com_shift_mm: float):
    cfg = E.base_cfg(plant_tuple, play=play_mode)
    if com_shift_mm != 0.0 and cfg.get("body", {}).get("measured"):
        cs = list(cfg["body"]["measured"].get("com_shift", [0.0, 0.0]))
        cs[0] = float(cs[0]) + com_shift_mm / 1000.0
        cfg["body"]["measured"]["com_shift"] = cs
    env = BipedRefWalkEnv(cfg, randomize=False)
    return env


def _run_omni_case(args):
    pol_path, plant_tuple, play_mode, com_shift_mm, label, cmd, seed_idx = args
    env = _make_realistic_env(plant_tuple, play_mode, com_shift_mm)
    env.reset(seed=1 + seed_idx, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    runner = E.Runner(env, E.load_policy(pol_path), gyro_sigma=0.8 if play_mode else 0.0, seed=seed_idx * 17)
    n = int(8.0 / env.dt)
    vels, yaws, sat, tilt_max = [], [], [], 0.0
    fell_at = None
    for k in range(n):
        _, _, _, _, info = runner.step(np.array(cmd, dtype=np.float64))
        t = (k + 1) * env.dt
        tl = E.tilt_of(env)
        tilt_max = max(tilt_max, tl)
        if t > 2.0:
            R = env.data.xmat[env.trunk].reshape(3, 3)
            vels.append(R[:2, :2].T @ env.data.qvel[:2])
            yaws.append(float(env.data.qvel[5]))
            sat.append(float(info["sat"]))
        if tl > 45.0:
            fell_at = t
            break
    return (
        label, fell_at,
        np.mean(vels, axis=0).tolist() if vels else None,
        float(np.mean(yaws)) if yaws else None,
        float(np.mean(sat)) if sat else None,
        tilt_max,
    )


def _run_bend_case(args):
    pol_path, plant_tuple, play_mode, com_shift_mm, label, cmd, seed_idx = args
    env = _make_realistic_env(plant_tuple, play_mode, com_shift_mm)
    env.reset(seed=1 + seed_idx, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    runner = E.Runner(env, E.load_policy(pol_path), gyro_sigma=0.8 if play_mode else 0.0, seed=seed_idx * 17)
    n = int(6.0 / env.dt)
    pitches, rolls, zs, necks, sat = [], [], [], [], []
    fell_at = None
    for k in range(n):
        t = (k + 1) * env.dt
        # Ramp command over first 1.0 s from 0 -> cmd to mimic real joystick / mode command
        alpha = min(1.0, t / 1.0)
        _, _, _, _, info = runner.step(np.array(cmd, dtype=np.float64) * alpha)
        tl = E.tilt_of(env)
        z = float(env.data.xpos[env.trunk, 2])
        if tl > 75.0 or z < 0.045:
            fell_at = t
            break
        if t > 2.5:
            R = env.data.xmat[env.trunk].reshape(3, 3)
            fwd = R @ np.array([1.0, 0.0, 0.0])
            left = R @ np.array([0.0, 1.0, 0.0])
            pitches.append(math.degrees(math.asin(np.clip(-fwd[2], -1.0, 1.0))))
            rolls.append(math.degrees(math.asin(np.clip(left[2], -1.0, 1.0))))
            zs.append(z * 1000.0)
            _, _, q = env._measure()
            necks.append(math.degrees(q[-1] - env.default[-1]))
            sat.append(float(info["sat"]))
    return (
        label, fell_at,
        float(np.mean(pitches)) if pitches else float("nan"),
        float(np.mean(rolls)) if rolls else float("nan"),
        float(np.mean(zs)) if zs else float("nan"),
        float(np.mean(necks)) if necks else float("nan"),
        float(np.mean(sat)) if sat else float("nan"),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", help="path to exported policy_*.npz")
    ap.add_argument("--mode", choices=("auto", "omni", "bend"), default="auto")
    ap.add_argument("--ideal", action="store_true", help="disable backlash/springs/gyro noise (default: realistic)")
    ap.add_argument("--config", default=None, help="override CPU physics YAML config (e.g. configs/robot_v17_planA_11s_p8000.yaml)")
    ap.add_argument("--com-shift-mm", type=float, default=0.0, help="extra fore-aft CoM shift in mm (e.g. -5 or +5)")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()

    meta = E.load_policy(a.policy).meta
    task = meta.get("task", "walk")
    mode = ("bend" if task == "bend" else "omni") if a.mode == "auto" else a.mode
    cfg_path = a.config or meta.get("config", E.OLD_CONFIG)
    plant_tuple = (float(meta.get("kp_scale", 1.0)), cfg_path, meta.get("default_pose"))
    play_mode = not a.ideal
    tag = f"{'REALISTIC' if play_mode else 'IDEAL'} | CoM_shift={a.com_shift_mm:+.1f} mm | {cfg_path}"
    print(f"=== {a.policy} ({mode}) | {tag} ===")

    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        if mode == "omni":
            jobs = [(a.policy, plant_tuple, play_mode, a.com_shift_mm, lbl, cmd, s)
                    for lbl, cmd in OMNI_CMDS for s in (0, 1, 2)]
            res = list(ex.map(_run_omni_case, jobs))
            print(f"{'cmd':12s} | {'fell':4s} | {'vx_act':>7s} | {'vy_act':>7s} | {'wz_act':>7s} | {'sat%':>5s} | {'maxTilt':>7s}")
            for lbl, _ in OMNI_CMDS:
                rr = [r for r in res if r[0] == lbl]
                fells = sum(r[1] is not None for r in rr)
                ok = [r for r in rr if r[2] is not None]
                vx = np.mean([r[2][0] for r in ok]) if ok else float("nan")
                vy = np.mean([r[2][1] for r in ok]) if ok else float("nan")
                wz = np.mean([r[3] for r in ok]) if ok else float("nan")
                sat = 100.0 * np.mean([r[4] for r in ok]) if ok else float("nan")
                mt = np.mean([r[5] for r in rr])
                print(f"{lbl:12s} | {fells}/3  | {vx:+7.3f} | {vy:+7.3f} | {wz:+7.2f} | {sat:5.1f} | {mt:6.1f}°")
        else:
            jobs = [(a.policy, plant_tuple, play_mode, a.com_shift_mm, lbl, cmd, s)
                    for lbl, cmd in BEND_CMDS for s in (0, 1, 2)]
            res = list(ex.map(_run_bend_case, jobs))
            print(f"{'cmd':14s} | {'fell':4s} | {'pitch':>7s} | {'roll':>6s} | {'z_mm':>6s} | {'neck':>6s} | {'sat%':>5s}")
            for lbl, _ in BEND_CMDS:
                rr = [r for r in res if r[0] == lbl]
                fells = sum(r[1] is not None for r in rr)
                ok = [r for r in rr if not math.isnan(r[2])]
                p = np.mean([r[2] for r in ok]) if ok else float("nan")
                rl = np.mean([r[3] for r in ok]) if ok else float("nan")
                z = np.mean([r[4] for r in ok]) if ok else float("nan")
                nk = np.mean([r[5] for r in ok]) if ok else float("nan")
                sat = 100.0 * np.mean([r[6] for r in ok]) if ok else float("nan")
                print(f"{lbl:14s} | {fells}/3  | {p:+6.1f}° | {rl:+5.1f}° | {z:6.1f} | {nk:+5.1f}° | {sat:5.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
