#!/usr/bin/env python3
"""Local realistic CPU evaluator for ground-roll (toprone, Policy C), prone get-up (velstand, Policy B),
and full end-to-end recovery chain (C -> B -> A walk), matching firmware/src/md_modes.h switching rules.

Runs in the host .venv (2 ms MuJoCo physics with sit_collisions, measured 4 deg backlash, structure springs,
10-bit encoder quantization, and 0.8 rad/s gyro noise).

Usage:
    # Evaluate Policy C (toprone: fallen -> face-down prone)
    PYTHONPATH="" .venv/bin/python scripts/md_ft/eval_recover.py --mode toprone \
        --toprone policies/v16_c1/policy_1499.npz --config configs/robot_v17_planA_11s_p8000.yaml

    # Evaluate Policy B (velstand: face-down prone -> standing)
    PYTHONPATH="" .venv/bin/python scripts/md_ft/eval_recover.py --mode getup \
        --getup policies/v16_qb1/policy_1599.npz --config configs/robot_v17_planA_11s_p8000.yaml

    # End-to-end recovery chain (fallen -> C -> B -> A walk)
    PYTHONPATH="" .venv/bin/python scripts/md_ft/eval_recover.py --mode recover \
        --toprone policies/v16_c1/policy_1499.npz \
        --getup policies/v16_qb1/policy_1599.npz \
        --walk runs/v17_planA11_v3/v3_omni_planA11/policy_599.npz \
        --config configs/robot_v17_planA_11s_p8000.yaml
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
import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "md_ft"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "foot_lift"))

import eval_md as E
from ostrbot.walk_env import BipedRefWalkEnv

# Firmware md_modes.h thresholds
PRONE_COS = math.cos(math.radians(25.0))     # g_x > 0.9063
UPRIGHT_COS = math.cos(math.radians(15.0))   # -g_z > 0.9659
STILL_RATE = 1.0                             # rad/s
UPRIGHT_POSE_RAD = 0.4                       # RMS leg joint error to B's default pose
PRONE_HOLD_S = 0.30
UPRIGHT_HOLD_S = 0.50
TOPRONE_MAX_S = 6.0
GETUP_MAX_S = 6.0
HANDOVER_BLEND_S = 0.20
DRIVE_RANGE_SCALE = 0.95

# Test suites
TOPRONE_CASES = [
    ("side +90",      90.0,  0.0, False),
    ("side -90",     -90.0,  0.0, False),
    ("side +90 rnd",  90.0,  0.0, True),
    ("tilt +135",    135.0,  0.0, False),
    ("tilt -135",   -135.0,  0.0, False),
    ("supine 180",   180.0,  0.0, False),
    ("supine rnd",   180.0,  0.0, True),
    ("back +160",    160.0, 10.0, True),
    ("back -160",   -160.0,-10.0, True),
]

GETUP_CASES = [
    ("prone flat",        90.0,   0.0, False, False),
    ("prone ramp",        90.0,   0.0, False, True),
    ("prone rnd",         90.0,   0.0, True,  False),
    ("propped 75",        75.0,   0.0, False, False),
    ("propped 60",        60.0,   0.0, False, False),
    ("prone roll +25",    85.0,  25.0, False, False),
    ("prone roll -25",    85.0, -25.0, False, False),
    ("prone roll+rnd",    80.0,  20.0, True,  False),
]

RECOVER_CASES = [
    ("prone flat",    0.0,   False),
    ("side +90",     90.0,   False),
    ("side -90",    -90.0,   False),
    ("tilt +135",   135.0,   False),
    ("tilt -135",  -135.0,   False),
    ("supine 180",  180.0,   False),
    ("supine rnd",  180.0,   True),
]


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float64)


def _axis_quat(axis: int, angle: float) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    q[0] = math.cos(angle / 2.0)
    q[1 + axis] = math.sin(angle / 2.0)
    return q


def make_recovery_env(cfg_path: str, default_pose: list[float] | None, play_mode: bool, com_shift_mm: float) -> BipedRefWalkEnv:
    cfg = E.base_cfg((1.0, cfg_path, default_pose), play=play_mode)
    cfg.setdefault("body", {})["sit_collisions"] = True
    if com_shift_mm != 0.0 and cfg.get("body", {}).get("measured"):
        cs = list(cfg["body"]["measured"].get("com_shift", [0.0, 0.0]))
        cs[0] = float(cs[0]) + com_shift_mm / 1000.0
        cfg["body"]["measured"]["com_shift"] = cs
    return BipedRefWalkEnv(cfg, randomize=False)


def _drive_limits(env: BipedRefWalkEnv) -> tuple[np.ndarray, np.ndarray]:
    lo = env.model.jnt_range[env.ja, 0]
    hi = env.model.jnt_range[env.ja, 1]
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) * DRIVE_RANGE_SCALE
    return mid - half, mid + half


def drop_fallen_pose(env: BipedRefWalkEnv, roll_deg: float, pitch_deg: float = 90.0,
                     pitch_noise_deg: float = 0.0, random_joints: bool = False,
                     seed: int = 0, settle_s: float = 0.6) -> None:
    """Drop the robot onto the floor in a fallen orientation and let it settle passively."""
    rng = np.random.default_rng(seed)
    env.reset(seed=seed + 1, options={"cmd": 0.0, "phase": 0.0, "heading": 0.0})
    # Start from +pitch_deg nose down (90 = flat face-down), then log-roll about trunk long axis (+z)
    q = _quat_mul(_axis_quat(1, math.radians(pitch_deg)), _axis_quat(2, math.radians(roll_deg)))
    if pitch_noise_deg != 0.0:
        q = _quat_mul(q, _axis_quat(1, math.radians(pitch_noise_deg)))
    q /= np.linalg.norm(q)

    z = 0.075 + (0.045 if random_joints else 0.0)
    env.data.qpos[0:3] = [0.0, 0.0, z]
    env.data.qpos[3:7] = q
    env.data.qvel[:] = 0.0

    if random_joints:
        lo, hi = _drive_limits(env)
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * 0.8
        q_init = mid + half * rng.uniform(-1.0, 1.0, size=env.nu)
        env.data.qpos[env.qa] = q_init
    else:
        q_init = env.data.qpos[env.qa].copy()

    mujoco.mj_forward(env.model, env.data)
    # Passive settle (servos unpowered) so the robot rests physically on the floor before policy starts
    saved_kp = env.model.actuator_gainprm[:, 0].copy()
    saved_bias = env.model.actuator_biasprm[:, 1].copy()
    env.model.actuator_gainprm[:, 0] = 0.0
    env.model.actuator_biasprm[:, 1] = 0.0
    n_sub = int(round(settle_s / env.model.opt.timestep))
    for _ in range(n_sub):
        mujoco.mj_step(env.model, env.data)
    env.model.actuator_gainprm[:, 0] = saved_kp
    env.model.actuator_biasprm[:, 1] = saved_bias
    # Clear delay queues and servo target to match settled state
    q_now = env._q_enc()
    env.pending.clear()
    env.servo_target = q_now.copy()
    env.q_prev = q_now.copy()
    env.last_action = np.zeros(env.nu)
    env.data.ctrl[:] = q_now


class MultiPolicyRunner:
    """Runs one or more MdPolicy objects (each with its own default_pose) inside BipedRefWalkEnv,
    including firmware-matched target clamping (0.95 drive range) and 0.2 s handover blending."""

    def __init__(self, env: BipedRefWalkEnv, gyro_sigma: float = 0.8, seed: int = 0):
        self.env = env
        self.gyro_sigma = gyro_sigma
        self.rng = np.random.default_rng(seed)
        self.lo, self.hi = _drive_limits(env)
        env.push_at = -1
        env.cmd_switch = None
        _, _, q = env._measure()
        self.q_prev = q.copy()
        self.last_action = np.zeros(env.nu, dtype=np.float64)
        self.prev_target = q.copy()
        self.blend_from = q.copy()
        self.blend_steps = 0
        self.blend_total = max(1, int(round(HANDOVER_BLEND_S / env.dt)))
        self.policy = None
        self.pol_default = env.default.copy()

    def set_policy(self, policy, handover: bool = True) -> None:
        self.policy = policy
        pose = getattr(policy, "meta", {}).get("default_pose")
        self.pol_default = np.asarray(pose, dtype=np.float64) if pose is not None else self.env.default.copy()
        if handover:
            self.blend_from = self.prev_target.copy()
            self.blend_steps = self.blend_total
            # Keep last_action consistent with current target relative to new policy's default
            self.last_action = np.clip(self.prev_target - self.pol_default, -3.0, 3.0)
        else:
            self.blend_steps = 0
            self.last_action = np.zeros(self.env.nu, dtype=np.float64)

    def _apply_target(self, target: np.ndarray):
        target = np.clip(target, self.lo, self.hi)
        self.prev_target = target.copy()
        # BipedRefWalkEnv sets target = env.default + act_map.scale * action (with action clipped to [-1, 1])
        delta = target - self.env.default
        scale = np.maximum(1.0, np.abs(delta))
        self.env.act_map.scale = scale
        return self.env.step(delta / scale)

    def ramp_to(self, target_pose: np.ndarray, duration_s: float = 1.5) -> None:
        _, _, q0 = self.env._measure()
        n = max(1, int(round(duration_s / self.env.dt)))
        for k in range(1, n + 1):
            alpha = k / n
            tgt = q0 + alpha * (target_pose - q0)
            self._apply_target(tgt)
            _, _, q = self.env._measure()
            self.q_prev = q.copy()

    def step(self, cmd: np.ndarray):
        env = self.env
        g, gyro, q = env._measure()
        if self.gyro_sigma:
            gyro = gyro + self.rng.normal(0.0, self.gyro_sigma, 3)
        obs = np.concatenate([gyro, g, q - self.pol_default, (q - self.q_prev) / env.dt, self.last_action, cmd])
        self.q_prev = q.copy()
        a = np.asarray(self.policy(obs), dtype=np.float64)
        self.last_action = a
        raw_tgt = self.pol_default + a
        if self.blend_steps > 0:
            self.blend_steps -= 1
            alpha = 1.0 - self.blend_steps / self.blend_total
            tgt = self.blend_from + alpha * (raw_tgt - self.blend_from)
        else:
            tgt = raw_tgt
        env.cmd = float(np.hypot(cmd[0], cmd[1]))
        return self._apply_target(tgt)


def _state_metrics(env: BipedRefWalkEnv, ref_pose: np.ndarray) -> tuple[float, float, float, float, float]:
    """Return (phi=g_x, up=-g_z, rate_norm, pose_err_legs, trunk_z_mm)."""
    g = env._gravity_true()
    rate = float(np.linalg.norm(env.gyro_mean))
    _, _, q = env._measure()
    pose_err = float(np.sqrt(np.mean(np.square(q[:10] - ref_pose[:10]))))
    z_mm = float(env.data.xpos[env.trunk, 2]) * 1000.0
    return float(g[0]), float(-g[2]), rate, pose_err, z_mm


def _run_toprone_case(args):
    pol_path, cfg_path, play_mode, com_shift_mm, label, roll_deg, pitch_noise, rnd_j, seed_idx = args
    pol = E.load_policy(pol_path)
    env = make_recovery_env(cfg_path, pol.meta.get("default_pose"), play_mode, com_shift_mm)
    drop_fallen_pose(env, roll_deg=roll_deg, pitch_deg=90.0, pitch_noise_deg=pitch_noise,
                     random_joints=rnd_j, seed=100 + seed_idx * 13)
    runner = MultiPolicyRunner(env, gyro_sigma=0.8 if play_mode else 0.0, seed=seed_idx * 17)
    runner.set_policy(pol, handover=True)
    hold_s, ok_t, sats, max_phi = 0.0, None, [], -1.0
    n = int(round(TOPRONE_MAX_S / env.dt))
    for k in range(n):
        _, _, _, _, info = runner.step(np.zeros(3))
        sats.append(float(info["sat"]))
        phi, _, rate, _, _ = _state_metrics(env, runner.pol_default)
        max_phi = max(max_phi, phi)
        if phi > PRONE_COS and rate < STILL_RATE:
            hold_s += env.dt
            if hold_s >= PRONE_HOLD_S:
                ok_t = (k + 1) * env.dt
                break
        else:
            hold_s = 0.0
    phi, _, rate, pose_err, _ = _state_metrics(env, runner.pol_default)
    return (label, ok_t, phi, max_phi, pose_err, float(np.mean(sats)) if sats else float("nan"))


def _run_getup_case(args):
    pol_path, cfg_path, play_mode, com_shift_mm, label, pitch_deg, roll_deg, rnd_j, do_ramp, seed_idx = args
    pol = E.load_policy(pol_path)
    env = make_recovery_env(cfg_path, pol.meta.get("default_pose"), play_mode, com_shift_mm)
    drop_fallen_pose(env, roll_deg=roll_deg, pitch_deg=pitch_deg, random_joints=rnd_j, seed=200 + seed_idx * 13)
    runner = MultiPolicyRunner(env, gyro_sigma=0.8 if play_mode else 0.0, seed=seed_idx * 17)
    pol_def = np.asarray(pol.meta.get("default_pose", env.default), dtype=np.float64)
    if do_ramp:
        runner.ramp_to(pol_def, duration_s=1.5)
    runner.set_policy(pol, handover=not do_ramp)
    hold_s, ok_t, sats, max_z = 0.0, None, [], 0.0
    n = int(round(GETUP_MAX_S / env.dt))
    for k in range(n):
        _, _, _, _, info = runner.step(np.zeros(3))
        sats.append(float(info["sat"]))
        _, up, _, pose_err, z_mm = _state_metrics(env, pol_def)
        max_z = max(max_z, z_mm)
        if up > UPRIGHT_COS and pose_err < UPRIGHT_POSE_RAD:
            hold_s += env.dt
            if hold_s >= UPRIGHT_HOLD_S:
                ok_t = (k + 1) * env.dt
                break
        else:
            hold_s = 0.0
    _, up, _, pose_err, z_mm = _state_metrics(env, pol_def)
    tilt_deg = math.degrees(math.acos(np.clip(up, -1.0, 1.0)))
    return (label, ok_t, tilt_deg, z_mm, max_z, pose_err, float(np.mean(sats)) if sats else float("nan"))


def _run_recover_case(args):
    c_path, b_path, a_path, cfg_path, play_mode, com_shift_mm, label, roll_deg, rnd_j, seed_idx = args
    pol_c = E.load_policy(c_path)
    pol_b = E.load_policy(b_path)
    pol_a = E.load_policy(a_path) if a_path else None
    env = make_recovery_env(cfg_path, pol_b.meta.get("default_pose"), play_mode, com_shift_mm)
    drop_fallen_pose(env, roll_deg=roll_deg, pitch_deg=90.0, random_joints=rnd_j, seed=300 + seed_idx * 13)
    runner = MultiPolicyRunner(env, gyro_sigma=0.8 if play_mode else 0.0, seed=seed_idx * 17)
    def_b = np.asarray(pol_b.meta.get("default_pose", env.default), dtype=np.float64)

    phi0, _, _, _, _ = _state_metrics(env, def_b)
    t_c = 0.0
    sats = []
    # Phase 1: C (toprone) if not already prone
    if phi0 <= PRONE_COS:
        runner.set_policy(pol_c, handover=True)
        hold_s, prone_ok = 0.0, False
        for k in range(int(round(TOPRONE_MAX_S / env.dt))):
            _, _, _, _, info = runner.step(np.zeros(3))
            sats.append(float(info["sat"]))
            phi, _, rate, _, _ = _state_metrics(env, def_b)
            if phi > PRONE_COS and rate < STILL_RATE:
                hold_s += env.dt
                if hold_s >= PRONE_HOLD_S:
                    t_c = (k + 1) * env.dt
                    prone_ok = True
                    break
            else:
                hold_s = 0.0
        if not prone_ok:
            return (label, "FAIL_C", None, None, None, float(np.mean(sats)) if sats else float("nan"))

    # Phase 2: B (getup)
    runner.set_policy(pol_b, handover=True)
    hold_s, up_ok, t_b = 0.0, False, None
    for k in range(int(round(GETUP_MAX_S / env.dt))):
        _, _, _, _, info = runner.step(np.zeros(3))
        sats.append(float(info["sat"]))
        _, up, _, pose_err, _ = _state_metrics(env, def_b)
        if up > UPRIGHT_COS and pose_err < UPRIGHT_POSE_RAD:
            hold_s += env.dt
            if hold_s >= UPRIGHT_HOLD_S:
                t_b = (k + 1) * env.dt
                up_ok = True
                break
        else:
            hold_s = 0.0
    if not up_ok:
        return (label, "FAIL_B", t_c, None, None, float(np.mean(sats)) if sats else float("nan"))

    # Phase 3: A (walk) stand 1.5s + walk +0.15 for 2.5s (optional)
    vx_walk = None
    if pol_a is not None:
        runner.set_policy(pol_a, handover=True)
        vxs = []
        for k in range(int(round(4.0 / env.dt))):
            t = (k + 1) * env.dt
            cmd = np.array([0.0 if t < 1.5 else 0.15, 0.0, 0.0])
            _, _, _, _, info = runner.step(cmd)
            sats.append(float(info["sat"]))
            if E.tilt_of(env) > 45.0:
                return (label, "FAIL_A", t_c, t_b, None, float(np.mean(sats)))
            if t > 2.2:
                R = env.data.xmat[env.trunk].reshape(3, 3)
                vxs.append(float((R[:2, :2].T @ env.data.qvel[:2])[0]))
        vx_walk = float(np.mean(vxs)) if vxs else 0.0

    return (label, "OK", t_c, t_b, vx_walk, float(np.mean(sats)) if sats else float("nan"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("toprone", "getup", "recover"), required=True)
    ap.add_argument("--toprone", default=None, help="Policy C (toprone) .npz path")
    ap.add_argument("--getup", default=None, help="Policy B (velstand/getup) .npz path")
    ap.add_argument("--walk", default=None, help="Optional Policy A (walk) .npz path for --mode recover")
    ap.add_argument("--config", default="configs/robot_v17_planA_11s_p8000.yaml", help="CPU physics YAML config")
    ap.add_argument("--com-shift-mm", type=float, default=0.0, help="extra fore-aft CoM shift in mm (e.g. -5 or +5)")
    ap.add_argument("--ideal", action="store_true", help="disable backlash/springs/gyro noise")
    ap.add_argument("--seeds", type=int, default=3, help="seeds per case (default 3)")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()

    play_mode = not a.ideal
    tag = f"{'REALISTIC' if play_mode else 'IDEAL'} | CoM_shift={a.com_shift_mm:+.1f} mm | {a.config}"
    # Warm the derived plane-floor model cache once before spawning workers
    E.base_cfg((1.0, a.config, None), play=play_mode)

    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        if a.mode == "toprone":
            if not a.toprone:
                ap.error("--mode toprone requires --toprone")
            print(f"=== TOPRONE: {a.toprone} | {tag} ===")
            jobs = [(a.toprone, a.config, play_mode, a.com_shift_mm, lbl, roll, pn, rnd, s)
                    for lbl, roll, pn, rnd in TOPRONE_CASES for s in range(a.seeds)]
            res = list(ex.map(_run_toprone_case, jobs))
            print(f"{'case':14s} | {'ok':5s} | {'time_s':>6s} | {'phi_end':>7s} | {'phi_max':>7s} | {'pose_e':>6s} | {'sat%':>5s}")
            tot_ok, tot_n = 0, 0
            for lbl, *_ in TOPRONE_CASES:
                rr = [r for r in res if r[0] == lbl]
                ok = [r for r in rr if r[1] is not None]
                tot_ok += len(ok)
                tot_n += len(rr)
                t_s = np.mean([r[1] for r in ok]) if ok else float("nan")
                phi_e = np.mean([r[2] for r in rr])
                phi_m = np.mean([r[3] for r in rr])
                pe = np.mean([r[4] for r in rr])
                sat = 100.0 * np.mean([r[5] for r in rr])
                print(f"{lbl:14s} | {len(ok)}/{len(rr):<3d} | {t_s:6.2f} | {phi_e:+7.3f} | {phi_m:+7.3f} | {pe:6.2f} | {sat:5.1f}")
            print(f"TOTAL TOPRONE: {tot_ok}/{tot_n} ({100.0 * tot_ok / max(1, tot_n):.1f}%)")

        elif a.mode == "getup":
            if not a.getup:
                ap.error("--mode getup requires --getup")
            print(f"=== GETUP: {a.getup} | {tag} ===")
            jobs = [(a.getup, a.config, play_mode, a.com_shift_mm, lbl, pitch, roll, rnd, ramp, s)
                    for lbl, pitch, roll, rnd, ramp in GETUP_CASES for s in range(a.seeds)]
            res = list(ex.map(_run_getup_case, jobs))
            print(f"{'case':15s} | {'ok':5s} | {'time_s':>6s} | {'tilt':>6s} | {'z_mm':>6s} | {'z_max':>6s} | {'pose_e':>6s} | {'sat%':>5s}")
            tot_ok, tot_n = 0, 0
            for lbl, *_ in GETUP_CASES:
                rr = [r for r in res if r[0] == lbl]
                ok = [r for r in rr if r[1] is not None]
                tot_ok += len(ok)
                tot_n += len(rr)
                t_s = np.mean([r[1] for r in ok]) if ok else float("nan")
                tl = np.mean([r[2] for r in rr])
                z_e = np.mean([r[3] for r in rr])
                z_m = np.mean([r[4] for r in rr])
                pe = np.mean([r[5] for r in rr])
                sat = 100.0 * np.mean([r[6] for r in rr])
                print(f"{lbl:15s} | {len(ok)}/{len(rr):<3d} | {t_s:6.2f} | {tl:5.1f}° | {z_e:6.1f} | {z_m:6.1f} | {pe:6.2f} | {sat:5.1f}")
            print(f"TOTAL GETUP: {tot_ok}/{tot_n} ({100.0 * tot_ok / max(1, tot_n):.1f}%)")

        else:
            if not a.toprone or not a.getup:
                ap.error("--mode recover requires --toprone and --getup")
            print(f"=== RECOVER CHAIN: C={a.toprone} -> B={a.getup} -> A={a.walk or '(none)'} | {tag} ===")
            jobs = [(a.toprone, a.getup, a.walk, a.config, play_mode, a.com_shift_mm, lbl, roll, rnd, s)
                    for lbl, roll, rnd in RECOVER_CASES for s in range(a.seeds)]
            res = list(ex.map(_run_recover_case, jobs))
            print(f"{'case':14s} | {'ok':5s} | {'fail_C':>6s} | {'fail_B':>6s} | {'fail_A':>6s} | {'t_C':>5s} | {'t_B':>5s} | {'vx_A':>6s} | {'sat%':>5s}")
            tot_ok, tot_n = 0, 0
            for lbl, *_ in RECOVER_CASES:
                rr = [r for r in res if r[0] == lbl]
                ok = [r for r in rr if r[1] == "OK"]
                fc = sum(r[1] == "FAIL_C" for r in rr)
                fb = sum(r[1] == "FAIL_B" for r in rr)
                fa = sum(r[1] == "FAIL_A" for r in rr)
                tot_ok += len(ok)
                tot_n += len(rr)
                tc = np.mean([r[2] for r in ok if r[2] is not None]) if ok else float("nan")
                tb = np.mean([r[3] for r in ok if r[3] is not None]) if ok else float("nan")
                vx = np.mean([r[4] for r in ok if r[4] is not None]) if any(r[4] is not None for r in ok) else float("nan")
                sat = 100.0 * np.mean([r[5] for r in rr])
                print(f"{lbl:14s} | {len(ok)}/{len(rr):<3d} | {fc:6d} | {fb:6d} | {fa:6d} | {tc:5.2f} | {tb:5.2f} | {vx:+6.3f} | {sat:5.1f}")
            print(f"TOTAL RECOVER: {tot_ok}/{tot_n} ({100.0 * tot_ok / max(1, tot_n):.1f}%)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
