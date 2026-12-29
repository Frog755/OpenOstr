"""Closed-loop standing bend / bow / crouch / head-pitch task (--task bend) on robot v17 (or v14/v16).

Reuses the exact 42-dim actor observation layout of walking policies:
  gyro(3), projected_gravity(3), joint_pos(11), joint_vel(11), last_action(11), command(3)
so that:
  - it can warm-start from any walking checkpoint (--init) or alpha_walking.onnx (--onnx);
  - export_md.py produces a standard policy_<N>.npz;
  - run_md.py / eval_omni.py / ESP32-S3 onboard inference run it without changing observation dimensions.

The 3-dim command slot carries:
  cmd[0]: target trunk pitch, rad (+ nose down / forward bow, - backward lean), default [-0.25, +0.65] (-14 deg to +37 deg)
  cmd[1]: target trunk height delta from nominal STAND_Z, m (negative = crouch lower), default [-0.032, +0.004]
  cmd[2]: target neck_pitch delta from default pose, rad, default [-0.40, +0.40]
With 20% all-zero commands so holding the neutral standing pose is explicitly trained.
"""
from __future__ import annotations

import math

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

from mjlab_microduck.tasks import mdp as microduck_mdp

import v14_env as E
import v14_robot

BEND_PITCH_RANGE = (-0.25, 0.65)    # rad: -14 deg lean back to +37 deg forward bow
BEND_HEIGHT_RANGE = (-0.032, 0.004) # m relative to stand_z (~105 mm -> 73..109 mm)
BEND_NECK_RANGE = (-0.40, 0.40)     # rad: +-23 deg independent neck pitch
BEND_RESAMPLE_S = (3.0, 5.0)
ZERO_CMD_PROB = 0.20


def _trunk_pitch_roll(env, asset_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
    asset = env.scene[asset_cfg.name]
    q = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
    n = q.shape[0]
    fwd = quat_apply(q, torch.tensor([1.0, 0.0, 0.0], device=q.device).expand(n, 3))
    left = quat_apply(q, torch.tensor([0.0, 1.0, 0.0], device=q.device).expand(n, 3))
    pitch = torch.asin(torch.clamp(-fwd[:, 2], -1.0, 1.0))   # + nose down
    roll = torch.asin(torch.clamp(left[:, 2], -1.0, 1.0))    # + right side down
    return pitch, roll


def track_trunk_pitch(env, std: float = 0.14, command_name: str = "twist",
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("trunk",))) -> torch.Tensor:
    pitch, _ = _trunk_pitch_roll(env, asset_cfg)
    target = env.command_manager.get_command(command_name)[:, 0]
    return torch.exp(-((pitch - target) / std).square())


def keep_roll_level(env, std: float = 0.12,
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("trunk",))) -> torch.Tensor:
    _, roll = _trunk_pitch_roll(env, asset_cfg)
    return torch.exp(-(roll / std).square())


def track_trunk_height(env, stand_z: float, std: float = 0.012, command_name: str = "twist",
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("trunk",))) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2].squeeze(1) - env.scene.env_origins[:, 2]
    target = stand_z + env.command_manager.get_command(command_name)[:, 1]
    return torch.exp(-((z - target) / std).square())


def track_neck_pitch(env, std: float = 0.20, command_name: str = "twist",
                     asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=("^neck_pitch$",))) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    q_rel = asset.data.joint_pos[:, asset_cfg.joint_ids].squeeze(-1) - asset.data.default_joint_pos[:, asset_cfg.joint_ids].squeeze(-1)
    target = env.command_manager.get_command(command_name)[:, 2]
    return torch.exp(-((q_rel - target) / std).square())


def both_feet_planted(env, sensor_name: str = "feet_ground_contact") -> torch.Tensor:
    found = env.scene[sensor_name].data.found
    return (found > 0).all(dim=1).float()


def base_still(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    v_xy = asset.data.root_link_lin_vel_b[:, :2].square().sum(dim=1)
    wz = asset.data.root_link_ang_vel_b[:, 2].square()
    return torch.clamp(v_xy + 0.25 * wz, max=2.0)


def com_over_soles(env, std: float = 0.010,
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", geom_names=E.FOOT_SOLES)) -> torch.Tensor:
    """Keep whole-robot CoM centered over the midpoint of the two soles (fore-aft + lateral)."""
    a = env.scene[asset_cfg.name]
    mass = env.sim.model.body_mass[:, a.indexing.body_ids.long()]
    com = (mass[..., None] * a.data.body_com_pos_w).sum(dim=1) / mass.sum(dim=1, keepdim=True)
    d = com[:, :2] - a.data.geom_pos_w[:, asset_cfg.geom_ids, :2].mean(dim=1)
    return torch.exp(-(d.square().sum(dim=1) / (std * std)))


def make_v17_bend_env_cfg(play: bool = False, with_play_joints: bool = True,
                          plant: "str | v14_robot.Plant" = "v17",
                          pitch_range: tuple[float, float] | None = None,
                          height_range: tuple[float, float] | None = None,
                          neck_range: tuple[float, float] | None = None,
                          **body_kw) -> ManagerBasedRlEnvCfg:
    pl = v14_robot.as_plant(plant)
    stand_z = v14_robot.stand_z(pl)
    cfg = E.make_v14_env_cfg(
        play=play,
        with_play_joints=with_play_joints,
        plant=pl,
        collapse_action_rate=False,
        min_trunk_z=0.050,
        **body_kw,
    )

    # Gentle pushes during standing/bending so the policy learns genuine balance recovery
    if "push_robot" in cfg.events:
        cfg.events["push_robot"].params["velocity_range"] = {"x": (-0.15, 0.15), "y": (-0.15, 0.15)}

    # Command: reuse "twist" 3D slot -> [target_pitch_rad, target_z_delta_m, target_neck_rad]
    cfg.commands["twist"] = microduck_mdp.UniformPoseCommandCfg(
        resampling_time_range=BEND_RESAMPLE_S,
        ranges=(
            pitch_range or BEND_PITCH_RANGE,
            height_range or BEND_HEIGHT_RANGE,
            neck_range or BEND_NECK_RANGE,
        ),
        zero_command_prob=ZERO_CMD_PROB,
    )
    cfg.curriculum.pop("standing_envs", None)

    # Terminations: allow forward bending up to ~45 deg comfortably without false fell_over
    if "fell_over" in cfg.terminations:
        cfg.terminations["fell_over"].params["limit_angle"] = math.radians(80.0)

    # Rewards: replace walking terms with closed-loop bend/crouch/neck tracking
    r = cfg.rewards
    for name in ("track_linear_velocity", "track_angular_velocity", "upright", "pose",
                 "air_time", "foot_clearance", "foot_swing_height", "neck_hold",
                 "progress", "yaw_progress", "trunk_pitch"):
        r.pop(name, None)

    trunk_cfg = SceneEntityCfg("robot", body_names=("trunk",))
    neck_cfg = SceneEntityCfg("robot", joint_names=("^neck_pitch$",))
    soles_cfg = SceneEntityCfg("robot", geom_names=E.FOOT_SOLES)
    r["track_pitch"] = RewardTermCfg(func=track_trunk_pitch, weight=4.0, params={"std": 0.14, "asset_cfg": trunk_cfg})
    r["track_height"] = RewardTermCfg(func=track_trunk_height, weight=3.0, params={"stand_z": stand_z, "std": 0.012, "asset_cfg": trunk_cfg})
    r["track_neck"] = RewardTermCfg(func=track_neck_pitch, weight=1.5, params={"std": 0.20, "asset_cfg": neck_cfg})
    r["keep_roll"] = RewardTermCfg(func=keep_roll_level, weight=2.0, params={"std": 0.12, "asset_cfg": trunk_cfg})
    r["com_over_soles"] = RewardTermCfg(func=com_over_soles, weight=1.5, params={"std": 0.010, "asset_cfg": soles_cfg})
    r["both_feet_planted"] = RewardTermCfg(func=both_feet_planted, weight=1.5, params={"sensor_name": "feet_ground_contact"})
    r["base_still"] = RewardTermCfg(func=base_still, weight=-0.8, params={"asset_cfg": SceneEntityCfg("robot")})
    if "foot_slip" in r:
        r["foot_slip"].weight = -0.5
        r["foot_slip"].params["command_threshold"] = 0.0
    if "body_ang_vel" in r:
        r["body_ang_vel"].weight = -0.15

    return cfg
