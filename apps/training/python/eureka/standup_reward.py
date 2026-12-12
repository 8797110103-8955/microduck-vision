"""State-based Eureka reward and its effective, serializable recipe."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace

SOLE_GEOMS = ("left_foot_collision", "right_foot_collision")
STAND_HEIGHT_M = 0.115


@dataclass(frozen=True)
class RewardRecipe:
    hold_weight: float = 1.0
    progress_weight: float = 0.2
    action_rate_weight: float = -0.02
    target_height_m: float = STAND_HEIGHT_M
    hold_height_scale_m: float = 0.035
    hold_tilt_scale_rad: float = 0.26
    hold_joint_scale_rad: float = 0.35
    hold_angular_speed_scale_rad_s: float = 0.5
    hold_slip_scale_m_s: float = 0.08
    progress_max_tilt_deg: float = 25.0
    progress_min_span_m: float = 0.005
    progress_requires_feet_only: bool = True


FIXED_REWARD = RewardRecipe()
TERMS = ("hold", "progress", "action_rate")
INPUT_COLUMNS = (
    "height_m",
    "tilt_rad",
    "left_sole",
    "right_sole",
    "other_ground_contact",
    "joint_error_rad_squared",
    "angular_speed_rad_s",
    "foot_slip_m_s_squared",
    "height_progress_delta",
    "action_delta_squared",
)


def load_recipe(path):
    return FIXED_REWARD if path is None else parse_recipe(json.loads(path.read_bytes()))


def parse_recipe(document):
    if not isinstance(document, dict) or set(document) != {"overrides"} or not isinstance(document["overrides"], dict):
        raise ValueError("stand-up reward requires an overrides object")
    overrides = document["overrides"]
    for name, value in overrides.items():
        if name not in asdict(FIXED_REWARD):
            raise ValueError(f"unknown stand-up reward parameter: {name}")
        if isinstance(getattr(FIXED_REWARD, name), bool):
            if type(value) is bool:
                continue
        elif type(value) in (int, float) and math.isfinite(value):
            low, high = {
                "action_rate_weight": (-math.inf, 0),
                "progress_max_tilt_deg": (0, 180),
            }.get(name, (0, math.inf))
            if low <= value <= high and (name.endswith("_weight") or value > 0):
                overrides[name] = float(value)
                continue
        raise ValueError(f"invalid stand-up reward parameter: {name}")
    recipe = replace(FIXED_REWARD, **overrides)
    if not any(getattr(recipe, f"{name}_weight") for name in TERMS):
        raise ValueError("stand-up reward requires at least one active term")
    return recipe


def reward_config(recipe, step_dt):
    document = {
        "version": 1,
        "scale_by_dt": True,
        "step_dt_s": step_dt,
        "parameters": asdict(recipe),
        "signals": {
            "sole_geoms": SOLE_GEOMS,
            "hold_blocks_other_contact": True,
            "positive_progress_minimum_feet": 1,
            "negative_progress_always_counted": True,
            "joint_target": "resolved_task_home",
        },
    }
    document["sha256"] = hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()
    return document


def reward_terms(recipe):
    from mjlab.managers import RewardTermCfg

    return {
        name: RewardTermCfg(
            func=reward, weight=getattr(recipe, f"{name}_weight"), params={"component": index, "recipe": recipe}
        )
        for index, name in enumerate(TERMS)
    }


def contact_sensors(cfg):
    from mjlab.sensor import ContactMatch, ContactSensorCfg

    cfg.scene.sensors = (
        *cfg.scene.sensors,
        ContactSensorCfg(
            name="other_ground_contact",
            fields=("found",),
            primary=ContactMatch(mode="geom", pattern=r"^eureka_ground_.*$", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
        ),
    )


def name_ground_geoms(spec_fn):
    spec = spec_fn()
    for index, geom in enumerate(spec.geoms):
        if (geom.contype or geom.conaffinity) and geom.name not in SOLE_GEOMS:
            geom.name = f"eureka_ground_{index}"
    return spec


def evaluate(recipe, height, tilt, feet, other_contact, joint_error, angular_speed, slip, delta, action_rate):
    import torch

    feet_count = feet.sum(-1)
    hold = (
        (feet_count / 2)
        * (~other_contact)
        * torch.exp(
            -((height - recipe.target_height_m) / recipe.hold_height_scale_m).square()
            - (tilt / recipe.hold_tilt_scale_rad).square()
            - joint_error / recipe.hold_joint_scale_rad**2
            - (angular_speed / recipe.hold_angular_speed_scale_rad_s).square()
            - slip / recipe.hold_slip_scale_m_s**2
        )
    )
    supported = (feet_count > 0) & (tilt <= math.radians(recipe.progress_max_tilt_deg))
    if recipe.progress_requires_feet_only:
        supported &= ~other_contact
    progress = delta.clamp_max(0) + delta.clamp_min(0) * supported
    return torch.stack((hold, progress, action_rate), dim=-1)


def progress_delta(env, recipe, height):
    if not hasattr(env, "_standup_initial_z"):
        return height * 0
    span = recipe.target_height_m - env._standup_initial_z
    progress = ((height - env._standup_initial_z) / span.clamp_min(1e-6)).clamp(0, 1)
    delta = progress - env._standup_previous_progress
    env._standup_previous_progress.copy_(progress)
    return delta * (span > recipe.progress_min_span_m)


def reward(env, component, recipe):
    import torch

    if getattr(env, "_standup_reward_step", None) != env.common_step_counter:
        env.sim.forward()
        env.sim.sense()
        robot = env.scene["robot"]
        data = robot.data
        height = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        tilt = (-data.projected_gravity_b[:, 2]).clamp(-1, 1).acos()
        feet = env.scene["feet_ground_contact"].data.found > 0
        other = (env.scene["other_ground_contact"].data.found > 0).any(-1)
        if not hasattr(env, "_standup_reward_indices"):
            legs = [
                i
                for i, name in enumerate(robot.joint_names)
                if not name.startswith("passive_") and any(part in name for part in ("hip", "knee", "ankle"))
            ]
            passive_names = [f"passive_{robot.joint_names[i]}_backlash" for i in legs]
            passive = [robot.joint_names.index(name) for name in passive_names if name in robot.joint_names]
            sites = [robot.site_names.index(name) for name in ("left_foot", "right_foot")]
            env._standup_reward_indices = legs, passive, sites
        legs, passive, sites = env._standup_reward_indices
        joint_error = (
            (
                data.joint_pos[:, legs]
                + (data.joint_pos[:, passive] if passive else 0.0)
                - data.default_joint_pos[:, legs]
            )
            .square()
            .mean(-1)
        )
        speed = data.root_link_ang_vel_b.norm(dim=-1)
        slip = (data.site_lin_vel_w[:, sites, :2].square().sum(-1) * feet).sum(-1) / feet.sum(-1).clamp_min(1)
        trace = env.cfg.recorders.get("standup_reward_trace")
        count = trace.params["env_count"] if trace is not None else 0
        if count:
            transition = torch.stack(
                (
                    env._standup_initial_z[:count],
                    env._standup_previous_height[:count],
                    env._standup_previous_progress[:count],
                ),
                dim=-1,
            )
            env._standup_previous_height[:count] = height[:count]
        delta = progress_delta(env, recipe, height)
        actions = env.action_manager
        action_rate = (actions.action - actions.prev_action).square().mean(-1)
        env._standup_reward_values = evaluate(
            recipe, height, tilt, feet, other, joint_error, speed, slip, delta, action_rate
        )
        if count:
            inputs = (height, tilt, feet[:, 0], feet[:, 1], other, joint_error, speed, slip, delta, action_rate)
            env._standup_reward_inputs = torch.stack(tuple(value[:count] for value in inputs), dim=-1)
            env._standup_reward_cases = env._standup_active_cases[:count].clone()
            env._standup_reward_ends = env.reset_buf[:count].clone()
            env._standup_reward_transition = (
                transition,
                env._standup_previous_progress[:count].clone(),
                actions.action[:count].clone(),
                actions.prev_action[:count].clone(),
                env.obs_buf["actor"][:count].clone(),
                robot.actuators[0].recent_applied_targets().flatten(1),
            )
        env._standup_reward_step = env.common_step_counter
    return env._standup_reward_values[:, component]
