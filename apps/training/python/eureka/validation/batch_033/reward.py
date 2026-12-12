"""Batch 033 reward for lifting through foot loading from a low seated start."""

import math
from functools import lru_cache

import torch

USE_START_HEADING = True
USE_LAUNCH_ACTIONS = True
USE_STARTUP_PHASE = True
USE_SUPPORT_TRANSFER = True
REWARD_TERMS = (
    "supported_rise",
    "balance",
    "forward_tracking",
    "alternating_steps",
    "renewed_body_contact",
    "action_change",
    "complete_walk",
    "yaw_rate_error",
    "seated_support_transfer",
    "seated_rotation",
    "seated_heading",
    "seated_flight",
    "seated_rise_reference",
    "crouch_heading",
    "crouch_launch_reference",
    "seated_walk_heading",
    "stepping_forward",
    "walking_forward",
    "stepping_heading_recovery",
    "walking_heading_recovery",
    "rise_heading_error",
    "rise_roll_pitch_rate",
    "middle_rise_ankle_reference",
)
HEADING_FULL_ALIGNMENT = math.cos(math.radians(10))
HEADING_ZERO_ALIGNMENT = math.cos(math.radians(25))
SEATED_WALK_HEADING_SOFT_LIMIT = math.cos(math.radians(20))
SEATED_WALK_HEADING_FULL_PENALTY = math.cos(math.radians(40))
HEADING_DEADBAND_RAD = math.radians(5)
RISE_HEADING_RANGE_RAD = math.radians(20)
RISE_TILT_RATE_DEADBAND_RAD_S = 1.5
RISE_TILT_RATE_RANGE_RAD_S = 2.5


@lru_cache(maxsize=4)
def reference_actions(rows, dtype, device):
    return torch.tensor(rows, dtype=dtype, device=device)


def velocity_tracking(forward, command):
    return (-((forward - command) / 0.16).square()).exp() - (-(command / 0.16).square()).exp()


def evaluate(signals, parameters):
    height = signals["height_m"]
    start_height = signals["start_height_m"]
    tilt = signals["tilt_rad"]
    feet = signals["left_sole"] + signals["right_sole"]
    other = signals["other_ground_contact"]
    clear = 1 - other
    support = clear * (feet > 0)
    posture = ((height - 0.065) / 0.04).clamp(0, 1) * (-(tilt / 0.45).square()).exp()
    rise = (height - signals["previous_height_m"]).clamp(-0.02, 0.02)
    command = signals["command_forward_m_s"]
    yaw_error = signals["yaw_rate_rad_s"] - signals["command_yaw_rate_rad_s"]

    seated = (start_height >= 0.052) & (start_height <= 0.072)
    crouch = (start_height >= 0.04) & (start_height < 0.052)
    middle = (start_height > 0.072) & (start_height < 0.095)
    launch = seated * (1 - signals["regained_support"])
    alignment = signals["heading_alignment"]
    heading_clear = ((1.22 - tilt) / 0.52).clamp(0, 1)
    heading_ok = ((alignment - 0.50) / 0.37).clamp(0, 1)
    angular_speed_sq = signals["roll_rate_rad_s"].square() + signals["pitch_rate_rad_s"].square() + yaw_error.square()
    angular_cost = ((1 + angular_speed_sq / 16).sqrt() - 1).clamp(max=4)
    along = signals["start_forward_m_s"]
    forward = torch.where(seated | crouch, along, signals["forward_m_s"])
    phase = signals["startup_phase"]
    rising = phase == 0
    stepping, walking = phase == 1, phase == 2
    target_rise = rising & (seated | middle)
    seated_transfer = rising & (launch > 0)
    sole_load = signals["left_sole_load_ratio"] + signals["right_sole_load_ratio"]
    load_fraction = ((sole_load - 0.30) / 0.50).clamp(0, 1)
    # Score signed progress with loaded feet while the seat can still touch the floor.
    seated_lift = 2.4 * seated_transfer * (feet > 0) * load_fraction * (rise / 0.006).clamp(-1, 1)
    seated_lift = seated_lift * (-(tilt / 0.42).square()).exp()
    roll_pitch_rate = (signals["roll_rate_rad_s"].square() + signals["pitch_rate_rad_s"].square()).sqrt()
    excess_tilt_rate = ((roll_pitch_rate - RISE_TILT_RATE_DEADBAND_RAD_S) / RISE_TILT_RATE_RANGE_RAD_S).clamp(0, 1)
    phase_forward = (
        2.2
        * clear
        * posture
        * (velocity_tracking(along, command) - 0.30 * (signals["start_lateral_m_s"] / 0.16).square().clamp(max=1))
    )
    previous_error = (signals["previous_start_heading_error_rad"] - HEADING_DEADBAND_RAD).clamp_min(0)
    error = (signals["start_heading_error_rad"] - HEADING_DEADBAND_RAD).clamp_min(0)
    turn_progress = ((previous_error - error) / 0.04).clamp(-1, 1)
    recovery = clear * posture * (turn_progress.clamp_max(0) + turn_progress.clamp_min(0) * (along / 0.08).clamp(0, 1))
    crouch_heading_ok = (
        (alignment - HEADING_ZERO_ALIGNMENT) / (HEADING_FULL_ALIGNMENT - HEADING_ZERO_ALIGNMENT)
    ).clamp(0, 1)
    completion = 1 - seated * (1 - heading_ok) - crouch * (1 - crouch_heading_ok)
    flight = (feet == 0) * clear * ((0.105 - height) / 0.03).clamp(0, 1)

    reference = reference_actions(tuple(tuple(row) for row in parameters["rise_actions"]), height.dtype, height.device)
    step = signals["episode_step"].long()
    seated_walk = seated & (step > 50) & (signals["regained_support"] > 0)
    seated_drift = (
        (SEATED_WALK_HEADING_SOFT_LIMIT - alignment)
        / (SEATED_WALK_HEADING_SOFT_LIMIT - SEATED_WALK_HEADING_FULL_PENALTY)
    ).clamp(0, 1)
    reference_phase = seated & (step >= 1) & (step <= len(reference))
    actions = torch.stack([signals[f"launch_action_{index}"] for index in range(14)], dim=-1)
    target = reference[(step - 1).clamp(0, len(reference) - 1)]
    reference_error = (actions - target).square().mean(dim=-1).clamp(max=4.0)

    ankle_guide = reference_actions(
        tuple(tuple(row) for row in parameters["middle_ankle_guide"]), height.dtype, height.device
    )
    guide_tick = step[..., None] == ankle_guide[:, 0]
    ankle_target = (guide_tick * ankle_guide[:, 1]).sum(dim=-1)
    guide_active = middle & target_rise & guide_tick.any(dim=-1) & (signals["left_sole"] > signals["right_sole"])
    ankle_error = (
        torch.nn.functional.smooth_l1_loss(actions[..., 4], ankle_target, beta=0.10, reduction="none").clamp(max=0.40)
        / 0.10
    )

    crouch_reference = reference_actions(
        tuple(tuple(row) for row in parameters["crouch_actions"]), height.dtype, height.device
    )
    crouch_phase = crouch & (step >= 1) & (step <= len(crouch_reference))
    crouch_target = crouch_reference[(step - 1).clamp(0, len(crouch_reference) - 1)]
    crouch_error = (actions - crouch_target).square().mean(dim=-1).clamp(max=4.0)
    return {
        "supported_rise": 8.0 * support * rise,
        "balance": 0.45 * support * posture,
        "forward_tracking": 2.2 * clear * posture * (rising & ~seated_transfer) * velocity_tracking(forward, command),
        "alternating_steps": 4.0 * posture * clear * signals["alternating_support"] * (forward / 0.12).clamp(0, 1),
        "renewed_body_contact": -1.2 * signals["regained_support"] * other,
        "action_change": -0.02 * signals["action_delta_squared"],
        "complete_walk": 80.0 * signals["walking_complete"] * completion,
        "yaw_rate_error": -0.35 * (yaw_error / 2).square().clamp(max=4),
        "seated_support_transfer": seated_lift,
        "seated_rotation": -2.0 * launch * angular_cost,
        "seated_heading": -2.0 * seated * heading_clear * (1 - alignment),
        "seated_flight": -2.0 * launch * flight,
        "seated_rise_reference": -parameters.get("reference_weight", 4.0) * reference_phase * reference_error,
        "crouch_heading": -parameters.get("crouch_heading_weight", 8.0) * crouch * heading_clear * (1 - alignment),
        "crouch_launch_reference": -parameters.get("crouch_reference_weight", 8.0) * crouch_phase * crouch_error,
        "seated_walk_heading": -parameters.get("seated_walk_heading_weight", 1.25)
        * seated_walk
        * heading_clear
        * seated_drift,
        "stepping_forward": stepping * phase_forward,
        "walking_forward": walking * phase_forward,
        "stepping_heading_recovery": 0.75 * stepping * recovery,
        "walking_heading_recovery": 0.45 * walking * recovery,
        "rise_heading_error": -0.75 * target_rise * (error / RISE_HEADING_RANGE_RAD).clamp(max=1).square(),
        "rise_roll_pitch_rate": -0.35 * target_rise * excess_tilt_rate.square(),
        "middle_rise_ankle_reference": -0.55 * guide_active * ankle_error,
    }
