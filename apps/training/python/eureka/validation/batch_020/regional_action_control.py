"""Give the legs and head different action budgets while rising and walking."""

from functools import lru_cache
import math

import torch


USE_START_HEADING = True
USE_LAUNCH_ACTIONS = True
USE_BODY_ACTION_DELTAS = True
REWARD_TERMS = (
    "supported_rise", "balance", "forward_tracking", "alternating_steps",
    "renewed_body_contact", "left_leg_action_control", "right_leg_action_control", "head_neck_action_control",
    "complete_walk", "yaw_rate_error",
    "seated_support_transfer", "seated_rotation", "seated_heading", "seated_flight",
    "seated_rise_reference", "crouch_heading", "crouch_launch_reference", "seated_walk_heading",
)
HEADING_FULL_ALIGNMENT = math.cos(math.radians(10))
HEADING_ZERO_ALIGNMENT = math.cos(math.radians(25))
SEATED_WALK_HEADING_SOFT_LIMIT = math.cos(math.radians(20))
SEATED_WALK_HEADING_FULL_PENALTY = math.cos(math.radians(40))
RISING_LEG_BUDGET = 0.40
STANCE_LEG_BUDGET = 0.16
SWING_LEG_BUDGET = 0.22
RISING_HEAD_NECK_BUDGET = 0.25
WALKING_HEAD_NECK_BUDGET = 0.09


@lru_cache(maxsize=4)
def reference_actions(rows, dtype, device):
    return torch.tensor(rows, dtype=dtype, device=device)


def regional_cost(delta_squared, budget_squared, active, weight):
    return -weight * active * (delta_squared - budget_squared).clamp(0, 0.25)


def evaluate(signals, parameters):
    height = signals["height_m"]
    start_height = signals["start_height_m"]
    tilt = signals["tilt_rad"]
    left_sole, right_sole = signals["left_sole"], signals["right_sole"]
    feet = left_sole + right_sole
    other = signals["other_ground_contact"]
    clear = 1 - other
    support = clear * (feet > 0)
    posture = ((height - 0.065) / 0.04).clamp(0, 1) * (-(tilt / 0.45).square()).exp()
    rise = (height - signals["previous_height_m"]).clamp(-0.02, 0.02)
    command = signals["command_forward_m_s"]
    yaw_error = signals["yaw_rate_rad_s"] - signals["command_yaw_rate_rad_s"]

    seated = (start_height >= 0.052) & (start_height <= 0.072)
    crouch = (start_height >= 0.04) & (start_height < 0.052)
    walking = signals["regained_support"] > 0
    rising = ~walking & (start_height < 0.095)
    action_control = rising | walking
    left_budget_squared = torch.where(rising, RISING_LEG_BUDGET**2,
                                      torch.where(left_sole > 0, STANCE_LEG_BUDGET**2, SWING_LEG_BUDGET**2))
    right_budget_squared = torch.where(rising, RISING_LEG_BUDGET**2,
                                       torch.where(right_sole > 0, STANCE_LEG_BUDGET**2, SWING_LEG_BUDGET**2))
    head_budget_squared = torch.where(rising, RISING_HEAD_NECK_BUDGET**2, WALKING_HEAD_NECK_BUDGET**2)
    launch = seated * (1 - signals["regained_support"])
    alignment = signals["heading_alignment"]
    heading_clear = ((1.22 - tilt) / 0.52).clamp(0, 1)
    heading_ok = ((alignment - 0.50) / 0.37).clamp(0, 1)
    lift = ((height - start_height) / 0.035).clamp(0, 1)
    planted_rise = (feet > 0) * (-(tilt / 0.42).square()).exp()
    angular_speed_sq = (
        signals["roll_rate_rad_s"].square() + signals["pitch_rate_rad_s"].square() + yaw_error.square()
    )
    angular_cost = ((1 + angular_speed_sq / 16).sqrt() - 1).clamp(max=4)
    forward = torch.where(seated | crouch, signals["start_forward_m_s"], signals["forward_m_s"])
    tracking = (-((forward - command) / 0.16).square()).exp() - (-(command / 0.16).square()).exp()
    crouch_heading_ok = ((alignment - HEADING_ZERO_ALIGNMENT) /
                         (HEADING_FULL_ALIGNMENT - HEADING_ZERO_ALIGNMENT)).clamp(0, 1)
    completion = 1 - seated * (1 - heading_ok) - crouch * (1 - crouch_heading_ok)
    flight = (feet == 0) * clear * ((0.105 - height) / 0.03).clamp(0, 1)

    reference = reference_actions(tuple(tuple(row) for row in parameters["rise_actions"]), height.dtype, height.device)
    step = signals["episode_step"].long()
    seated_walk = seated & (step > 50) & (signals["regained_support"] > 0)
    seated_drift = ((SEATED_WALK_HEADING_SOFT_LIMIT - alignment) /
                    (SEATED_WALK_HEADING_SOFT_LIMIT - SEATED_WALK_HEADING_FULL_PENALTY)).clamp(0, 1)
    reference_phase = seated & (step >= 1) & (step <= len(reference))
    actions = torch.stack([signals[f"launch_action_{index}"] for index in range(14)], dim=-1)
    target = reference[(step - 1).clamp(0, len(reference) - 1)]
    reference_error = (actions - target).square().mean(dim=-1).clamp(max=4.0)

    crouch_reference = reference_actions(tuple(tuple(row) for row in parameters["crouch_actions"]),
                                        height.dtype, height.device)
    crouch_phase = crouch & (step >= 1) & (step <= len(crouch_reference))
    crouch_target = crouch_reference[(step - 1).clamp(0, len(crouch_reference) - 1)]
    crouch_error = (actions - crouch_target).square().mean(dim=-1).clamp(max=4.0)
    return {
        "supported_rise": 8.0 * support * rise,
        "balance": 0.45 * support * posture,
        "forward_tracking": 2.2 * clear * posture * tracking,
        "alternating_steps": 4.0 * posture * clear * signals["alternating_support"] * (forward / 0.12).clamp(0, 1),
        "renewed_body_contact": -1.2 * signals["regained_support"] * other,
        "left_leg_action_control": regional_cost(
            signals["left_leg_action_delta_squared"], left_budget_squared, action_control, 0.75),
        "right_leg_action_control": regional_cost(
            signals["right_leg_action_delta_squared"], right_budget_squared, action_control, 0.75),
        "head_neck_action_control": regional_cost(
            signals["head_neck_action_delta_squared"], head_budget_squared, action_control, 0.90),
        "complete_walk": 80.0 * signals["walking_complete"] * completion,
        "yaw_rate_error": -0.35 * (yaw_error / 2).square().clamp(max=4),
        "seated_support_transfer": 3.0 * launch * clear * lift * planted_rise,
        "seated_rotation": -2.0 * launch * angular_cost,
        "seated_heading": -2.0 * seated * heading_clear * (1 - alignment),
        "seated_flight": -2.0 * launch * flight,
        "seated_rise_reference": -parameters.get("reference_weight", 4.0) * reference_phase * reference_error,
        "crouch_heading": -parameters.get("crouch_heading_weight", 8.0) * crouch
                          * heading_clear * (1 - alignment),
        "crouch_launch_reference": -parameters.get("crouch_reference_weight", 8.0) * crouch_phase * crouch_error,
        "seated_walk_heading": -parameters.get("seated_walk_heading_weight", 1.25)
                               * seated_walk * heading_clear * seated_drift,
    }
