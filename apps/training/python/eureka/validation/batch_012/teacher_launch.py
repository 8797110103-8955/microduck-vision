"""Compare an early action guide from exploratory low-seat captures."""

from functools import lru_cache

import torch


USE_START_HEADING = True
USE_LAUNCH_ACTIONS = True
REWARD_TERMS = (
    "supported_rise", "balance", "forward_tracking", "alternating_steps", "renewed_body_contact",
    "action_change", "complete_walk", "yaw_rate_error", "start_heading", "launch_tilt", "launch_flight", "early_action_guide",
)


@lru_cache(maxsize=8)
def action_guide(rows, dtype, device):
    return torch.tensor(rows, dtype=dtype, device=device)


def evaluate(signals, parameters):
    height = signals["height_m"]
    start = signals["start_height_m"]
    tilt = signals["tilt_rad"]
    other = signals["other_ground_contact"]
    feet = signals["left_sole"] + signals["right_sole"]
    posture = ((height - 0.065) / 0.04).clamp(0, 1) * (-(tilt / 0.45).square()).exp()
    clear = 1 - other
    support = clear * (feet > 0)
    low_seat = (-((start - 0.06) / 0.012).square()).exp()
    direction_reliable = ((1.22 - tilt) / 0.65).clamp(0, 1)
    forward = signals["forward_m_s"]
    target_mix = low_seat * parameters.get("directional_tracking", 1.0)
    directed_forward = forward + target_mix * (signals["start_forward_m_s"] - forward)
    command = signals["command_forward_m_s"]
    tracking = (-((directed_forward - command) / 0.16).square()).exp() - (-(command / 0.16).square()).exp()
    spin = (signals["yaw_rate_rad_s"] - signals["command_yaw_rate_rad_s"]) / 2
    tilt_error = ((tilt - 0.4) / 0.75).clamp(0, 1)
    early_flight = (feet == 0) * clear * ((0.105 - height) / 0.025).clamp(0, 1)
    finish_alignment = ((signals["heading_alignment"] + 0.65) / 0.30).clamp(0, 1)
    finish_alignment = 1 - low_seat * (1 - finish_alignment)
    guide = action_guide(tuple(tuple(row) for row in parameters["launch_guide"]), height.dtype, height.device)
    step = signals["episode_step"]
    active_guide = (step >= 1) & (step <= guide.shape[0]) & (start >= 0.050) & (start <= 0.070)
    action = torch.stack([signals[f"launch_action_{index}"] for index in range(guide.shape[1])], dim=-1)
    target = guide[(step.long() - 1).clamp(0, guide.shape[0] - 1)]
    imitation = (action - target).square().mean(dim=-1).clamp(max=4.0)
    return {
        "early_action_guide": -parameters.get("guide_weight", 3.0) * active_guide * imitation,
        "supported_rise": 8.0 * support * (height - signals["previous_height_m"]).clamp(-0.02, 0.02),
        "balance": 0.45 * support * posture,
        "forward_tracking": 2.2 * clear * posture * tracking,
        "alternating_steps": 4.0 * posture * clear * signals["alternating_support"]
                             * (directed_forward / 0.12).clamp(0, 1),
        "renewed_body_contact": -1.2 * signals["regained_support"] * other,
        "action_change": -0.02 * signals["action_delta_squared"],
        "complete_walk": 80.0 * signals["walking_complete"] * finish_alignment,
        "yaw_rate_error": -0.35 * spin.square().clamp(max=4.0),
        "start_heading": -parameters.get("heading", 1.0) * low_seat * direction_reliable
                         * (1 - signals["heading_alignment"]),
        "launch_tilt": -parameters.get("tilt", 0.0) * low_seat * tilt_error.square(),
        "launch_flight": -parameters.get("flight", 0.0) * low_seat * early_flight,
    }
