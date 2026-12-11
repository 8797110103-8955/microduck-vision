"""Reward a planted, forward-facing launch from the recorded SitStand seat."""

USE_START_HEADING = True
REWARD_TERMS = (
    "supported_rise", "balance", "forward_tracking", "alternating_steps",
    "renewed_body_contact", "action_change", "complete_walk", "yaw_rate_error",
    "seated_support_transfer", "seated_rotation", "seated_heading", "seated_flight",
)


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

    # This height band isolates the frozen low-b reset group. The source
    # recording's crouch starts are below it and the middle starts are above it.
    seated = (start_height >= 0.052) & (start_height <= 0.072)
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
    forward = signals["forward_m_s"] + seated * (signals["start_forward_m_s"] - signals["forward_m_s"])
    tracking = (-((forward - command) / 0.16).square()).exp() - (-(command / 0.16).square()).exp()
    completion = 1 - seated * (1 - heading_ok)
    flight = (feet == 0) * clear * ((0.105 - height) / 0.03).clamp(0, 1)
    return {
        "supported_rise": 8.0 * support * rise,
        "balance": 0.45 * support * posture,
        "forward_tracking": 2.2 * clear * posture * tracking,
        "alternating_steps": 4.0 * posture * clear * signals["alternating_support"] * (forward / 0.12).clamp(0, 1),
        "renewed_body_contact": -1.2 * signals["regained_support"] * other,
        "action_change": -0.02 * signals["action_delta_squared"],
        "complete_walk": 80.0 * signals["walking_complete"] * completion,
        "yaw_rate_error": -0.35 * (yaw_error / 2).square().clamp(max=4),
        "seated_support_transfer": parameters.get("transfer", 3.0) * launch * clear * lift * planted_rise,
        "seated_rotation": -parameters.get("rotation", 2.0) * launch * angular_cost,
        "seated_heading": -parameters.get("heading", 2.0) * seated * heading_clear * (1 - alignment),
        "seated_flight": -parameters.get("flight", 2.0) * launch * flight,
    }
