"""Shape the pre-walk transfer, then return to the normal velocity reward."""

USE_START_HEADING = True
REWARD_TERMS = (
    "supported_rise", "balance", "forward_tracking", "alternating_steps", "renewed_body_contact",
    "action_change", "complete_walk", "yaw_rate_error", "launch_heading", "planted_transfer", "launch_rotation",
)


def evaluate(signals, parameters):
    height = signals["height_m"]
    start = signals["start_height_m"]
    other = signals["other_ground_contact"]
    tilt = signals["tilt_rad"]
    feet = signals["left_sole"] + signals["right_sole"]
    clear = 1 - other
    support = clear * (feet > 0)
    posture = ((height - 0.065) / 0.04).clamp(0, 1) * (-(tilt / 0.45).square()).exp()
    low_seat = (-((start - 0.06) / 0.012).square()).exp()
    launch = low_seat * (1 - signals["regained_support"])
    stability = (-(tilt / 0.45).square()).exp()
    height_progress = ((height - start) / 0.035).clamp(0, 1)
    forward = signals["forward_m_s"]
    command = signals["command_forward_m_s"]
    tracking = (-((forward - command) / 0.16).square()).exp() - (-(command / 0.16).square()).exp()
    alignment = signals["heading_alignment"]
    heading_clarity = ((1.22 - tilt) / 0.65).clamp(0, 1)
    rotation = (signals["roll_rate_rad_s"].square() + signals["pitch_rate_rad_s"].square()
                + 0.5 * signals["yaw_rate_rad_s"].square()) / 16
    finish = 1 - low_seat * (1 - ((alignment + 0.65) / 0.3).clamp(0, 1))
    return {
        "supported_rise": 8.0 * support * (height - signals["previous_height_m"]).clamp(-0.02, 0.02),
        "balance": 0.45 * support * posture,
        "forward_tracking": 2.2 * clear * posture * tracking,
        "alternating_steps": 4.0 * posture * clear * signals["alternating_support"]
                             * (forward / 0.12).clamp(0, 1),
        "renewed_body_contact": -1.2 * signals["regained_support"] * other,
        "action_change": -0.02 * signals["action_delta_squared"],
        "complete_walk": 80.0 * signals["walking_complete"] * finish,
        "yaw_rate_error": -0.35 * ((signals["yaw_rate_rad_s"] - signals["command_yaw_rate_rad_s"]) / 2)
                          .square().clamp(max=4.0),
        "launch_heading": -0.8 * launch * heading_clarity * (1 - alignment),
        "planted_transfer": parameters.get("plant", 1.6) * launch * support * height_progress * stability,
        "launch_rotation": -parameters.get("rotation", 0.6) * launch * rotation.clamp(max=8.0),
    }
