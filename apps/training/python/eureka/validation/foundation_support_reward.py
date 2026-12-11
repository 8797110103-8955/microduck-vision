"""Test earlier body clearance while preserving the XL330 yaw reward."""


REWARD_TERMS = ("supported_rise", "balance", "forward_tracking", "alternating_steps",
                "renewed_body_contact", "action_change", "complete_walk", "yaw_rate_error",
                "elevated_body_contact")


def evaluate(signals, parameters):
    feet = signals["left_sole"] + signals["right_sole"]
    other = signals["other_ground_contact"]
    clear = 1 - other
    height = signals["height_m"]
    tilt = signals["tilt_rad"]
    posture = ((height - 0.065) / 0.04).clamp(0, 1) * (-(tilt / 0.45).square()).exp()
    support = clear * (feet > 0)
    forward = signals["forward_m_s"]
    command = signals["command_forward_m_s"]
    tracking = (-((forward - command) / 0.16).square()).exp() - (-(command / 0.16).square()).exp()
    yaw_error = signals["yaw_rate_rad_s"] - signals["command_yaw_rate_rad_s"]
    normalized_yaw_error = yaw_error / parameters["yaw_rate_scale_rad_s"]
    lift = height - signals["start_height_m"]
    clearance = ((lift - parameters["body_contact_free_lift_m"]) /
                 parameters["body_contact_ramp_m"]).clamp(0, 1)
    return {
        "supported_rise": 8.0 * support * (height - signals["previous_height_m"]).clamp(-0.02, 0.02),
        "balance": 0.45 * support * posture,
        "forward_tracking": 2.2 * clear * posture * tracking,
        "alternating_steps": 4.0 * posture * clear * signals["alternating_support"]
                             * (forward / 0.12).clamp(0, 1),
        "renewed_body_contact": -1.2 * signals["regained_support"] * other,
        "action_change": -0.02 * signals["action_delta_squared"],
        "complete_walk": parameters.get("completion_rate", 80.0) * signals["walking_complete"],
        "yaw_rate_error": -parameters["yaw_rate_weight"] * normalized_yaw_error.square().clamp(max=4.0),
        "elevated_body_contact": -parameters["body_contact_weight"] * other * clearance,
    }
