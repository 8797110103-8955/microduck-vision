"""Compare early support transfer and spin shaping against the XL330 walking seed."""

REWARD_TERMS = (
    "supported_rise", "balance", "forward_tracking", "alternating_steps", "renewed_body_contact",
    "action_change", "complete_walk", "yaw_rate_error", "early_foot_support", "body_shear",
)


def evaluate(signals, parameters):
    feet = signals["left_sole"] + signals["right_sole"]
    other = signals["other_ground_contact"]
    height = signals["height_m"]
    start = signals["start_height_m"]
    tilt = signals["tilt_rad"]
    clear = 1 - other
    support = clear * (feet > 0)
    posture = ((height - 0.065) / 0.04).clamp(0, 1) * (-(tilt / 0.45).square()).exp()
    forward = signals["forward_m_s"]
    command = signals["command_forward_m_s"]
    tracking = (-((forward - command) / 0.16).square()).exp() - (-(command / 0.16).square()).exp()
    spin = (signals["yaw_rate_rad_s"] - signals["command_yaw_rate_rad_s"]) / 2
    yaw_cost = spin.square().clamp(max=4.0)
    if parameters.get("uncapped_spin", False):
        yaw_cost = 2 * ((1 + spin.square()).sqrt() - 1)
    low_seat = (-((start - 0.06) / 0.012).square()).exp()
    transfer_window = ((0.108 - height) / 0.036).clamp(0, 1) * ((height - start) / 0.012).clamp(0, 1)
    body_shear = ((signals["lateral_m_s"] / 0.24).square() + 0.25 * spin.square()).clamp(max=4)
    return {
        "supported_rise": 8.0 * support * (height - signals["previous_height_m"]).clamp(-0.02, 0.02),
        "balance": 0.45 * support * posture,
        "forward_tracking": 2.2 * clear * posture * tracking,
        "alternating_steps": 4.0 * posture * clear * signals["alternating_support"] * (forward / 0.12).clamp(0, 1),
        "renewed_body_contact": -1.2 * signals["regained_support"] * other,
        "action_change": -0.02 * signals["action_delta_squared"],
        "complete_walk": 80.0 * signals["walking_complete"],
        "yaw_rate_error": -0.35 * yaw_cost,
        "early_foot_support": parameters.get("foot_support", 0.0) * low_seat * transfer_window * support,
        "body_shear": -parameters.get("shear", 0.0) * low_seat * other * body_shear,
    }
