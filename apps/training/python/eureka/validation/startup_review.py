"""Score reaching a sustained walk from a projected recorded startup pose."""

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path

from training.preview_log import read_preview_log

from .standup_review import near

TAIL_STEPS = 100
MIN_FORWARD_M_S = 0.08
MIN_SINGLE_SUPPORT_STEPS = 2
MIN_SUPPORT_SWITCHES = 3
MAX_STEPS_SINCE_SWITCH = 25
MIN_HEIGHT_M = 0.095
MAX_TILT_DEG = 25


def walking_metrics(rows, facing):
    """Measure the final two seconds in the moving body frame and the start frame."""
    previous_foot = None
    foot = None
    streak = switches = 0
    bad = None
    last_switch = None
    along = lateral = 0.0
    for previous, row in pairwise(rows):
        dx = row["trunkPosition"][0] - previous["trunkPosition"][0]
        dy = row["trunkPosition"][1] - previous["trunkPosition"][1]
        c, s = math.cos(previous["yaw"]), math.sin(previous["yaw"])
        along += dx * c + dy * s
        lateral += -dx * s + dy * c
        left, right, other = row["contactFlags"]
        single_foot = left if left != right else None
        if single_foot != foot:
            foot, streak = single_foot, 0
        if foot is not None:
            streak += 1
            if streak == MIN_SINGLE_SUPPORT_STEPS:
                if previous_foot is not None and previous_foot != foot:
                    switches += 1
                    last_switch = row["step"]
                previous_foot = foot
        if bad is None and (other or row["trunkPosition"][2] < MIN_HEIGHT_M or row["tiltDeg"] > MAX_TILT_DEG):
            bad = row["step"]
    start, end = rows[0]["trunkPosition"], rows[-1]["trunkPosition"]
    dx, dy = end[0] - start[0], end[1] - start[1]
    c, s = math.cos(facing), math.sin(facing)
    speed = along / ((len(rows) - 1) * 0.02)
    missing = []
    if bad is not None:
        missing.append("posture_or_body_contact")
    if speed < MIN_FORWARD_M_S:
        missing.append("insufficient_forward_speed")
    if switches < MIN_SUPPORT_SWITCHES:
        missing.append("insufficient_alternating_support")
    elif rows[-1]["step"] - last_switch > MAX_STEPS_SINCE_SWITCH:
        missing.append("stopped_stepping")
    return {
        "pass": not missing,
        "failed_checks": missing,
        "first_bad_posture_step": bad,
        "support_switches": switches,
        "last_support_switch_step": last_switch,
        "mean_forward_m_s": speed,
        "forward_m": along,
        "lateral_m": lateral,
        "start_frame_displacement_m": [dx * c + dy * s, -dx * s + dy * c],
        "final_heading_change_deg": math.degrees(math.remainder(rows[-1]["yaw"] - facing, math.tau)),
    }


def heading(quat):
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def native_pose(row, contact_map):
    position, quat = row["trunkPosition"], row["trunkQuaternion"]
    if (
        len(position) != 3
        or len(quat) != 4
        or not all(map(math.isfinite, position + quat))
        or not near([math.hypot(*quat)], [1], 1e-6)
    ):
        raise ValueError(f"invalid startup pose at step {row['step']}")
    floor = {
        geom
        for pair in row["contacts"]
        if contact_map["floor"] in pair
        for geom in pair
        if geom != contact_map["floor"]
    }
    left, right = contact_map["leftFoot"], contact_map["rightFoot"]
    _, x, y, _ = quat
    tilt = math.degrees(math.acos(max(-1, 1 - 2 * (x * x + y * y))))
    return {
        "step": row["step"],
        "trunkPosition": position,
        "tiltDeg": tilt,
        "yaw": heading(quat),
        "contactFlags": [left in floor, right in floor, bool(floor - {left, right})],
    }


def score(log_path):
    return score_replay(log_path, read_preview_log(log_path))


def score_replay(log_path, replay):
    evidence = replay.records
    request = evidence["request"]
    report = evidence["report"]
    plan = evidence["startup-walk"]
    initial = evidence["initial"]
    recorded = evidence["recorded-start"]
    execution = evidence["execution"]
    contacts = evidence["contact-map"]
    if (
        not request["startId"]
        or initial["physicsStep"] != 0
        or initial["time"] != 0
        or request["runId"] != report["runId"]
        or request["checkpointId"] != report["checkpointId"]
        or execution["execution_fingerprint"] != report["executionFingerprint"]
        or execution["simulation"]["scenario"]["robot_xml"] != recorded["taskDescription"]["robot_xml"]
    ):
        raise ValueError("startup replay did not use the resolved training execution contract")
    expected = recorded["initialState"]
    backlash = expected.get("backlash")
    if (
        not near(initial["trunkPosition"] + initial["trunkQuaternion"], expected["rootPose"])
        or not near(initial["baseVelocity"], expected["rootVelocity"])
        or not near(initial["motorPositions"], expected["jointPositions"])
        or (backlash is not None and not near(initial["passivePositions"], backlash["positions"]))
    ):
        raise ValueError("startup replay initial state differs from the recorded pose")
    after, ramp, speed = (plan[key] for key in ("afterStep", "rampSteps", "forwardMS"))
    if (
        type(after) is not int
        or type(ramp) is not int
        or after < 0
        or ramp <= 0
        or not math.isfinite(speed)
        or speed <= 0
    ):
        raise ValueError("invalid startup command plan")
    startup_digest = report["policySha256"]
    walking_policy = plan.get("walkPolicy")
    walking_digest = startup_digest
    if walking_policy is not None:
        handoff = evidence["walk-handoff"]
        if (
            handoff["firstWalkingStep"] != after + 1
            or handoff["physicsStep"] != after * 4
            or not near([handoff["simulationTime"]], [after * 0.02])
            or handoff["startupSha256"] != startup_digest
        ):
            raise ValueError("startup replay handoff does not match the requested step or policy")
        walking_digest = handoff["walkingSha256"]
    elif after != 0 or "walk-handoff" in evidence:
        raise ValueError("a single-policy startup replay must issue its command from the first step")
    rows = replay.samples
    if len(rows) != (request["steps"] or 250) or len(rows) != report["steps"] or len(rows) != report["policySteps"]:
        raise ValueError("incomplete startup replay")
    if len(rows) < after + ramp + TAIL_STEPS:
        raise ValueError("startup replay needs 100 full-speed steps after the command ramp")
    clock_period = evidence.get("gait-clock")
    if "gait-clock" in evidence and (type(clock_period) is not int or clock_period < 2):
        raise ValueError("startup replay gait clock period is invalid")
    for step, row in enumerate(rows, 1):
        effective = speed * min(1, max(0, step - after) / ramp)
        digest = walking_digest if step > after else startup_digest
        expected_commands = [effective, 0, 0] + [0] * 10
        if clock_period is not None and (walking_policy is None or step <= after):
            phase = math.tau * ((step - 1) % clock_period) / clock_period
            expected_commands[7:9] = [math.sin(phase), math.cos(phase)]
        if (
            row["step"] != step
            or row["physicsStep"] != step * 4
            or not near([row["simulationTime"]], [step * 0.02])
            or row["lastError"] is not None
            or row["phase"] != "driving"
            or row["activePolicySha256"] != digest
            or not near(row["command"]["twist"], [effective, 0, 0])
            or not near(row["effectiveTwist"], [effective, 0, 0])
            or len(row["observation"]) != 61
            or len(row["action"]) != 14
            or not all(map(math.isfinite, row["observation"] + row["action"]))
            or not near(row["observation"][48:], expected_commands)
        ):
            raise ValueError(f"invalid startup evidence at step {step}")
    poses = [native_pose(row, contacts) for row in rows]
    result = walking_metrics(poses[-TAIL_STEPS - 1 :], heading(initial["trunkQuaternion"]))
    return {
        **result,
        "start_id": request["startId"],
        "recording_id": recorded["recordingId"],
        "tick": recorded["tick"],
        "segment": recorded["segment"],
        "mcap_sha256": recorded["mcapSha256"],
        "execution_fingerprint": report["executionFingerprint"],
        "startup_steps": after,
        "ramp_steps": ramp,
        "walk_policy": walking_policy,
        "command_m_s": speed,
        "tail_steps": TAIL_STEPS,
        "last_nonfoot_contact_step": next((row["step"] for row in reversed(poses) if row["contactFlags"][2]), None),
        "startup_policy_sha256": startup_digest,
        "walking_policy_sha256": walking_digest,
        "samples_sha256": replay.samples_sha256,
        "preview_log": str(log_path),
    }


def score_checkpoint(log_path, *, run_id, checkpoint, policy, fingerprint):
    replay = read_preview_log(log_path)
    row = score_replay(log_path, replay)
    request = replay.records["request"]
    if (
        request["runId"] != run_id
        or request["checkpointId"] != checkpoint
        or request["steps"] != 250
        or row["walk_policy"] is not None
        or replay.records["training-fingerprint"] != fingerprint
        or row["walking_policy_sha256"] != policy
        or row["startup_policy_sha256"] != policy
    ):
        raise ValueError(f"startup evidence does not match {run_id}/{checkpoint}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    try:
        result = score(args.log)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
