"""Score Eureka checkpoints from desktop MuJoCo replays."""

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from training.preview_log import PREVIEW_CATEGORY, read_preview_log

POSES = ("low-a", "low-b", "middle", "standing")
STEPS = 250


@dataclass(frozen=True)
class ReplayRules:
    steps: int = STEPS
    support_steps: int = 3
    lift_m: float = 0.105
    stand_min_m: float = 0.105
    stand_max_m: float = 0.130
    stand_tilt_deg: float = 15
    stand_omega_rad_s: float = 0.5
    stand_vz_m_s: float = 0.05
    settle_steps: int = 10
    stand_by_step: int = 150
    stand_contact_fraction: float = 0.9
    final_contact_steps: int = 50
    hold_min_m: float = 0.095
    hold_tilt_deg: float = 20
    fall_below_m: float = 0.085
    fall_tilt_deg: float = 45


def load_rules(path, gate="diagnostic"):
    defaults = ReplayRules()
    if path is None:
        return defaults
    overrides = read(path)
    fields = asdict(defaults)
    if not isinstance(overrides, dict) or not overrides.keys() <= fields.keys():
        raise ValueError("unrecognized Eureka replay rule")
    for name, value in overrides.items():
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value <= 0
            or (
                name in ("steps", "support_steps", "settle_steps", "stand_by_step", "final_contact_steps")
                and type(value) is not int
            )
        ):
            raise ValueError(f"invalid replay rule {name}")
    rules = replace(defaults, **overrides)
    if (
        not max(rules.support_steps, rules.stand_by_step, rules.final_contact_steps) <= rules.steps <= 1500
        or rules.settle_steps > rules.stand_by_step
        or rules.stand_min_m > rules.stand_max_m
        or rules.stand_contact_fraction > 1
        or max(rules.stand_tilt_deg, rules.hold_tilt_deg, rules.fall_tilt_deg) > 180
    ):
        raise ValueError("inconsistent Eureka replay rules")
    if gate != "diagnostic":
        minimum = (
            "support_steps",
            "lift_m",
            "stand_min_m",
            "settle_steps",
            "stand_contact_fraction",
            "final_contact_steps",
            "hold_min_m",
        )
        maximum = (
            "stand_max_m",
            "stand_tilt_deg",
            "stand_omega_rad_s",
            "stand_vz_m_s",
            "stand_by_step",
            "hold_tilt_deg",
        )
        if (
            rules.steps != defaults.steps
            or any(getattr(rules, name) < getattr(defaults, name) for name in minimum)
            or any(getattr(rules, name) > getattr(defaults, name) for name in maximum)
        ):
            raise ValueError("screen and acceptance rules must meet or tighten the default checks")
    return rules


def read(path):
    return json.loads(path.read_bytes())


def fixed_reward_sample(row, parameters, weights):
    inputs, transition = row["inputs"], row["transition"]
    numbers = (
        [transition[key] for key in ("start_height_m", "previous_progress", "progress")]
        + transition["action"]
        + transition["previous_action"]
    )
    if not all(type(value) in (int, float) and math.isfinite(value) for value in numbers):
        raise ValueError("nonfinite_transition")
    height, tilt, left, right, other, joint_error, omega, slip, delta, action_rate = inputs
    p = parameters
    start_height = transition["start_height_m"]
    span = p["target_height_m"] - start_height
    progress = min(max((height - start_height) / max(span, 1e-6), 0), 1)
    expected_delta = (progress - transition["previous_progress"]) if span > p["progress_min_span_m"] else 0
    action_changes = [
        (current - previous) ** 2
        for current, previous in zip(transition["action"], transition["previous_action"], strict=True)
    ]
    expected_action_rate = math.fsum(action_changes) / len(action_changes)

    expected_hold = (
        (left + right)
        / 2
        * (1 - other)
        * math.exp(
            -(((height - p["target_height_m"]) / p["hold_height_scale_m"]) ** 2)
            - (tilt / p["hold_tilt_scale_rad"]) ** 2
            - joint_error / p["hold_joint_scale_rad"] ** 2
            - (omega / p["hold_angular_speed_scale_rad_s"]) ** 2
            - slip / p["hold_slip_scale_m_s"] ** 2
        )
    )
    supported = (left or right) and tilt <= math.radians(p["progress_max_tilt_deg"])
    supported = supported and (not other or not p["progress_requires_feet_only"])
    raw = [expected_hold, min(expected_delta, 0) + max(expected_delta, 0) * bool(supported), expected_action_rate]
    expected = [value * weight for value, weight in zip(raw, weights, strict=True)]
    checks = (
        ("height_progress", [transition["progress"], delta], [progress, expected_delta], 1e-6),
        ("action_rate", [action_rate], [expected_action_rate], 1e-6),
    )
    return raw, expected, math.fsum(expected), checks


def program_reward_sample(row, config, evaluate):
    import torch

    from eureka.standup_program import compute_terms

    dt = config["step_dt_s"]
    with torch.no_grad():
        rates = compute_terms(
            evaluate,
            config["terms"],
            torch.tensor([row["inputs"]], dtype=torch.float32),
            config["parameters"],
            config["signals"],
        )[0]
        # Check RewardManager's float32 accumulation from the original device rates.
        # Recomputed CPU rates are checked separately because kernels can round differently.
        totals = rates.new_zeros((2,))
        scaled = torch.stack((rates, rates.new_tensor(row["raw"]))) * dt
        for contribution in scaled.unbind(-1):
            totals.add_(contribution)
        total, recorded_total = totals.tolist()
    raw = rates.tolist()
    checks = (
        ("contribution", row["contribution"], [rate * dt for rate in row["raw"]], 0.0),
        ("total", [row["total"]], [recorded_total], 0.0),
    )
    return raw, [value * dt for value in raw], total, checks


def audit_rewards(
    round_dir, *, start_id=None, env=None, first_step=None, last_step=None, include_rows=True, audit_threads=None
):
    from functools import partial

    from eureka.standup_program import load_snapshot, round_reward
    from eureka.standup_reward import INPUT_COLUMNS, TERMS

    selection = round_reward(round_dir)
    config = selection.configuration
    digest = config["sha256"]
    program = selection.source is not None
    if program:
        if audit_threads is not None:
            import torch

            torch.set_num_threads(audit_threads)
        terms, columns, version = tuple(config["terms"]), tuple(config["signals"]), 3
        recompute = partial(program_reward_sample, config=config, evaluate=load_snapshot(round_dir, config))
    else:
        terms, columns, version = TERMS, INPUT_COLUMNS, 2
        parameters = config["parameters"]
        weights = [parameters[f"{name}_weight"] * config["step_dt_s"] for name in terms]
        recompute = partial(fixed_reward_sample, parameters=parameters, weights=weights)
    extract = include_rows and any(value is not None for value in (start_id, env, first_step, last_step))
    result = {
        "reward_sha256": digest,
        "checked_steps": 0,
        "max_total_error": 0.0,
        "max_term_error": 0.0,
        "first_mismatch": None,
        "trigger_counts": dict.fromkeys(terms, 0),
    }
    raw_sum = dict.fromkeys(terms, 0.0)
    contribution_sum = dict.fromkeys(terms, 0.0)
    sampled_starts = Counter()
    valid_samples = 0
    if extract:
        result["rows"] = []

    traces = sorted(round_dir.glob("reward-steps*.jsonl"))
    for path in traces:
        with path.open(encoding="utf-8") as trace:
            header = json.loads(next(trace))
            if (
                header["reward_sha256"] != digest
                or tuple(header["reward_columns"]) != terms
                or header.get("version") != version
                or (program and tuple(header["input_columns"]) != columns)
            ):
                raise ValueError(f"reward configuration or trace schema mismatch in {path}")
            for line in trace:
                row = json.loads(line)
                if (
                    (start_id is not None and row["start"] != start_id)
                    or (env is not None and row["env"] != env)
                    or (first_step is not None and row["step"] < first_step)
                    or (last_step is not None and row["step"] > last_step)
                ):
                    continue
                location = {"file": path.name, "step": row["step"], "env": row["env"], "start": row["start"]}
                result["checked_steps"] += 1
                numbers = row["inputs"] + row["raw"] + row["contribution"] + [row["total"]]
                if (
                    len(row["inputs"]) != len(columns)
                    or len(row["raw"]) != len(terms)
                    or len(row["contribution"]) != len(terms)
                    or not all(type(value) in (int, float) and math.isfinite(value) for value in numbers)
                ):
                    if result["first_mismatch"] is None:
                        result["first_mismatch"] = {**location, "signal": "invalid_reward_sample"}
                    continue
                try:
                    expected_raw, expected, total, checks = recompute(row)
                except ValueError as error:
                    if result["first_mismatch"] is None:
                        result["first_mismatch"] = {**location, "signal": "recompute", "error": str(error)}
                    continue
                # Reward coefficients can amplify cross-device float32 rounding.
                raw_check = ("raw", row["raw"], expected_raw, 1e-5 if program else 1e-6)
                if program:
                    checks = (raw_check,) + checks
                else:
                    checks += (
                        raw_check,
                        ("contribution", row["contribution"], expected, 1e-7),
                        ("total", [row["total"]], [total], 1e-7),
                    )
                result["max_total_error"] = max(result["max_total_error"], abs(total - row["total"]))
                result["max_term_error"] = max(
                    result["max_term_error"],
                    max(abs(a - b) for a, b in zip(row["contribution"], expected, strict=True)),
                )
                for signal, actual, calculated, tolerance in checks:
                    if result["first_mismatch"] is None and not near(actual, calculated, tolerance):
                        result["first_mismatch"] = {
                            **location,
                            "signal": signal,
                            "actual": actual,
                            "calculated": calculated,
                        }
                for name, value in zip(terms, expected_raw, strict=True):
                    result["trigger_counts"][name] += value != 0
                for name, raw, contribution in zip(terms, row["raw"], row["contribution"], strict=True):
                    raw_sum[name] += raw
                    contribution_sum[name] += contribution
                sampled_starts[row["start"]] += 1
                valid_samples += 1
                if extract:
                    result["rows"].append(
                        {
                            **location,
                            "inputs": row["inputs"],
                            "transition": row.get("transition"),
                            "raw": row["raw"],
                            "contribution": row["contribution"],
                            "recomputed": expected,
                            "total": row["total"],
                        }
                    )
    if not result["checked_steps"]:
        raise ValueError("reward audit requires at least one matching traced step")
    result["coverage"] = {
        "first_step": first_step,
        "last_step": last_step,
        "valid_samples": valid_samples,
        "sampled_starts": dict(sampled_starts),
        "trace_files": [path.name for path in traces],
    }
    result["terms"] = {
        name: {
            "raw_sum": raw_sum[name],
            "contribution_sum": contribution_sum[name],
            "raw_mean": raw_sum[name] / valid_samples if valid_samples else None,
            "contribution_mean": contribution_sum[name] / valid_samples if valid_samples else None,
            "triggers": result["trigger_counts"][name],
        }
        for name in terms
    }
    return result


def posture_failures(sample, rules):
    checks = (
        ("height", rules.stand_min_m <= sample["height"] <= rules.stand_max_m),
        ("tilt", sample["tilt"] <= rules.stand_tilt_deg),
        ("angular_speed", sample["omega"] <= rules.stand_omega_rad_s),
        ("vertical_speed", abs(sample["vz"]) <= rules.stand_vz_m_s),
        ("other_contact", not sample["nonfoot"]),
    )
    return [name for name, passed in checks if not passed]


def physical_events(samples, standing=False, rules=ReplayRules()):
    """Score the first confirmed landing and its hold; step zero is the restored pose."""
    support = next(
        (
            i
            for i in range(len(samples) - rules.support_steps + 1)
            if all(sample["feet_only"] for sample in samples[i : i + rules.support_steps])
        ),
        None,
    )
    lift = next(
        (
            i
            for i, sample in enumerate(samples)
            if support is not None and i >= support and sample["feet_only"] and sample["height"] >= rules.lift_m
        ),
        None,
    )
    posture = [posture_failures(sample, rules) for sample in samples]
    settled = [not faults and sample["feet_only"] for faults, sample in zip(posture, samples, strict=True)]
    settle_end = None
    longest = streak = 0
    if lift is not None:
        for step in range(max(1, lift), len(samples)):
            streak = streak + 1 if settled[step] else 0
            longest = max(longest, streak)
            if streak == rules.settle_steps and settle_end is None:
                settle_end = step
    first_stable = settle_end - rules.settle_steps + 1 if settle_end is not None else None
    failure = {"reason": "incomplete", "step": len(samples) - 1}
    hold_contact_fraction = None
    if len(samples) == rules.steps + 1:
        if standing:
            bad = next(
                (
                    i
                    for i, sample in enumerate(samples[1:], 1)
                    if sample["height"] < rules.hold_min_m or sample["tilt"] > rules.hold_tilt_deg or sample["nonfoot"]
                ),
                None,
            )
            failure = {"reason": "lost_standing_hold", "step": bad} if bad is not None else None
        elif settle_end is None or settle_end > rules.stand_by_step:
            reason = (
                "no_support" if support is None else "no_supported_lift" if lift is None else "no_settle_by_deadline"
            )
            failure = {"reason": reason, "step": rules.stand_by_step}
        else:
            bad = next((i for i in range(settle_end + 1, len(samples)) if posture[i]), None)
            failure = {"reason": "lost_standing_hold", "step": bad, "checks": posture[bad]} if bad is not None else None

        hold_from = 1 if standing else first_stable
        if hold_from is not None:
            hold = samples[hold_from:]
            hold_contact_fraction = sum(sample["feet_only"] for sample in hold) / len(hold)
            tail = rules.steps - rules.final_contact_steps + 1
            bad_tail = next((i for i in range(tail, len(samples)) if not settled[i]), None)
            if failure is None and bad_tail is not None:
                failure = {
                    "reason": "unstable_final_window",
                    "step": bad_tail,
                    "checks": posture[bad_tail] or ["bilateral_foot_contact"],
                }
            if failure is None and hold_contact_fraction < rules.stand_contact_fraction:
                failure = {"reason": "insufficient_foot_contact", "step": rules.steps}

    lift_state = samples[lift] if lift is not None else None
    return {
        "support": support,
        "lift": lift,
        "lift_state": lift_state,
        "stand": first_stable,
        "settle_confirmed_at": settle_end,
        "longest_settle_steps": longest,
        "hold_foot_contact_fraction": hold_contact_fraction,
        "failure": failure,
        "pass": failure is None,
        "last_nonfoot": next((i for i in range(len(samples) - 1, -1, -1) if samples[i]["nonfoot"]), None),
        "nonfoot_after_support": next(
            (i for i, sample in enumerate(samples) if support is not None and i > support and sample["nonfoot"]), None
        ),
        "unsupported_height_crossing": next(
            (i for i, sample in enumerate(samples) if sample["height"] >= rules.lift_m and not sample["feet_only"]),
            None,
        ),
        "fall_after_lift": next(
            (
                i
                for i, sample in enumerate(samples)
                if lift is not None
                and i > lift
                and (sample["tilt"] >= rules.fall_tilt_deg or sample["height"] < rules.fall_below_m)
            ),
            None,
        ),
    }


def near(actual, expected, tolerance=1e-7):
    return all(math.isclose(a, b, rel_tol=0.0, abs_tol=tolerance) for a, b in zip(actual, expected, strict=True))


def score(report, pose, policy_sha256, start_id, training_fingerprint, rules=ReplayRules()):
    log_path = Path(report["logPath"])
    replay = read_preview_log(log_path)
    evidence = replay.records
    if evidence["report"] != report:
        raise ValueError("replay log and report do not match")
    if "scripted-actions" in evidence:
        raise ValueError("scripted controls cannot score a policy")
    if "startup-walk" in evidence:
        raise ValueError("walking startup must be scored with eureka.validation.startup_review")
    request, initial = evidence["request"], evidence["initial"]
    recorded = evidence["recorded-start"]
    start = recorded["initialState"]
    backlash = start.get("backlash")
    robot_xml = "robot_groundcontact_backlash.xml" if backlash else "robot_groundcontact.xml"
    contacts = evidence["contact-map"]
    if (
        report["policySha256"] != policy_sha256
        or report["policySteps"] != rules.steps
        or request["startId"] != start_id
        or initial["physicsStep"] != 0
        or any(value for name in ("twist", "head", "body") for value in report["command"][name])
    ):
        raise ValueError("replay request, policy, or horizon does not match")
    execution = evidence["execution"]
    if (
        evidence["training-fingerprint"] != training_fingerprint
        or execution["execution_fingerprint"] != report["executionFingerprint"]
        or execution["simulation"]["scenario"]["robot_xml"] != robot_xml
        or recorded["taskDescription"]["robot_xml"] != robot_xml
    ):
        raise ValueError("replay used a different training body or MuJoCo scene")
    positions_match = near(initial["motorPositions"], start["jointPositions"])
    if backlash:
        positions_match = positions_match and near(initial["passivePositions"], backlash["positions"])
    if (
        not near(initial["trunkPosition"] + initial["trunkQuaternion"], start["rootPose"])
        or not near(initial["baseVelocity"], start["rootVelocity"])
        or not positions_match
    ):
        raise ValueError("restored state differs from frozen start")
    rows = replay.samples
    if len(rows) != rules.steps:
        raise ValueError("incomplete replay")
    samples = []
    soles = {contacts["leftFoot"], contacts["rightFoot"]}
    for i, row in enumerate([initial, *rows]):
        if i and (
            row["step"] != i
            or row["physicsStep"] != i * 4
            or row["lastError"] is not None
            or not near([row["simulationTime"]], [i * 0.02])
            or row["command"] != report["command"]
            or len(row["observation"]) != 61
            or len(row["action"]) != 14
            or not all(map(math.isfinite, row["observation"] + row["action"]))
            or any(row["observation"][48:])
        ):
            raise ValueError(f"invalid native control sample at step {i}")
        floor = {
            geom for pair in row["contacts"] if contacts["floor"] in pair for geom in pair if geom != contacts["floor"]
        }
        quat, position, velocity = row["trunkQuaternion"], row["trunkPosition"], row["baseVelocity"]
        if not all(map(math.isfinite, quat + position + velocity)) or not near([math.hypot(*quat)], [1], 1e-6):
            raise ValueError(f"invalid native pose at step {i}")
        _, x, y, _ = quat
        samples.append(
            {
                "height": position[2],
                "tilt": math.degrees(math.acos(max(-1, 1 - 2 * (x * x + y * y)))),
                "omega": math.hypot(*velocity[3:]),
                "vz": velocity[2],
                "feet_only": floor == soles,
                "nonfoot": bool(floor - soles),
            }
        )
    return {
        **physical_events(samples, pose == "standing", rules),
        "preview_log": str(log_path),
        "executed_steps": len(rows),
        "end_reason": "horizon",
        "rules": asdict(rules),
        "alignment": {
            "root": True,
            "joint_positions": True,
            "robot_xml": robot_xml,
            "recording_id": recorded["recordingId"],
            "segment": recorded["segment"],
            "tick": recorded["tick"],
            "mcap_sha256": recorded["mcapSha256"],
        },
        "samples_sha256": replay.samples_sha256,
        "peak_height_m": max(s["height"] for s in samples),
        "execution_fingerprint": report["executionFingerprint"],
        "displacement_m": [b - a for a, b in zip(initial["trunkPosition"][:2], rows[-1]["trunkPosition"][:2])],
    }


def controls(path, *, case=None, env=None, first_step=None, last_step=None):
    result = {}
    with path.open("rb") as stream:
        first = stream.readline()
        if not first:
            return result
        stream.seek(0)
        if json.loads(first).get("category") == PREVIEW_CATEGORY:
            replay = read_preview_log(path)
            rows = replay.samples
            case = case or replay.records["request"].get("startId")
            contact_map = replay.records.get("contact-map")
        else:
            rows = (json.loads(line) for line in stream)
            contact_map = None
        for row in rows:
            if "step" not in row:
                continue
            step = row["step"]
            if (
                (first_step is not None and step < first_step)
                or (last_step is not None and step > last_step)
                or (env is not None and "env" in row and row["env"] != env)
                or (case is not None and "start" in row and row["start"] != case)
            ):
                continue
            key = (row.get("start", case), step)
            if key[0] is None or key in result:
                raise ValueError(f"{path} needs a unique case and environment for step {step}")
            observation = row.get("observation")
            contacts = row.get("contactFlags")
            if contacts is None and contact_map is not None and "contacts" in row:
                floor = contact_map["floor"]
                touched = {b if a == floor else a for a, b in row["contacts"] if floor in (a, b)}
                feet = (contact_map["leftFoot"], contact_map["rightFoot"])
                contacts = [*(foot in touched for foot in feet), bool(touched.difference(feet))]
            result[key] = {
                "lagged_joint_velocity": observation[20:34] if observation else None,
                "projected_gravity": observation[3:6] if observation else None,
                "previous_action": observation[34:48] if observation else None,
                "action": row.get("action", row.get("transition", {}).get("action")),
                "contacts": contacts,
                "actuator_history": row.get("actuatorHistory"),
                "error": row.get("lastError"),
            }
    return result


def compare_controls(left, right, tolerance):
    if not (left or right):
        raise ValueError("no matching control samples")
    result = {"tolerance": tolerance, "first_mismatch": None, "rows": []}
    for key in sorted(left.keys() | right.keys()):
        first, second = left.get(key), right.get(key)
        row = {"case": key[0], "step": key[1]}
        if first is None or second is None:
            row.update(status="not_executed", left=first, right=second)
        elif first["error"] or second["error"]:
            row.update(status="replay_error", left=first, right=second)
        else:
            signals = {}
            row.update(status="compared", signals=signals)
            for signal in first:
                if signal == "error":
                    continue
                a, b = first[signal], second[signal]
                entry = {"left": a, "right": b}
                if a is None or b is None or None in a or None in b:
                    entry["status"] = "missing"
                elif len(a) != len(b):
                    entry["status"] = "layout_mismatch"
                else:
                    delta = [y - x for x, y in zip(a, b)]
                    entry.update(delta=delta, status="different" if any(abs(x) > tolerance for x in delta) else "match")
                if entry["status"] in ("layout_mismatch", "different") and result["first_mismatch"] is None:
                    result["first_mismatch"] = {**row, "signal": signal}
                    result["first_mismatch"].pop("signals")
                signals[signal] = entry
        result["rows"].append(row)
    return result


def selected_steps(parser):
    parser.add_argument("--start-id")
    parser.add_argument("--env", type=int)
    parser.add_argument("--first-step", type=int)
    parser.add_argument("--last-step", type=int)


def recorded_identity(round_dir, registered, start_id, *, require_middle_height=False):
    if Path(start_id).name != start_id:
        raise ValueError("invalid registered start ID")
    start = read(round_dir / "starts" / f"{start_id}.json")
    key = start["recordingId"], start["mcapSha256"]
    if key not in registered:
        raise ValueError(f"start {start_id} does not match a registered MCAP")
    if require_middle_height and not 0.075 <= start["initialState"]["rootPose"][2] <= 0.100:
        raise ValueError(f"middle start {start_id} must be 75–100 mm high at step zero")
    return key


def training_recordings(round_dir, source):
    runs = round_dir.parent.parent
    seen = set()
    identities = set()
    while True:
        record = read(round_dir / "round.json")
        if record["runId"] in seen:
            raise ValueError("cyclic middle acceptance training lineage")
        seen.add(record["runId"])
        starts = [start_id for group in source["trainingGroups"] for start_id in group["starts"]]
        if not starts:
            raise ValueError("middle acceptance requires a frozen training source for each ancestor")
        registered = {(item["recordingId"], item["mcapSha256"]) for item in source["recordings"]}
        identities.update(recorded_identity(round_dir, registered, start_id) for start_id in starts)
        initialization = record.get("initialization")
        if initialization is None:
            return identities
        parents = [
            path.parent
            for path in runs.glob("*/round-*/round.json")
            if read(path)["runId"] == initialization["parentRunId"]
        ]
        if len(parents) != 1:
            raise ValueError("middle acceptance requires a unique parent round in the training lineage")
        round_dir = parents[0]
        source = read(round_dir / "data-source.json")


def middle_recordings(round_dir, source, cases, gate):
    registered = {(item["recordingId"], item["mcapSha256"]) for item in source["recordings"]}
    identities = {
        case["id"]: recorded_identity(round_dir, registered, case["id"], require_middle_height=gate != "diagnostic")
        for case in cases
    }
    if gate == "diagnostic":
        return identities
    if any(case["origin"] != "recorded" for case in cases):
        raise ValueError("middle gate requires recorded starting poses")
    required = 2 if gate == "screen" else 3
    max_cases = 3 if gate == "screen" else 10
    by_recording = Counter(recording for recording, _ in identities.values())
    by_digest = Counter(digest for _, digest in identities.values())
    if len(set(identities.values())) != len(by_recording) or len(by_recording) != len(by_digest):
        raise ValueError("middle gate requires a distinct digest for each recording")
    if len(by_recording) < required or max(by_recording.values()) > max_cases:
        raise ValueError(
            f"middle {gate} requires {required} independent MCAPs and at most {max_cases} cases per recording"
        )
    if gate == "acceptance":
        train_recordings, train_digests = map(set, zip(*training_recordings(round_dir, source)))
        if by_recording.keys() & train_recordings or by_digest.keys() & train_digests:
            raise ValueError("middle acceptance recordings must be held out from training")
    return identities


def middle_results(results, identities):
    by_recording = {}
    for row in results:
        recording, digest = identities[row["id"]]
        summary = by_recording.setdefault(recording, {"mcap_sha256": digest, "passed": 0, "cases": 0})
        summary["cases"] += 1
        summary["passed"] += row["pass"]
    for summary in by_recording.values():
        summary["meets_minimum"] = 5 * summary["passed"] >= 4 * summary["cases"]
    return by_recording


def positive_count(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return count


def add_audit_threads(parser):
    parser.add_argument(
        "--audit-threads", type=positive_count, default=1, help="PyTorch CPU threads for reward auditing (default: 1)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    audit = operations.add_parser("audit-reward")
    audit.add_argument("--round", type=Path, required=True)
    audit.add_argument("--output", type=Path, required=True)
    add_audit_threads(audit)
    selected_steps(audit)
    compare = operations.add_parser("compare-controls")
    for option in ("left", "right", "output"):
        compare.add_argument(f"--{option}", type=Path, required=True)
    selected_steps(compare)
    compare.add_argument("--tolerance", type=float, default=1e-6)
    replay = operations.add_parser("replay")
    for option in ("desktop", "config", "round", "cases", "output"):
        replay.add_argument(f"--{option}", type=Path, required=True)
    replay.add_argument("--machine", required=True)
    replay.add_argument("--checkpoint", required=True)
    replay.add_argument("--gate", choices=("diagnostic", "screen", "acceptance"), default="diagnostic")
    replay.add_argument("--rules", type=Path)
    args = parser.parse_args()
    if args.operation == "audit-reward":
        result = audit_rewards(
            args.round,
            start_id=args.start_id,
            env=args.env,
            first_step=args.first_step,
            last_step=args.last_step,
            audit_threads=args.audit_threads,
        )
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in result.items() if key != "rows"}))
        if result["first_mismatch"] is not None:
            raise SystemExit(1)
        return
    if args.operation == "compare-controls":
        if not math.isfinite(args.tolerance) or args.tolerance < 0:
            parser.error("tolerance must be finite and nonnegative")
        selection = {"case": args.start_id, "env": args.env, "first_step": args.first_step, "last_step": args.last_step}
        result = compare_controls(controls(args.left, **selection), controls(args.right, **selection), args.tolerance)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return
    try:
        rules = load_rules(args.rules, args.gate)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    frozen = args.cases.read_bytes()
    cases = json.loads(frozen)
    cases = {
        pose: [{"id": case, "origin": "recorded"} if isinstance(case, str) else case for case in group]
        for pose, group in cases.items()
    }
    source = read(args.round / "data-source.json")
    preview_ids = {case["id"] for case in source["previewStarts"]}
    starts = [case["id"] for group in cases.values() for case in group]
    if set(cases) != set(POSES) or len(set(starts)) != len(starts) or not set(starts) <= preview_ids:
        parser.error("cases must use distinct registered preview starts for all four poses")
    if any(case["origin"] not in ("recorded", "transition") for group in cases.values() for case in group):
        parser.error("case origin must be recorded or transition")
    size = {"screen": 5, "acceptance": 20}.get(args.gate)
    if any(not group or (size is not None and len(group) != size) for group in cases.values()):
        parser.error("invalid case counts for chosen gate")
    try:
        identities = middle_recordings(args.round, source, cases["middle"], args.gate)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    run_id = read(args.round / "round.json")["runId"]
    training_fingerprint = read(args.round / "simulation-profile.json")["profile"]["execution_fingerprint"]
    policy = args.round / "checkpoints" / args.checkpoint / "policy.onnx"
    policy_sha256 = hashlib.sha256(policy.read_bytes()).hexdigest()
    results = {pose: [] for pose in POSES}
    for i in range(max(map(len, cases.values()))):
        for pose in POSES:
            if i >= len(cases[pose]):
                continue
            case = cases[pose][i]
            start = case["id"]
            command = [
                str(args.desktop.resolve()),
                "--config-dir",
                str(args.config.resolve()),
                "preview",
                "--machine",
                args.machine,
                "--run-id",
                run_id,
                "--checkpoint",
                args.checkpoint,
                "--start-id",
                start,
                "--steps",
                str(rules.steps),
            ]
            try:
                process = subprocess.run(command, capture_output=True, encoding="utf-8", check=True)
                result = score(json.loads(process.stdout), pose, policy_sha256, start, training_fingerprint, rules)
                if (
                    pose == "middle"
                    and (result["alignment"]["recording_id"], result["alignment"]["mcap_sha256"]) != identities[start]
                ):
                    raise ValueError("middle replay MCAP differs from the frozen source")
            except subprocess.CalledProcessError as error:
                message = error.stderr.strip() or str(error)
                _, separator, folder = message.rpartition("。预览日志：")
                result = {"pass": False, "end_reason": "replay_error", "executed_steps": None, "error": message}
                if separator and (failure := Path(folder) / "error.json").is_file():
                    result.update(preview=folder, executed_steps=read(failure)["executedSteps"])
            except (OSError, ValueError, KeyError) as error:
                result = {"pass": False, "end_reason": "invalid_evidence", "executed_steps": None, "error": str(error)}
            results[pose].append({**case, **result})
    counts = {pose: sum(row["pass"] for row in results[pose]) for pose in POSES}
    minimum = (
        {"low-a": 5, "low-b": 4, "middle": 4, "standing": 5} if args.gate == "screen" else dict.fromkeys(POSES, 18)
    )
    accepted = None if size is None else all(counts[pose] >= minimum[pose] for pose in POSES)
    by_middle_recording = middle_results(results["middle"], identities)
    middle_floor = all(row["meets_minimum"] for row in by_middle_recording.values())
    if args.gate == "acceptance":
        accepted = accepted and middle_floor
    evidence_valid = not any("error" in case for group in results.values() for case in group)
    if size is not None:
        accepted = accepted and evidence_valid
    by_origin = {
        origin: {
            pose: {
                "passed": sum(row["pass"] and row["origin"] == origin for row in results[pose]),
                "cases": sum(row["origin"] == origin for row in results[pose]),
            }
            for pose in POSES
        }
        for origin in ("recorded", "transition")
    }
    output = {
        "run_id": run_id,
        "checkpoint": args.checkpoint,
        "policy_sha256": policy_sha256,
        "cases_sha256": hashlib.sha256(frozen).hexdigest(),
        "gate": args.gate,
        "accepted": accepted,
        "passed": counts,
        "by_origin": by_origin,
        "middle_by_recording": by_middle_recording,
        "middle_recording_floor_met": middle_floor if args.gate == "acceptance" else None,
        "evidence_valid": evidence_valid,
        "rules": asdict(rules),
        "results": results,
    }
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(counts))
    if accepted is False or not evidence_valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
