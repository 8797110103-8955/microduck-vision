"""Measure the rise up to the first stepping state in native XL330 replays."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import torch

from eureka.startup_phase import STEPPING, StartupPhase
from eureka.validation.standup_review import read
from eureka.validation.startup_review import heading, native_pose
from eureka.walk_progress import MAX_TILT_RAD, MIN_HEIGHT_M
from training.preview_log import read_scored_preview

CONTROL_DT = 0.02
REPLAY_STEPS = 250


def rise_metrics(case):
    log = read_scored_preview(case)
    samples = log.samples
    if len(samples) != REPLAY_STEPS:
        raise ValueError(f"incomplete native replay for {case['start_id']}")

    initial = log.records["initial"]
    contact_map = log.records["contact-map"]
    initial_yaw = heading(initial["trunkQuaternion"])
    initial_height = initial["trunkPosition"][2]
    height_peak = initial_height
    initial_drop = height_rollback = peak_heading = peak_tilt = peak_tilt_rate = 0.0
    last_nonfoot = ready_at = ready_heading = None
    previous_nonfoot = None
    recontacts = 0

    zero_speed = torch.zeros(1)
    phase = StartupPhase(zero_speed, CONTROL_DT)
    for index, sample in enumerate(samples, 1):
        pose = native_pose(sample, contact_map)
        if pose["step"] != index:
            raise ValueError(f"discontinuous native steps for {case['start_id']}")
        height = pose["trunkPosition"][2]
        tilt = pose["tiltDeg"]
        left, right, nonfoot = pose["contactFlags"]
        yaw = abs(math.degrees(math.remainder(pose["yaw"] - initial_yaw, math.tau)))
        peak_heading = max(peak_heading, yaw)
        peak_tilt = max(peak_tilt, tilt)
        peak_tilt_rate = max(peak_tilt_rate, math.hypot(*sample["baseVelocity"][3:5]))
        if height_peak > initial_height:
            height_rollback = max(height_rollback, height_peak - height)
        else:
            initial_drop = max(initial_drop, initial_height - height)
        height_peak = max(height_peak, height)
        if nonfoot:
            recontacts += previous_nonfoot is False and last_nonfoot is not None
            last_nonfoot = index * CONTROL_DT
        previous_nonfoot = nonfoot

        supported = height >= MIN_HEIGHT_M and tilt <= math.degrees(MAX_TILT_RAD) and (left or right) and not nonfoot
        state = phase.observe(
            torch.tensor([index]), torch.tensor([supported]), torch.tensor([left]), torch.tensor([right]), zero_speed
        )
        if state.item() == STEPPING:
            ready_at = index * CONTROL_DT
            ready_heading = yaw
            break

    return {
        "ready_at_s": ready_at,
        "ready_heading_deg": ready_heading,
        "peak_heading_deg": peak_heading,
        "peak_tilt_deg": peak_tilt,
        "peak_roll_pitch_rate_rad_s": peak_tilt_rate,
        "initial_drop_mm": 1000 * initial_drop,
        "height_rollback_mm": 1000 * height_rollback,
        "last_nonfoot_contact_s": last_nonfoot,
        "nonfoot_recontacts": recontacts,
    }


def review(path):
    report = read(path)
    cases = {}
    groups = {}
    for case in report["replays"]:
        case_id = case["start_id"]
        if case_id in cases:
            raise ValueError(f"duplicate native replay for {case_id}")
        identity = {key: case[key] for key in ("group", "mcap_sha256", "tick", "segment")}
        metrics = rise_metrics(case)
        cases[case_id] = {"start": identity, "metrics": metrics}
        groups.setdefault(case["group"], []).append(metrics)
    summary = {}
    for group, rows in groups.items():
        metric_summary = {}
        for metric in rows[0]:
            values = [row[metric] for row in rows if row[metric] is not None]
            metric_summary[metric] = {
                "observed": len(values),
                "median": median(values) if values else None,
                "max": max(values, default=None),
            }
        summary[group] = {
            "cases": len(rows),
            "reached_gate": sum(row["ready_at_s"] is not None for row in rows),
            **metric_summary,
        }
    return {
        "checkpoint": report["checkpoint"],
        "policy_sha256": report["policy_sha256"],
        "groups": summary,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-report", type=Path, required=True)
    parser.add_argument("--after-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"before": review(args.before_report)}
    if args.after_report:
        result["after"] = review(args.after_report)
        before = {case: row["start"] for case, row in result["before"]["cases"].items()}
        after = {case: row["start"] for case, row in result["after"]["cases"].items()}
        if before != after:
            raise ValueError("rise reviews must cover the same recorded starts")
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
