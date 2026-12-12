"""Measure direct seated launches and preserve the other startup group scores."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from eureka.validation.standup_review import read
from eureka.validation.startup_review import heading, native_pose
from training.preview_log import read_scored_preview


def seated_metrics(replay, criteria):
    log = read_scored_preview(replay)
    rows = log.samples
    initial = log.records["initial"]
    contact_map = log.records["contact-map"]
    if len(rows) != 250 or not 0 < criteria["early_window_steps"] <= len(rows):
        raise ValueError(f"incomplete seated launch for {replay['start_id']}")
    facing = heading(initial["trunkQuaternion"])
    poses = [native_pose(row, contact_map) for row in rows[: criteria["early_window_steps"]]]
    peak_tilt = max(pose["tiltDeg"] for pose in poses)
    peak_heading = max(abs(math.degrees(math.remainder(pose["yaw"] - facing, math.tau))) for pose in poses)
    end_heading = abs(replay["final_heading_change_deg"])
    dx, dy = (rows[-1]["trunkPosition"][axis] - initial["trunkPosition"][axis] for axis in (0, 1))
    advance = dx * math.cos(facing) + dy * math.sin(facing)
    failures = [
        key
        for key, failed in (
            ("sustained_walk", not replay["pass"]),
            ("early_tilt", peak_tilt > criteria["max_peak_tilt_deg"]),
            ("early_heading", peak_heading > criteria["max_peak_abs_heading_deg"]),
            ("final_heading", end_heading > criteria["max_final_abs_heading_deg"]),
            ("forward_displacement", advance < criteria["min_start_frame_advance_m"]),
        )
        if failed
    ]
    return {
        "start_id": replay["start_id"],
        "peak_tilt_deg": peak_tilt,
        "peak_abs_heading_deg": peak_heading,
        "final_abs_heading_deg": end_heading,
        "start_frame_advance_m": advance,
        "last_nonfoot_contact_step": replay["last_nonfoot_contact_step"],
        "failed_checks": failures,
    }


def review(report, criteria):
    seat = [seated_metrics(row, criteria) for row in report["replays"] if row["group"] == "low-b"]
    total = report["groups"]["low-b"]["expectations_met"]["total"]
    if not total or len(seat) > total or len({row["start_id"] for row in seat}) != len(seat):
        raise ValueError("seated launch report contains an invalid case set")
    passed = sum(not row["failed_checks"] for row in seat)
    regressions = {key: group["expectations_met"] for key, group in report["groups"].items() if key != "low-b"}
    threshold = criteria["minimum_pass_fraction"]
    return {
        "event": "eureka_seated_launch_result",
        "checkpoint": report["checkpoint"],
        "policy_sha256": report["policy_sha256"],
        "seated_launch": {"passed": passed, "total": total, "fraction": passed / total},
        "regressions": regressions,
        "qualified": passed / total >= threshold
        and all(group["fraction"] >= threshold for group in regressions.values()),
        "seated_medians": {
            key: median(row[key] for row in seat) if seat else None
            for key in ("peak_tilt_deg", "peak_abs_heading_deg", "final_abs_heading_deg", "start_frame_advance_m")
        },
        "cases": seat,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_report", type=Path)
    parser.add_argument("expectations", type=Path)
    args = parser.parse_args()
    print(json.dumps(review(read(args.checkpoint_report), read(args.expectations)), allow_nan=False))


if __name__ == "__main__":
    main()
