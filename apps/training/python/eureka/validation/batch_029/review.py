"""Compare first-step and walking metrics on matched native recordings."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from typing import TypedDict

import torch

from eureka.startup_phase import RISING, STEPPING, WALKING, StartupPhase
from eureka.validation.standup_review import read
from eureka.validation.startup_review import heading, native_pose
from eureka.walk_progress import MAX_TILT_RAD, MIN_HEIGHT_M
from training.preview_log import read_scored_preview

PHASE_NAMES = ("rising", "stepping", "walking")
ADDED_TERMS = ("stepping_forward", "walking_forward", "stepping_heading_recovery", "walking_heading_recovery")
METRICS = (
    "stepping_at_s",
    "walking_at_s",
    "stepping_peak_heading_deg",
    "walking_entry_heading_deg",
    "final_heading_deg",
    "tail_forward_m_s",
)


def replay_series(row):
    log = read_scored_preview(row)
    initial = log.records["initial"]
    initial_yaw = heading(initial["trunkQuaternion"])
    contact_map = log.records["contact-map"]
    poses = [native_pose(sample, contact_map) for sample in log.samples]
    if len(poses) != 250:
        raise ValueError(f"incomplete native replay for {row['start_id']}")
    previous_position = initial["trunkPosition"]
    previous_yaw = initial_yaw
    series = []
    for pose in poses:
        position = pose["trunkPosition"]
        yaw = pose["yaw"]
        left, right, other = pose["contactFlags"]
        supported = (
            position[2] >= MIN_HEIGHT_M
            and pose["tiltDeg"] <= math.degrees(MAX_TILT_RAD)
            and not other
            and (left or right)
        )
        dx, dy = position[0] - previous_position[0], position[1] - previous_position[1]
        forward = (dx * math.cos(previous_yaw) + dy * math.sin(previous_yaw)) / 0.02
        angle = abs(math.degrees(math.remainder(yaw - initial_yaw, math.tau)))
        series.append((supported, left, right, forward, angle))
        previous_position, previous_yaw = position, yaw
    return series


def motion_metrics(rows):
    series = torch.tensor([replay_series(row) for row in rows])
    phase = StartupPhase(series.new_zeros(len(rows)), 0.02)
    states = []
    for index in range(series.shape[1]):
        supported, left, right, forward, _ = series[:, index].unbind(dim=1)
        steps = torch.full((len(rows),), index + 1, dtype=torch.long)
        states.append(phase.observe(steps, supported.bool(), left.bool(), right.bool(), forward).clone())
    result = {}
    for row, samples, labels in zip(rows, series.tolist(), torch.stack(states, dim=1).tolist(), strict=True):
        first_stepping = next((i for i, label in enumerate(labels) if label == STEPPING), None)
        first_walking = next((i for i, label in enumerate(labels) if label == WALKING), None)
        angles = [sample[-1] for sample in samples]
        stepping_angles = [
            angle
            for i, (angle, label) in enumerate(zip(angles, labels, strict=True))
            if label == STEPPING and (first_walking is None or i < first_walking)
        ]
        result[row["start_id"]] = {
            "stepping_at_s": (first_stepping + 1) * 0.02 if first_stepping is not None else None,
            "walking_at_s": (first_walking + 1) * 0.02 if first_walking is not None else None,
            "stepping_peak_heading_deg": max(stepping_angles) if stepping_angles else None,
            "walking_entry_heading_deg": angles[first_walking] if first_walking is not None else None,
            "final_heading_deg": angles[-1],
            "tail_forward_m_s": row["mean_forward_m_s"],
        }
    return result


def compare_replays(before_path, after_path):
    before, after = read(before_path), read(after_path)
    before_cases = {row["start_id"]: row for row in before["replays"]}
    after_cases = {row["start_id"]: row for row in after["replays"]}
    if before_cases.keys() != after_cases.keys():
        raise ValueError("paired reports have different case coverage")
    for case, new in after_cases.items():
        if any(new[key] != before_cases[case][key] for key in ("group", "mcap_sha256", "tick", "segment")):
            raise ValueError(f"different recorded starts for {case}")
    phases_before = motion_metrics(before["replays"])
    phases_after = motion_metrics(after["replays"])
    cases = {
        key: {"group": row["group"], "before": phases_before[key], "after": phases_after[key]}
        for key, row in after_cases.items()
    }
    summary = {}
    for group in sorted({row["group"] for row in cases.values()}):
        subset = [row for row in cases.values() if row["group"] == group]
        stats = {}
        for side in ("before", "after"):
            stats[side] = {}
            for metric in METRICS:
                values = [row[side][metric] for row in subset if row[side][metric] is not None]
                stats[side][metric] = {"observed": len(values), "median": median(values) if values else None}
        summary[group] = {"cases": len(subset), **stats}
    return {
        "before_checkpoint": before["checkpoint"],
        "after_checkpoint": after["checkpoint"],
        "summary": summary,
        "cases": cases,
    }


class PhaseTermStats(TypedDict):
    positive_steps: int
    negative_steps: int
    absolute_total: float


class PhaseStats(TypedDict):
    samples: int
    terms: dict[str, PhaseTermStats]
    absolute_total: float


def reward_trace(path):
    result: dict[str, PhaseStats] = {
        phase: {
            "samples": 0,
            "terms": {term: {"positive_steps": 0, "negative_steps": 0, "absolute_total": 0.0} for term in ADDED_TERMS},
            "absolute_total": 0.0,
        }
        for phase in PHASE_NAMES
    }
    with path.open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        phase_index = header["input_columns"].index("startup_phase")
        term_indices = {term: header["reward_columns"].index(term) for term in ADDED_TERMS}
        for line in stream:
            row = json.loads(line)
            if row["type"] != "step":
                continue
            phase = row["inputs"][phase_index]
            if phase not in (RISING, STEPPING, WALKING):
                raise ValueError(f"invalid startup phase at step {row['step']}")
            name = PHASE_NAMES[int(phase)]
            summary = result[name]
            summary["samples"] += 1
            contribution = row["contribution"]
            summary["absolute_total"] += sum(map(abs, contribution))
            for term, index in term_indices.items():
                value = contribution[index]
                if value and not term.startswith(name + "_"):
                    raise ValueError(f"{term} fired during {name} at step {row['step']}")
                stats = summary["terms"][term]
                stats["positive_steps"] += value > 0
                stats["negative_steps"] += value < 0
                stats["absolute_total"] += abs(value)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-report", type=Path, required=True)
    parser.add_argument("--after-report", type=Path, required=True)
    parser.add_argument("--reward-trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare_replays(args.before_report, args.after_report)
    report["reward_trace"] = reward_trace(args.reward_trace)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
