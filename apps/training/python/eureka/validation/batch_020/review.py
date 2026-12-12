"""Compare regional policy commands with physical joint travel in paired replays."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from typing import NotRequired, TypedDict

import numpy as np
import onnx

from eureka.standup_program import BODY_ACTION_REGIONS
from eureka.validation.standup_review import read
from training.preview_log import read_scored_preview

WINDOWS = {"launch_0_to_1_1_s": slice(0, 55), "walk_final_2_s": slice(150, 250)}
REGIONAL_TERMS = tuple(f"{region}_action_control" for region in BODY_ACTION_REGIONS)


def action_names(path, expected_sha256):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected_sha256:
        raise ValueError(f"ONNX does not match replay report: {path}")
    metadata = {item.key: item.value for item in onnx.load_model_from_string(source).metadata_props}
    return metadata["joint_names"].split(",")


def replay_motion(row, names):
    log = read_scored_preview(row)
    samples = log.samples
    if [sample["step"] for sample in samples] != list(range(1, 251)):
        raise ValueError(f"incomplete native samples for {row['start_id']}")
    position_names = log.records["layout"]["jointNames"]
    actions = np.asarray([sample["action"] for sample in samples])
    positions = np.asarray([sample["positions"] for sample in samples])
    result = {}
    for phase, window in WINDOWS.items():
        regions = {}
        for region, joints in BODY_ACTION_REGIONS.items():
            commands = actions[window, [names.index(joint) for joint in joints]]
            physical = positions[window, [position_names.index(joint) for joint in joints]]
            command_rms = np.sqrt(np.square(np.diff(commands, axis=0)).mean(axis=1))
            position_rms = np.sqrt(np.square(np.diff(physical, axis=0)).mean(axis=1))
            regions[region] = {
                "action_delta_p90": float(np.quantile(command_rms, 0.9)),
                "joint_delta_p90_deg": float(np.degrees(np.quantile(position_rms, 0.9))),
                "joint_excursion_median_deg": float(np.degrees(np.median(np.ptp(physical, axis=0)))),
            }
        result[phase] = regions
    return result


def compare_replays(before_path, before_model, after_path, after_model):
    before, after = read(before_path), read(after_path)
    before_names = action_names(before_model, before["policy_sha256"])
    after_names = action_names(after_model, after["policy_sha256"])
    previous = {row["start_id"]: row for row in before["replays"]}
    cases = []
    for row in after["replays"]:
        old = previous.pop(row["start_id"])
        if any(row[key] != old[key] for key in ("group", "mcap_sha256", "tick", "segment")):
            raise ValueError(f"different recording inputs for {row['start_id']}")
        cases.append(
            {
                "start_id": row["start_id"],
                "group": row["group"],
                "before": replay_motion(old, before_names),
                "after": replay_motion(row, after_names),
            }
        )
    if previous or not cases:
        raise ValueError("paired reports have different case coverage")
    summary = {}
    for group in sorted({case["group"] for case in cases}):
        group_cases = [case for case in cases if case["group"] == group]
        phases = {}
        for phase in WINDOWS:
            regions = {}
            for region in BODY_ACTION_REGIONS:
                metrics = group_cases[0]["before"][phase][region]
                regions[region] = {
                    metric: {
                        "before": median(case["before"][phase][region][metric] for case in group_cases),
                        "after": median(case["after"][phase][region][metric] for case in group_cases),
                    }
                    for metric in metrics
                }
            phases[phase] = regions
        summary[group] = {"cases": len(group_cases), "motion": phases}
    return {
        "before_checkpoint": before["checkpoint"],
        "after_checkpoint": after["checkpoint"],
        "groups": summary,
        "cases": cases,
    }


class RegionalTermStats(TypedDict):
    triggered_steps: int
    absolute_contribution: float
    absolute_share: NotRequired[float | None]


class RegionalPhaseStats(TypedDict):
    steps: int
    total_absolute_contribution: float
    terms: dict[str, RegionalTermStats]


def regional_reward_trace(path):
    phase_stats: dict[str, RegionalPhaseStats] = {
        phase: {
            "steps": 0,
            "total_absolute_contribution": 0.0,
            "terms": {term: {"triggered_steps": 0, "absolute_contribution": 0.0} for term in REGIONAL_TERMS},
        }
        for phase in ("rise", "walk", "before_support_at_standing_height")
    }
    with path.open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        height = header["input_columns"].index("start_height_m")
        support = header["input_columns"].index("regained_support")
        indices = {term: header["reward_columns"].index(term) for term in REGIONAL_TERMS}
        for line in stream:
            row = json.loads(line)
            if row["type"] != "step":
                continue
            if row["inputs"][support] > 0:
                phase = "walk"
            elif row["inputs"][height] < 0.095:
                phase = "rise"
            else:
                phase = "before_support_at_standing_height"
            stats = phase_stats[phase]
            stats["steps"] += 1
            contribution = row["contribution"]
            stats["total_absolute_contribution"] += sum(map(abs, contribution))
            for term, index in indices.items():
                value = contribution[index]
                if value > 0 or (value and phase == "before_support_at_standing_height"):
                    raise ValueError(f"unexpected {term} contribution at step {row['step']}")
                stats["terms"][term]["triggered_steps"] += value < 0
                stats["terms"][term]["absolute_contribution"] -= value
    for stats in phase_stats.values():
        total = stats["total_absolute_contribution"]
        for term in stats["terms"].values():
            term["absolute_share"] = term["absolute_contribution"] / total if total else None
    return phase_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-report", type=Path, required=True)
    parser.add_argument("--before-onnx", type=Path, required=True)
    parser.add_argument("--after-report", type=Path, required=True)
    parser.add_argument("--after-onnx", type=Path, required=True)
    parser.add_argument("--reward-trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare_replays(args.before_report, args.before_onnx, args.after_report, args.after_onnx)
    report["reward"] = regional_reward_trace(args.reward_trace)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
