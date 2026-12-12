"""Measure whether a trained policy uses the gait clock in native rollouts."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort

from eureka.validation.standup_review import read
from training.preview_log import read_scored_preview


def training_clock_audit(path, period):
    phases = set()
    checked_steps = 0
    max_error = 0.0
    with path.open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        step_column = header["input_columns"].index("episode_step")
        for line in stream:
            row = json.loads(line)
            if row["type"] != "step":
                continue
            phase = (int(row["inputs"][step_column]) - 1) % period
            angle = math.tau * phase / period
            error = max(
                abs(a - b) for a, b in zip(row["observation"][55:57], (math.sin(angle), math.cos(angle)), strict=True)
            )
            checked_steps += 1
            phases.add(phase)
            max_error = max(max_error, error)
    if not checked_steps or max_error > 1e-6:
        raise ValueError(f"training clock observations failed for {checked_steps} steps (max {max_error:g})")
    return {"samples": checked_steps, "observed_phases": len(phases), "max_error": max_error}


def review(report_path, model_path):
    report = read(report_path)
    source = model_path.read_bytes()
    if hashlib.sha256(source).hexdigest() != report["policy_sha256"]:
        raise ValueError("clock review ONNX differs from the replay actor")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])
    period = int(session.get_modelmeta().custom_metadata_map["microduck_gait_clock_steps"])
    input_name = session.get_inputs()[0].name

    def infer(observation):
        output = session.run(None, {input_name: observation})[0]
        if not isinstance(output, np.ndarray):
            raise TypeError("policy must return a dense action tensor")
        return output[0]

    metrics = {}
    maximum_reproduction_error = 0.0
    for case in report["replays"]:
        log = read_scored_preview(case)
        if log.records["gait-clock"] != period:
            raise ValueError(f"replay clock differs for {case['start_id']}")
        samples = log.samples
        for window, indices in (("first_1_1_s", range(0, 55, 5)), ("last_2_s", range(150, 250, 5))):
            values = metrics.setdefault(case["group"], {}).setdefault(window, [])
            for index in indices:
                row = samples[index]
                obs = np.asarray([row["observation"]], dtype=np.float32)
                original = infer(obs)
                maximum_reproduction_error = max(
                    maximum_reproduction_error, float(np.max(np.abs(original - row["action"])))
                )
                # Keep the physical observation fixed and move the clock by half a cycle.
                obs[0, 55:57] *= -1
                shifted = infer(obs)
                values.append(float(np.sqrt(np.mean((original - shifted) ** 2))))
    if maximum_reproduction_error > 1e-4:
        raise ValueError(f"native action reproduction error {maximum_reproduction_error:g}")
    summary = {
        group: {
            window: {
                "samples": len(values),
                "median_rms": float(np.median(values)),
                "p90_rms": float(np.quantile(values, 0.90)),
            }
            for window, values in windows.items()
        }
        for group, windows in metrics.items()
    }
    return {
        "checkpoint": report["checkpoint"],
        "period_steps": period,
        "policy_sha256": report["policy_sha256"],
        "maximum_action_reproduction_error": maximum_reproduction_error,
        "half_cycle_action_delta": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--training-trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review(args.report, args.onnx)
    if args.training_trace is not None:
        result["training_clock"] = training_clock_audit(args.training_trace, result["period_steps"])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
