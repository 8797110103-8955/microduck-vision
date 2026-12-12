"""Freeze startup expectations and record each attempt against those expectations."""

import argparse
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from typing import TypedDict

from eureka.standup_program import digest

from .standup_review import POSES, near, read
from .startup_review import score_checkpoint

PLAN_NAME = "plan.json"
SNAPSHOT_NAME = "startup-gate.json"
RESULT_NAME = "round-result.json"
LIMITS = ("max_abs_final_heading_deg", "max_last_nonfoot_contact_step", "min_forward_m_s")


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def ppo_reviews(round_dir, stage):
    folder = round_dir / "reviews" / "ppo" / stage
    if os.name != "nt":
        return folder
    # The plan digest and checkpoint name can exceed MAX_PATH inside AppData.
    absolute = str(folder.resolve())
    if absolute.startswith("\\\\?\\"):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        pending = Path(output.name)
        try:
            json.dump(data, output, indent=2, allow_nan=False)
            output.write("\n")
            output.close()
            try:
                path.hardlink_to(pending)
            except FileExistsError:
                if read(path) != data:
                    raise ValueError(f"round record is already frozen: {path}") from None
        finally:
            output.close()
            pending.unlink(missing_ok=True)


def plan_path(ledger, number):
    if type(number) is not int or number < 1:
        raise ValueError("round must be a positive integer")
    return ledger / f"round-{number:03}" / PLAN_NAME


def verify_plan(path):
    plan = read(path)
    if fingerprint({key: value for key, value in plan.items() if key != "sha256"}) != plan["sha256"]:
        raise ValueError(f"round plan digest mismatch: {path}")
    if path != plan_path(path.parent.parent, plan["round"]):
        raise ValueError(f"round plan is outside its numbered ledger directory: {path}")
    return plan


def allow_round(ledger, number):
    plans = sorted(p for p in ledger.glob(f"round-*/{PLAN_NAME}") if re.fullmatch(r"round-\d+", p.parent.name))
    numbers = sorted(verify_plan(path)["round"] for path in plans)
    if not numbers or number == numbers[0]:
        return
    prior = plan_path(ledger, number - 1)
    if not prior.is_file():
        raise ValueError(f"round {number:03} requires a frozen round {number - 1:03}")
    digest_before = verify_plan(prior)["sha256"]
    for path in sorted((prior.parent / "attempts").glob("*.json")):
        result = read(path)
        if (
            result["round"] == number - 1
            and result["plan_sha256"] == digest_before
            and result.get("stage") == "acceptance"
            and result.get("status") == "complete"
            and result["outcome"] == "passed"
        ):
            return
    raise ValueError(
        f"round {number - 1:03} has no registered passing acceptance; retry that round before starting {number:03}"
    )


def frozen_cases(path, source):
    cases = read(path)
    if set(cases) != set(POSES) or any(not isinstance(cases[group], list) or not cases[group] for group in POSES):
        raise ValueError("round expectations require all four initial-pose groups")
    ids = [case for group in POSES for case in cases[group]]
    if any(
        not isinstance(case, str) or re.fullmatch(r"[a-zA-Z0-9_.-]+", case) is None or case in (".", "..")
        for case in ids
    ) or len(set(ids)) != len(ids):
        raise ValueError("round expectations require distinct recorded start IDs")
    result = {}
    for group, starts in cases.items():
        result[group] = {}
        for case in starts:
            result[group][case] = recording(source, case)
    return result


def recording(source, case):
    state = read(source / "starts" / f"{case}.json")
    return {
        "recording_id": state["recordingId"],
        "mcap_sha256": state["mcapSha256"],
        "segment": state["segment"],
        "tick": state["tick"],
    }


def verify_attempt_cases(round_dir, plan):
    source = read(round_dir / "data-source.json")
    registered = {entry["id"] for entry in source["previewStarts"]}
    for group in plan["cases"].values():
        for case, frozen in group.items():
            if case not in registered or recording(round_dir, case) != frozen:
                raise ValueError(f"attempt dataset differs from the frozen round case: {case}")


def check_limits(criteria):
    required = {"minimum_pass_fraction", "forward_m_s", "ramp_steps"}
    if not isinstance(criteria, dict) or not required <= criteria.keys() <= required | {"groups"}:
        raise ValueError("expectations require minimum_pass_fraction, forward_m_s and ramp_steps")
    fraction, forward, ramp = (criteria[name] for name in ("minimum_pass_fraction", "forward_m_s", "ramp_steps"))
    if (
        type(fraction) not in (float, int)
        or not 0 < fraction <= 1
        or type(forward) not in (float, int)
        or not math.isfinite(forward)
        or forward <= 0
        or type(ramp) is not int
        or ramp != 1
    ):
        raise ValueError("invalid passing fraction or direct-start command in expectations (ramp_steps must be 1)")
    groups = criteria.get("groups", {})
    if not isinstance(groups, dict) or not set(groups) <= set(POSES):
        raise ValueError("expectations contain an unknown initial-pose group")
    for group, limits in groups.items():
        if not isinstance(limits, dict) or not set(limits) <= set(LIMITS):
            raise ValueError(f"unknown behavior limit for {group}")
        for name, value in limits.items():
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {name} for {group}")
            if name == "max_abs_final_heading_deg" and value > 180:
                raise ValueError(f"invalid heading limit for {group}")
            if name == "max_last_nonfoot_contact_step" and (type(value) is not int or value > 250):
                raise ValueError(f"invalid contact step for {group}")


def freeze(ledger, number, criteria, cases, source):
    ledger = ledger.resolve()
    path = plan_path(ledger, number)
    check_limits(criteria)
    allow_round(ledger, number)
    plan = {"version": 1, "round": number, "expectations": criteria, "cases": frozen_cases(cases, source)}
    plan["sha256"] = fingerprint(plan)
    save(path, plan)
    return path


def load_for_attempt(path, forward):
    path = path.resolve()
    plan = verify_plan(path)
    allow_round(path.parent.parent, plan["round"])
    if (
        forward is None
        or not near([plan["expectations"]["forward_m_s"]], [forward])
        or plan["expectations"]["ramp_steps"] != 1
    ):
        raise ValueError("training startup command differs from the frozen round plan")
    return {"plan_path": str(path), "plan": plan}


def conditions(row, limits):
    reasons = list(row["failed_checks"])
    checks = (
        ("max_abs_final_heading_deg", lambda limit: abs(row["final_heading_change_deg"]) <= limit),
        ("max_last_nonfoot_contact_step", lambda limit: (row["last_nonfoot_contact_step"] or 0) <= limit),
        ("min_forward_m_s", lambda limit: row["mean_forward_m_s"] >= limit),
    )
    for name, check in checks:
        if name in limits and not check(limits[name]):
            reasons.append(name)
    return reasons


class _Ratio(TypedDict):
    passed: int
    total: int
    fraction: float | None


class _GroupSummary(TypedDict):
    walking: _Ratio
    expectations_met: _Ratio | None
    median_abs_final_heading_deg: float | None
    median_last_nonfoot_contact_step: float | None
    median_forward_m_s: float | None
    median_support_switches: float | None
    failure_counts: dict[str, int]
    failed_cases: dict[str, list[str]]


def ratio(passed: int, total: int) -> _Ratio:
    return {"passed": passed, "total": total, "fraction": passed / total if total else None}


def summarize(rows, plan=None):
    grouped = {group: {} for group in POSES}
    for row in rows:
        group, case = row["group"], row["start_id"]
        if group not in grouped or case in grouped[group]:
            raise ValueError(f"unexpected or duplicate candidate replay: {group}/{case}")
        grouped[group][case] = row
    criteria = plan["expectations"] if plan else None
    groups: dict[str, _GroupSummary] = {}
    for group, observed in grouped.items():
        expected = plan["cases"][group] if plan else observed
        if observed.keys() - expected.keys():
            raise ValueError(f"{group} contains replays outside the frozen case list")
        if criteria:
            for case, row in observed.items():
                if (
                    any(row[key] != value for key, value in expected[case].items())
                    or not near([row["command_m_s"]], [criteria["forward_m_s"]])
                    or row["ramp_steps"] != criteria["ramp_steps"]
                ):
                    raise ValueError(f"replay inputs differ from the frozen round plan for {case}")
        limits = criteria.get("groups", {}).get(group, {}) if criteria else {}
        failures = {case: conditions(row, limits) for case, row in observed.items()}
        failures.update((case, ["missing_replay"]) for case in expected.keys() - observed.keys())
        values = list(observed.values())
        groups[group] = {
            "walking": ratio(sum(row["pass"] for row in values), len(expected)),
            "expectations_met": ratio(sum(not failed for failed in failures.values()), len(expected))
            if criteria
            else None,
            "median_abs_final_heading_deg": median(abs(row["final_heading_change_deg"]) for row in values)
            if values
            else None,
            "median_last_nonfoot_contact_step": median(row["last_nonfoot_contact_step"] or 0 for row in values)
            if values
            else None,
            "median_forward_m_s": median(row["mean_forward_m_s"] for row in values) if values else None,
            "median_support_switches": median(row["support_switches"] for row in values) if values else None,
            "failure_counts": dict(Counter(reason for reasons in failures.values() for reason in reasons)),
            "failed_cases": {case: reasons for case, reasons in failures.items() if reasons},
        }
    count = sum(item["walking"]["total"] for item in groups.values())
    walk = ratio(sum(item["walking"]["passed"] for item in groups.values()), count)
    expectations = [score for item in groups.values() if (score := item["expectations_met"]) is not None]
    matched = ratio(sum(score["passed"] for score in expectations), count) if criteria else None
    threshold = criteria["minimum_pass_fraction"] if criteria else None
    passed = (
        threshold is not None
        and matched is not None
        and matched["fraction"] is not None
        and matched["fraction"] >= threshold
        and all(score["fraction"] is not None and score["fraction"] >= threshold for score in expectations)
    )
    return {
        "outcome": ("passed" if passed else "failed") if criteria else "unscored",
        "walking": walk,
        "expectations_met": matched,
        "groups": groups,
    }


def checkpoint_identity(round_dir, checkpoint):
    if re.fullmatch(r"update-\d{3,}", checkpoint) is None:
        raise ValueError("checkpoint must be an update-NNN ID")
    snapshot = round_dir / "checkpoints" / checkpoint
    metadata = read(snapshot / "checkpoint.json")
    policy = digest((snapshot / "policy.onnx").read_bytes())
    if (
        metadata["id"] != checkpoint
        or metadata["iteration"] != int(checkpoint[7:])
        or metadata["file"] != f"{checkpoint}.pt"
        or digest((round_dir / metadata["file"]).read_bytes()) != metadata["sha256"]
        or read(snapshot / "artifact.json")["onnx_sha256"] != policy
        or metadata.get("onnx_sha256", policy) != policy
    ):
        raise ValueError(f"checkpoint or ONNX digest does not match {checkpoint}")
    return metadata, policy


def verified_checkpoint_rows(round_dir, report, run_id, checkpoint, policy):
    fingerprint = read(round_dir / "simulation-profile.json")["profile"]["execution_fingerprint"]
    if report["run_id"] != run_id:
        raise ValueError("startup report does not belong to this run")
    for record in report["replays"]:
        if record["comparison"] != "trained":
            continue
        row = score_checkpoint(
            Path(record["preview_log"]), run_id=run_id, checkpoint=checkpoint, policy=policy, fingerprint=fingerprint
        )
        if row["samples_sha256"] != record["samples_sha256"]:
            raise ValueError("startup evidence digest changed")
        yield {**row, "group": record["group"]}


def result_for_attempt(round_dir, report, historical_round=None):
    run = read(round_dir / "round.json")
    actual = read(round_dir / "run-result.json")
    if (
        report["run_id"] != run["runId"]
        or actual["status"] != "finished"
        or actual["completed_updates"] < 1
        or actual["completed_updates"] != actual["effective"]["iterations"]
    ):
        raise ValueError("startup report does not belong to the completed round")
    checkpoint = f"update-{actual['completed_updates']:03}"
    policy = digest((round_dir / "checkpoints" / checkpoint / "policy.onnx").read_bytes())
    snapshot_path = round_dir / SNAPSHOT_NAME
    snapshot = read(snapshot_path) if snapshot_path.is_file() else None
    plan = snapshot["plan"] if snapshot else None
    if plan and historical_round is not None and historical_round != plan["round"]:
        raise ValueError("reported round number differs from its frozen plan")
    reference = read(round_dir / "round-input.json")["reference"]
    if (
        snapshot is not None
        and plan
        and (verify_plan(Path(snapshot["plan_path"])) != plan or reference["startup_gate_sha256"] != plan["sha256"])
    ):
        raise ValueError("training did not use the frozen round plan")
    rows = list(verified_checkpoint_rows(round_dir, report, run["runId"], checkpoint, policy))
    if not rows and not plan:
        raise ValueError("report has no candidate startup evidence")
    audit = report["reward_audit"]
    reward = read(round_dir / "reward-config.json")
    if (
        audit["checked_steps"] < 1
        or audit["first_mismatch"] is not None
        or audit["reward_sha256"] != reward["sha256"]
        or audit["reward_sha256"] != reference["reward_sha256"]
    ):
        raise ValueError("startup report does not have a passing reward audit")
    result = {
        "event": "eureka_round_result",
        "version": 1,
        "round": plan["round"] if plan else historical_round,
        "plan_sha256": plan["sha256"] if plan else None,
        "run_id": run["runId"],
        "checkpoint": checkpoint,
        "policy_sha256": policy,
        "reward": {
            "sha256": reward["sha256"],
            "parameters": reward["parameters"],
            "module_sha256": reward.get("module_sha256"),
            "audited_steps": audit["checked_steps"],
            "term_trigger_counts": audit["trigger_counts"],
        },
        "expectations": plan["expectations"] if plan else None,
        **summarize(rows, plan),
    }
    if report.get("replay_errors"):
        result["replay_errors"] = report["replay_errors"]
    return result


def publish(round_dir, report, historical_round=None):
    result = result_for_attempt(round_dir, report, historical_round)
    save(round_dir / RESULT_NAME, result)
    if result["plan_sha256"] is not None:
        ledger = Path(read(round_dir / SNAPSHOT_NAME)["plan_path"]).parent
        save(ledger / "attempts" / f"{result['run_id']}.json", result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return int(result["outcome"] == "failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    task = operations.add_parser("freeze")
    for name in ("ledger", "expectations", "cases", "source-round"):
        task.add_argument(f"--{name}", type=Path, required=True)
    task.add_argument("--round", type=int, required=True)
    task = operations.add_parser("report")
    task.add_argument("--run", type=Path, required=True)
    task.add_argument("--review", type=Path, required=True)
    task.add_argument("--round", type=int, help="logical round number for a historical run with no plan")
    args = parser.parse_args()
    try:
        if args.operation == "freeze":
            print(freeze(args.ledger, args.round, read(args.expectations), args.cases, args.source_round))
            return 0
        return publish(args.run, read(args.review), args.round)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
