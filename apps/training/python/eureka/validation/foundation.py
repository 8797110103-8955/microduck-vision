"""XL330 foundation round reward, reward audit, and native replay."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory


REWARD_TERMS = (
    "supported_rise", "balance", "forward_tracking", "alternating_steps",
    "renewed_body_contact", "action_change", "complete_walk",
)


def evaluate(signals, parameters):
    feet = signals["left_sole"] + signals["right_sole"]
    clear = 1 - signals["other_ground_contact"]
    height = signals["height_m"]
    tilt = signals["tilt_rad"]
    posture = ((height - 0.065) / 0.04).clamp(0, 1) * (-(tilt / 0.45).square()).exp()
    support = clear * (feet > 0)
    forward = signals["forward_m_s"]
    command = signals["command_forward_m_s"]
    tracking = (-((forward - command) / 0.16).square()).exp() - (-(command / 0.16).square()).exp()
    return {
        "supported_rise": 8.0 * support * (height - signals["previous_height_m"]).clamp(-0.02, 0.02),
        "balance": 0.45 * support * posture,
        "forward_tracking": 2.2 * clear * posture * tracking,
        "alternating_steps": 4.0 * posture * clear * signals["alternating_support"]
                             * (forward / 0.12).clamp(0, 1),
        "renewed_body_contact": -1.2 * signals["regained_support"] * signals["other_ground_contact"],
        "action_change": -0.02 * signals["action_delta_squared"],
        "complete_walk": parameters.get("completion_rate", 80.0) * signals["walking_complete"],
    }


def completed_run(round_dir):
    from eureka.task import TASK_ID
    from eureka.validation.standup_review import read
    from eureka.standup_program import digest

    run = read(round_dir / "run-result.json")
    updates = run["completed_updates"]
    if (run["status"] != "finished" or run["task_id"] != TASK_ID
            or updates < 1 or updates != run["effective"]["iterations"]
            or read(round_dir / "data-source.json")["modelKind"] != "xl330"):
        raise ValueError("the XL330 Eureka training run did not complete")

    checkpoint = round_dir / "checkpoints" / f"update-{updates:03}"
    artifact = read(checkpoint / "artifact.json")
    if digest((checkpoint / "policy.onnx").read_bytes()) != artifact["onnx_sha256"]:
        raise ValueError("final policy digest does not match its artifact")
    return run, checkpoint.name


def audit_run(round_dir, *, audit_threads=None):
    from eureka.validation.standup_review import audit_rewards
    from eureka.standup_program import round_reward

    run, checkpoint = completed_run(round_dir)
    if round_reward(round_dir).source is None:
        raise ValueError("the foundation reward audit requires a saved Python reward program")
    return {"updates": run["completed_updates"], "checkpoint": checkpoint,
            "audit": audit_rewards(round_dir, audit_threads=audit_threads)}


def verify_run(round_dir, *, audit_threads=None):
    from eureka.validation.standup_review import audit_rewards, near, read

    run, checkpoint = completed_run(round_dir)
    reward = read(round_dir / "reward-config.json")
    expected = [reward["startup_forward_m_s"], 0, 0]
    audited_commands = 0
    for trace_path in round_dir.glob("reward-steps*.jsonl"):
        with trace_path.open(encoding="utf-8") as trace:
            header = json.loads(next(trace))
            command_indices = [header["input_columns"].index(f"command_{axis}")
                               for axis in ("forward_m_s", "lateral_m_s", "yaw_rate_rad_s")]
            for line in trace:
                row = json.loads(line)
                actual = [row["inputs"][i] for i in command_indices]
                if not near(actual, expected) or not near(row["observation"][48:51], expected):
                    raise ValueError(f"startup command mismatch for {row['start']} at step {row['step']}")
                audited_commands += 1
    audit = audit_rewards(round_dir, audit_threads=audit_threads)
    if audit["first_mismatch"] is not None or audit["checked_steps"] != audited_commands:
        raise ValueError(f"startup reward audit failed: {audit}")
    return run, checkpoint, reward, audit


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["comparison"], row["group"]].append(row)
    result = {}
    for (comparison, group), cases in groups.items():
        result.setdefault(comparison, {})[group] = {
            "passed": sum(row["pass"] for row in cases), "cases": len(cases),
            "median_forward_m_s": median(row["mean_forward_m_s"] for row in cases),
            "median_support_switches": median(row["support_switches"] for row in cases),
            "median_abs_final_heading_deg": median(abs(row["final_heading_change_deg"]) for row in cases),
        }
    return result


def compare_startup(args, forward, checkpoints, *, plan=None):
    app_data = os.environ.get("LOCALAPPDATA")
    scratch = Path(app_data) / "microduck-vision" / "temp" / "training" if app_data else None
    if scratch is not None:
        scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="eureka-replay-", dir=scratch) as directory:
        return replay_startup(args, forward, checkpoints, Path(directory), plan)


def replay_startup(args, forward, checkpoints, directory, plan):
    from eureka.validation.round_gate import SNAPSHOT_NAME
    from eureka.validation.standup_review import POSES, read
    from eureka.validation.startup_review import score_replay
    from training.preview_log import read_preview_log
    from eureka.standup_program import digest

    run_id = read(args.round / "round.json")["runId"]
    cases = {group: list(starts) for group, starts in plan["cases"].items()} if plan else read(args.cases)
    if set(cases) != set(POSES) or any(not cases[group] for group in POSES):
        raise ValueError("startup comparison requires the four initial-pose groups")
    starts = [case for group in POSES for case in cases[group]]
    if len(starts) != len(set(starts)):
        raise ValueError("startup comparison requires distinct initial poses")
    gate = args.round / SNAPSHOT_NAME
    gated = gate.is_file()
    if gated and plan is None:
        frozen = read(gate)["plan"]["cases"]
        if any(set(cases[group]) != set(frozen[group]) for group in POSES):
            raise ValueError("startup comparison requires the frozen case list")
    plans = {"single": directory / "single.json", "velstand": directory / "velstand.json"}
    request = {"afterStep": 0, "rampSteps": 1, "forwardMS": forward}
    write(plans["single"], request)
    write(plans["velstand"], {**request, "walkPolicy": "velstand"})
    policies = {key: digest((args.round / "checkpoints" / cp / "policy.onnx").read_bytes())
                for key, cp in checkpoints.items()}
    expected_fp = read(args.round / "simulation-profile.json")["profile"]["execution_fingerprint"]
    expected_starts = {case: read(args.round / "starts" / f"{case}.json") for case in starts}
    cmd = [args.desktop.resolve(), "--config-dir", args.config.resolve(), "preview",
           "--machine", args.machine, "--run-id", run_id, "--steps", "250"]

    def measure(job):
        comparison, group, case = job
        checkpoint = checkpoints[comparison]
        plan = plans["velstand" if comparison == "direct-velstand" else "single"]
        native = subprocess.run([*cmd, "--checkpoint", checkpoint, "--start-id", case, "--startup-walk", plan],
                                capture_output=True, encoding="utf-8")
        if native.returncode:
            raise RuntimeError(f"{case} in {comparison}: {native.stderr.strip()}")
        log_path = Path(json.loads(native.stdout)["logPath"])
        replay = read_preview_log(log_path)
        row = score_replay(log_path, replay)
        expected = expected_starts[case]
        if ((row["recording_id"], row["mcap_sha256"], row["segment"], row["tick"])
                != (expected["recordingId"], expected["mcapSha256"], expected["segment"], expected["tick"])
                or replay.records["training-fingerprint"] != expected_fp
                or row["startup_policy_sha256"] != policies[comparison]):
            raise ValueError(f"wrong execution contract for {comparison} {case}")
        return {**row, "group": group, "comparison": comparison}

    def measure_case(job):
        try:
            return measure(job)
        except (OSError, KeyError, ValueError, RuntimeError) as error:
            comparison, group, case = job
            if comparison != "trained" or not (gated or plan):
                raise
            return {"group": group, "start_id": case, "error": str(error)}

    jobs = [(name, group, case) for name in checkpoints for group in POSES for case in cases[group]]
    with ThreadPoolExecutor(max_workers=args.replay_workers) as pool:
        results = list(pool.map(measure_case, jobs))
    rows = [row for row in results if "error" not in row]
    if (len({r["execution_fingerprint"] for r in rows}) > 1
            or ("direct-velstand" in checkpoints
                and len({r["walking_policy_sha256"] for r in rows if r["comparison"] == "direct-velstand"}) != 1)):
        raise ValueError("native startup comparisons used inconsistent profiles or walking policies")
    return {"run_id": run_id, "groups": summarize(rows), "replays": rows,
            "replay_errors": [row for row in results if "error" in row]}


def verify_holdout(round_dir, plan, diagnostic_plan):
    from eureka.validation.standup_review import middle_recordings, read, training_recordings

    if plan["round"] != diagnostic_plan["round"]:
        raise ValueError("acceptance and diagnostic plans must belong to the same logical round")
    if plan["expectations"].get("groups", {}) != diagnostic_plan["expectations"].get("groups", {}):
        raise ValueError("acceptance must use the diagnostic plan's behavior limits")
    if plan["expectations"]["minimum_pass_fraction"] < 0.9 or any(
        len(cases) < 20 for cases in plan["cases"].values()
    ):
        raise ValueError("acceptance requires at least 20 starts per group and a 90% passing threshold")
    source = read(round_dir / "data-source.json")
    training = training_recordings(round_dir, source)
    diagnostic = {(case["recording_id"], case["mcap_sha256"])
                  for cases in diagnostic_plan["cases"].values() for case in cases.values()}
    used_recordings, used_digests = map(set, zip(*(training | diagnostic), strict=True))
    holdout = [case for cases in plan["cases"].values() for case in cases.values()]
    if len({(case["mcap_sha256"], case["segment"], case["tick"]) for case in holdout}) != len(holdout):
        raise ValueError("acceptance requires distinct recorded frames")
    for cases in plan["cases"].values():
        if any(case["recording_id"] in used_recordings or case["mcap_sha256"] in used_digests
               for case in cases.values()):
            raise ValueError("acceptance recordings must be held out from training and diagnostic scoring")
    # The plan has already been matched against the published recorded-start files.
    middle_recordings(round_dir, source, [
        {"id": case, "origin": "recorded"} for case in plan["cases"]["middle"]
    ], "acceptance")


def verify_replication(path, run_id, checkpoint, policy, reward, plan):
    from eureka.validation.ppo_report import summarize as summarize_ppo
    from eureka.validation.standup_review import read

    recorded = read(path)
    if len(recorded["seeds"]) != 5:
        raise ValueError("acceptance requires five independent replication runs")
    result = summarize_ppo([Path(run["directory"]) for run in recorded["runs"]], plan, recorded["seeds"])
    if result != recorded or not result["complete"] or result["reward_sha256"] != reward:
        raise ValueError("replication evidence is incomplete or does not match the archived report and reward")
    if not any(run["run_id"] == run_id and any(
        point["checkpoint"] == checkpoint and point["policy_sha256"] == policy for point in run["points"]
    ) for run in result["runs"]):
        raise ValueError("the chosen checkpoint is not part of the five-run replication evidence")


def checkpoint_report(args):
    from eureka.task import TASK_ID
    from eureka.validation.round_gate import (
        checkpoint_identity, ppo_reviews, save, summarize as grade, verified_checkpoint_rows,
        verify_attempt_cases, verify_plan,
    )
    from eureka.validation.standup_review import audit_rewards, near, read
    from eureka.standup_program import round_reward

    plan = verify_plan(args.plan.resolve())
    run_id = read(args.round / "round.json")["runId"]
    actual = read(args.round / "run-result.json")
    if actual["task_id"] != TASK_ID:
        raise ValueError("checkpoint scoring requires a Eureka training run")
    verify_attempt_cases(args.round, plan)
    metadata, policy = checkpoint_identity(args.round, args.checkpoint)
    updates = metadata["iteration"]
    if updates > actual["completed_updates"]:
        raise ValueError("checkpoint is beyond the recorded training progress")
    reward = round_reward(args.round).configuration
    forward = plan["expectations"]["forward_m_s"]
    if not near([reward["startup_forward_m_s"]], [forward]):
        raise ValueError("scoring command differs from the training command")
    if args.acceptance:
        if (args.expected_onnx_sha256 != policy or args.diagnostic_plan is None
                or args.replication_report is None
                or actual["status"] != "finished" or updates == 0):
            raise ValueError("acceptance requires a locked trained ONNX, its diagnostic plan and replication report")
        diagnostic_plan = verify_plan(args.diagnostic_plan.resolve())
        verify_holdout(args.round, plan, diagnostic_plan)
        verify_replication(args.replication_report, run_id, args.checkpoint, policy, reward["sha256"], diagnostic_plan)
    if args.register_acceptance and not args.acceptance:
        raise ValueError("registration requires an explicit acceptance review")
    if args.replay_report is None:
        if args.desktop is None or args.config is None or not args.machine:
            raise ValueError("native scoring requires --desktop, --config and --machine")
        report = compare_startup(args, forward, {"trained": args.checkpoint}, plan=plan)
    else:
        report = read(args.replay_report)
    rows = list(verified_checkpoint_rows(args.round, report, run_id, args.checkpoint, policy))
    scores = grade(rows, plan)
    errors = report.get("replay_errors", [])
    complete = len(rows) == scores["walking"]["total"]

    audit = audit_error = None
    previous = max((point for point in actual.get("checkpoint_updates", []) if point < updates), default=0)
    steps_per_env = actual["effective"]["steps_per_env"]
    step_offset = actual.get("rollout_step_offset", 0)
    if updates:
        try:
            audit = audit_rewards(args.round, first_step=step_offset + previous * steps_per_env + 1,
                                  last_step=step_offset + updates * steps_per_env, include_rows=False,
                                  audit_threads=args.audit_threads)
            if audit["first_mismatch"] is not None:
                audit_error = "reward trace diverged from archived reward code"
        except (OSError, KeyError, ValueError) as error:
            audit_error = str(error)
    result = {
        "event": "eureka_checkpoint_result", "run_id": run_id,
        "round": plan["round"], "expectations": plan["expectations"],
        "stage": "acceptance" if args.acceptance else "diagnostic", "plan_sha256": plan["sha256"],
        "checkpoint": args.checkpoint, "update": updates, "policy_sha256": policy,
        "seed": actual["effective"]["seed"], "reward": reward,
        "environment_steps": metadata.get("environment_steps", updates * steps_per_env * actual["actual_envs"]),
        "training_status": actual["status"], "reward_audit": audit, "reward_error": audit_error,
        "reset_counts_files": [path.name for path in sorted(args.round.glob("reset-counts*.json"))],
        "status": "complete" if complete and audit_error is None else "incomplete",
        "replays": [{**row, "comparison": "trained"} for row in rows], "replay_errors": errors, **scores,
    }
    folder = ppo_reviews(args.round, result["stage"]) / plan["sha256"]
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "plan.json", plan)
    report_path = folder / f"{args.checkpoint}.json"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(result, output, ensure_ascii=False, allow_nan=False)
            output.write("\n")
            output.close()
            temporary.replace(report_path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)
    if args.register_acceptance and result["status"] == "complete" and result["outcome"] == "passed":
        record = {key: result[key] for key in (
            "round", "plan_sha256", "run_id", "checkpoint", "policy_sha256", "stage", "status", "outcome",
        )}
        registered = folder / f"registered-{args.checkpoint}.json"
        save(registered, result)
        record["report"] = str(registered.resolve())
        record["replication_report"] = str(args.replication_report.resolve())
        record["acceptance_plan_sha256"] = plan["sha256"]
        for path, plan_sha256 in ((args.plan, plan["sha256"]), (args.diagnostic_plan, diagnostic_plan["sha256"])):
            ledger = path.resolve().parent
            save(ledger / "attempts" / f"{run_id}-{args.checkpoint}-acceptance.json",
                 {**record, "plan_sha256": plan_sha256})
    return result


def warm_start_evidence(round_dir, preflight_report):
    from eureka.validation.standup_review import read
    from eureka.standup_program import digest

    teacher = read(round_dir / "startup-actor-transfer.json")
    if digest((round_dir / "startup-actor.onnx").read_bytes()) != teacher["onnx_sha256"]:
        raise ValueError("the frozen startup actor does not match its recorded digest")
    initial = digest((round_dir / "checkpoints/update-000/policy.onnx").read_bytes())
    if preflight_report is not None:
        preflight = read(preflight_report)
        if (not preflight["initial_pass"] or preflight["teacher"]["onnx_sha256"] != teacher["onnx_sha256"]
                or preflight["initial_onnx_sha256"] != initial):
            raise ValueError("training did not start from the verified preflight actor")
    return {"initial_onnx_sha256": initial, "teacher": teacher}


def review(args):
    from eureka.validation.standup_review import read

    if args.command == "preflight":
        run = read(args.round / "run-result.json")
        if run["status"] != "stopped" or run["completed_updates"] != 0:
            raise ValueError("the warm-start preflight must contain zero PPO updates")
        reward = read(args.round / "reward-config.json")
        checkpoints = {"direct-velstand": "update-000", "initial": "update-000"}
        audit = None
    else:
        run, final, reward, audit = verify_run(args.round, audit_threads=args.audit_threads)
        checkpoints = {"direct-velstand": final, "initial": "update-000", "trained": final}

    warm_start = (warm_start_evidence(args.round, args.preflight_report)
                  if args.command == "preflight" or args.preflight_report is not None else None)
    result = compare_startup(args, reward["startup_forward_m_s"], checkpoints)
    if warm_start is not None:
        teacher_digest = warm_start["teacher"]["onnx_sha256"]
        if any(row["walking_policy_sha256"] != teacher_digest for row in result["replays"]
               if row["comparison"] == "direct-velstand"):
            raise ValueError("native VelStand baseline differs from the imported actor source")
        initial_pass = all(group["passed"] == group["cases"]
                           for name in ("direct-velstand", "initial") for group in result["groups"][name].values())
        result.update(initial_pass=initial_pass, **warm_start)
    return {**result, "actual": run, "reward_audit": audit}


def main():
    from eureka.validation.round_gate import publish
    from eureka.validation.standup_review import add_audit_threads, positive_count

    def add_replay_workers(parser):
        parser.add_argument("--replay-workers", type=positive_count, default=os.cpu_count() or 1,
                            help="maximum concurrent native replays (default: logical CPU count)")

    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="command", required=True)
    audit = operations.add_parser("audit", help="audit a completed run's frozen Python reward and ONNX")
    audit.add_argument("--round", type=Path, required=True)
    add_audit_threads(audit)
    checkpoint = operations.add_parser("checkpoint", help="score one saved ONNX against a frozen replay plan")
    add_replay_workers(checkpoint)
    add_audit_threads(checkpoint)
    for option in ("round", "plan"):
        checkpoint.add_argument(f"--{option}", type=Path, required=True)
    checkpoint.add_argument("--checkpoint", required=True)
    for option in ("desktop", "config", "replay-report", "diagnostic-plan", "replication-report"):
        checkpoint.add_argument(f"--{option}", type=Path)
    checkpoint.add_argument("--machine")
    checkpoint.add_argument("--acceptance", action="store_true")
    checkpoint.add_argument("--expected-onnx-sha256")
    checkpoint.add_argument("--register-acceptance", action="store_true",
                            help="register a passing holdout after explicitly selecting this policy")
    for name in ("preflight", "review"):
        replay = operations.add_parser(name)
        add_replay_workers(replay)
        for option in ("desktop", "config", "round", "cases", "output"):
            replay.add_argument(f"--{option}", type=Path, required=True)
        replay.add_argument("--machine", required=True)
        if name == "review":
            add_audit_threads(replay)
            replay.add_argument("--preflight-report", type=Path)
            replay.add_argument("--logical-round", type=int, help="logical label for a historical run without a plan")
        else:
            replay.set_defaults(preflight_report=None)
    args = parser.parse_args()
    try:
        if args.command == "audit":
            result = audit_run(args.round, audit_threads=args.audit_threads)
            print(json.dumps(result, indent=2, allow_nan=False))
            return int(result["audit"]["first_mismatch"] is not None)
        if args.command == "checkpoint":
            result = checkpoint_report(args)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
            return int(result["status"] != "complete" or (args.acceptance and result["outcome"] != "passed"))

        result = review(args)
        write(args.output, result)
        if args.command == "preflight" or not result.get("initial_pass", True):
            print(json.dumps(result["groups"], indent=2, allow_nan=False))
            return int(not result["initial_pass"])
        return publish(args.round, result, args.logical_round)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
