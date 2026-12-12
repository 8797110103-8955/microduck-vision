"""Query Eureka checkpoint evidence, compare reward candidates and summarize PPO replications."""

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from eureka.run import review_updates
from eureka.standup_program import round_reward

from .round_gate import checkpoint_identity, fingerprint, ppo_reviews, verify_plan
from .standup_review import read


def checkpoint_reports(round_dir, plan=None, stage="diagnostic"):
    folder = ppo_reviews(round_dir, stage)
    pattern = f"{plan['sha256']}/update-*.json" if plan else "*/update-*.json"
    return sorted(map(read, folder.glob(pattern)), key=lambda point: (point["plan_sha256"], point["update"]))


def run_curve(round_dir, plan, *, with_feedback=False):
    round_dir = round_dir.resolve()
    actual = read(round_dir / "run-result.json")
    effective = actual["effective"]
    run_id = read(round_dir / "round.json")["runId"]
    training_input = read(round_dir / "round-input.json")
    reward_config = round_reward(round_dir).configuration
    reward = reward_config["sha256"]
    planned = review_updates(effective["iterations"])
    available = {point["checkpoint"]: point for point in checkpoint_reports(round_dir, plan)}
    points: list[dict[str, Any]] = []
    for update in planned:
        checkpoint = f"update-{update:03}"
        point = available.get(checkpoint)
        if point is None:
            reason = (
                "not scored" if (round_dir / "checkpoints" / checkpoint / "checkpoint.json").is_file() else "not saved"
            )
            points.append({"checkpoint": checkpoint, "update": update, "status": "missing", "reason": reason})
            continue
        try:
            _, policy = checkpoint_identity(round_dir, checkpoint)
            if (
                point["run_id"],
                point["update"],
                point["policy_sha256"],
                point["seed"],
                point["reward"]["sha256"],
                point["plan_sha256"],
                point["stage"],
            ) != (run_id, update, policy, effective["seed"], reward, plan["sha256"], "diagnostic"):
                raise ValueError("saved evidence does not match this run and checkpoint")
        except (OSError, KeyError, ValueError) as error:
            points.append({"checkpoint": checkpoint, "update": update, "status": "invalid", "reason": str(error)})
            continue
        points.append(
            {
                key: point[key]
                for key in (
                    "checkpoint",
                    "update",
                    "policy_sha256",
                    "status",
                    "environment_steps",
                    "walking",
                    "expectations_met",
                    "groups",
                    "reward_error",
                    "replay_errors",
                )
            }
        )
        if with_feedback:
            points[-1]["reward_audit"] = point["reward_audit"]
            review = ppo_reviews(round_dir, "diagnostic") / plan["sha256"]
            points[-1]["report"] = str(review / f"{checkpoint}.json")
    scored = [point for point in points if point["status"] == "complete"]
    best = max(scored, key=lambda point: point["expectations_met"]["fraction"], default=None)
    reference = {
        key: value
        for key, value in training_input["reference"].items()
        if key not in ("reward_sha256", "startup_gate_sha256")
    }
    inheritance = actual.get("initialization")
    if inheritance is not None:
        inheritance = {
            key: inheritance.get(key)
            for key in (
                "mode",
                "parent_run_id",
                "checkpoint_id",
                "checkpoint_sha256",
                "reset_normalization",
                "components",
            )
        }
    environment = {
        key: value
        for key, value in training_input["environment"].items()
        if key not in ("seed", "rewards", "recorders")
    }
    events = environment.get("events", {})
    recorded_start = events.get("recorded_start")
    if recorded_start is not None and "track_heading" in recorded_start["params"]:
        # This flag caches the same reset orientation for reward programs that request it.
        params = {key: value for key, value in recorded_start["params"].items() if key != "track_heading"}
        environment["events"] = {**events, "recorded_start": {**recorded_start, "params": params}}
    configuration = {
        "task_id": actual["task_id"],
        "execution_fingerprint": training_input["execution_fingerprint"],
        "effective": {key: value for key, value in effective.items() if key not in ("seed", "environment_seed")},
        "agent": {key: value for key, value in training_input["agent"].items() if key != "seed"},
        "environment": environment,
        "recorders": {
            key: value
            for key, value in training_input["environment"]["recorders"].items()
            if key != "standup_reward_trace"
        },
        "actual_envs": actual.get("actual_envs"),
        "workers": actual.get("workers"),
        "reference": reference,
        "initialization": inheritance,
    }
    result = {
        "run_id": run_id,
        "directory": str(round_dir),
        "seed": effective["seed"],
        "reward_sha256": reward,
        "configuration_sha256": fingerprint(configuration),
        "training_status": actual["status"],
        "training_failure": actual.get("error"),
        "points": points,
        "best": best,
        "complete": (
            actual["status"] == "finished"
            and actual["completed_updates"] == effective["iterations"]
            and (actual.get("initialization") or {}).get("mode") != "resume"
            and len(scored) == len(planned) == 10
        ),
    }
    if with_feedback:
        result["reward"] = reward_config
        result["reward_input"] = (
            {"module": str(round_dir / reward_config["module"]), "parameters": reward_config["parameters"]}
            if reward_config.get("kind") == "python"
            else {"overrides": reward_config["parameters"]}
        )
        result["effective"] = effective
        result["reference"] = reference
        result["initialization"] = inheritance
    return result


def candidate_curve(round_dir, plan):
    try:
        curve = run_curve(round_dir, plan, with_feedback=True)
    except (OSError, KeyError, TypeError, ValueError) as error:
        return {"directory": str(round_dir), "complete": False, "evidence_error": str(error)}
    if curve["complete"]:
        try:
            _, curve["initial_policy_sha256"] = checkpoint_identity(round_dir, "update-000")
        except (OSError, KeyError, ValueError) as error:
            curve["complete"] = False
            curve["evidence_error"] = f"cannot verify update-000: {error}"
    return curve


def comparison_protocol(curve):
    return (
        curve["configuration_sha256"],
        curve["seed"],
        curve["effective"]["environment_seed"],
        curve["initial_policy_sha256"],
    )


def compare(rounds, plan, seed, *, incumbent=None):
    if len(rounds) < 2:
        raise ValueError("declare at least two candidate runs for reward search")
    directories = [path.resolve() for path in rounds]
    if len(set(directories)) != len(directories):
        raise ValueError("each candidate must refer to a distinct run directory")
    candidates = [candidate_curve(path, plan) for path in directories]
    for curve in candidates:
        if "seed" in curve and curve["seed"] != seed:
            raise ValueError(f"{curve['run_id']} used seed {curve['seed']}, expected {seed}")
    for field in ("run_id", "reward_sha256"):
        identities = [curve[field] for curve in candidates if field in curve]
        if len(set(identities)) != len(identities):
            raise ValueError("each candidate must have a distinct run ID and reward")
    eligible = [curve for curve in candidates if curve["complete"]]
    protocols = {comparison_protocol(curve) for curve in eligible}
    if len(protocols) > 1:
        raise ValueError("candidate runs must use the same training configuration and initial policy")

    def score(curve):
        return curve["best"]["expectations_met"]["fraction"]

    ranked = sorted(eligible, key=score, reverse=True)
    leading_score = score(ranked[0]) if ranked else None
    leaders = [curve["reward_sha256"] for curve in ranked if score(curve) == leading_score]
    reference = candidate_curve(incumbent.resolve(), plan) if incumbent is not None else None
    comparable = bool(reference and reference["complete"] and comparison_protocol(reference) in protocols)
    incumbent_score = score(reference) if comparable else None
    improvement = leading_score - incumbent_score if leading_score is not None and incumbent_score is not None else None
    return {
        "event": "eureka_reward_comparison",
        "plan_sha256": plan["sha256"],
        "seed": seed,
        "metric": "expectations_met.fraction",
        "ranked_reward_sha256": [curve["reward_sha256"] for curve in ranked],
        "leading_reward_sha256": leaders,
        "leading_score": leading_score,
        "incumbent": reference,
        "incumbent_comparable": comparable,
        "incumbent_score": incumbent_score,
        "score_delta_vs_incumbent": improvement,
        "candidates": candidates,
    }


def summarize(rounds, plan, seeds):
    if len(seeds) not in (1, 5) or len(set(seeds)) != len(seeds):
        raise ValueError("declare one screening seed or five distinct replication seeds")
    by_seed = {}
    seen_runs = set()
    for round_dir in rounds:
        curve = run_curve(round_dir, plan)
        seed = curve["seed"]
        if seed not in seeds or seed in by_seed or curve["run_id"] in seen_runs:
            raise ValueError("each declared seed must refer to one independent run")
        by_seed[seed] = curve
        seen_runs.add(curve["run_id"])
    curves = list(by_seed.values())
    reward_hashes = {curve["reward_sha256"] for curve in curves}
    config_hashes = {curve["configuration_sha256"] for curve in curves}
    if len(reward_hashes) > 1 or len(config_hashes) > 1:
        raise ValueError("all runs must use the same reward, training configuration and initialization")
    missing = [seed for seed in seeds if seed not in by_seed]
    incomplete = [seed for seed in seeds if seed in by_seed and not by_seed[seed]["complete"]]
    complete = not missing and not incomplete
    return {
        "event": "eureka_ppo_summary",
        "plan_sha256": plan["sha256"],
        "reward_sha256": next(iter(reward_hashes), None),
        "configuration_sha256": next(iter(config_hashes), None),
        "seeds": seeds,
        "missing_seeds": missing,
        "incomplete_seeds": incomplete,
        "complete": complete,
        "mean_peak_score": mean(by_seed[seed]["best"]["expectations_met"]["fraction"] for seed in seeds)
        if complete
        else None,
        "runs": [by_seed[seed] for seed in seeds if seed in by_seed],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    query = operations.add_parser("query", help="print one JSON line per saved checkpoint result")
    query.add_argument("--run", type=Path, required=True)
    query.add_argument("--plan", type=Path)
    query.add_argument("--checkpoint")
    query.add_argument("--seed", type=int)
    query.add_argument("--reward-sha256")
    query.add_argument("--stage", choices=("diagnostic", "acceptance"), default="diagnostic")
    report = operations.add_parser("summarize", help="compare the best of ten fixed checkpoints per seed")
    report.add_argument("--run", type=Path, action="append", required=True)
    report.add_argument("--plan", type=Path, required=True)
    report.add_argument("--seeds", type=int, nargs="+", required=True)
    batch = operations.add_parser("compare", help="compare a batch of Eureka reward candidates and their feedback")
    batch.add_argument("--run", type=Path, action="append", required=True)
    batch.add_argument("--plan", type=Path, required=True)
    batch.add_argument("--seed", type=int, required=True)
    batch.add_argument("--incumbent", type=Path, help="a scored run of the historical best reward")
    args = parser.parse_args()
    try:
        if args.operation == "query":
            plan = verify_plan(args.plan.resolve()) if args.plan else None
            for point in checkpoint_reports(args.run, plan, args.stage):
                if (
                    (args.checkpoint is None or point["checkpoint"] == args.checkpoint)
                    and (args.seed is None or point["seed"] == args.seed)
                    and (args.reward_sha256 is None or point["reward"]["sha256"] == args.reward_sha256)
                ):
                    print(json.dumps(point, ensure_ascii=False, allow_nan=False))
            return 0
        plan = verify_plan(args.plan.resolve())
        if args.operation == "compare":
            result = compare(args.run, plan, args.seed, incumbent=args.incumbent)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
            return int(not result["ranked_reward_sha256"])
        result = summarize(args.run, plan, args.seeds)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return int(not result["complete"])
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
