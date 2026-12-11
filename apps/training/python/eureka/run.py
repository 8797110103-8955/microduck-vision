"""Bind registered XL330 starts to Eureka and schedule its review checkpoints."""

import json
import math
import subprocess
from pathlib import Path

from eureka.standup_program import select_reward
from training.runtime import write_snapshot

from .startup_actor import StartupActor
from .source import DEFAULT_SOURCE, prepare_source
from .task import TASK_ID, add_options, environment, source_spec_factory
from .validation.round_gate import SNAPSHOT_NAME, load_for_attempt, save as save_gate, verify_attempt_cases


def target_environment(model):
    return environment(model) if model != "xl330" else None


def validate_options(args):
    if args.domain_randomization == "on" or args.operation == "evaluate-teacher":
        raise ValueError("recorded stand-up requires domain randomization off")
    if args.eureka_source is not None and args.run_dir is None:
        raise ValueError("--eureka-source requires --run-dir")
    if args.startup_forward_m_s is not None and (not math.isfinite(args.startup_forward_m_s)
            or args.startup_forward_m_s <= 0):
        raise ValueError("startup forward command must be finite and positive")
    if args.startup_warm_start is not None and (args.startup_forward_m_s is None or args.initialization is not None):
        raise ValueError("startup warm start requires a forward command and no parent checkpoint")
    if args.gait_clock_period_steps is not None and (
        args.startup_forward_m_s is None or args.initialization is not None or args.gait_clock_period_steps < 2
    ):
        raise ValueError("a gait clock requires a forward startup run without a parent checkpoint")
    if args.startup_initialization_only and args.startup_warm_start is None:
        raise ValueError("initialization-only requires a startup warm start")
    return False


def bind(args, cfg, description, context):
    if not 0 <= args.standup_trace_envs <= cfg.env.scene.num_envs:
        raise ValueError("stand-up trace environment count is out of bounds")
    reward = select_reward(args.standup_reward, cfg.env.sim.mujoco.timestep * cfg.env.decimation,
                           startup_forward_m_s=args.startup_forward_m_s)
    if args.startup_forward_m_s is not None:
        configure_startup(cfg.env, args.startup_forward_m_s)
    teacher = None
    if args.startup_warm_start is not None:
        teacher = StartupActor(args.startup_warm_start, description, args.gait_clock_period_steps)
        teacher.configure(cfg.agent)
    gate = load_for_attempt(args.round_gate, args.startup_forward_m_s) if args.round_gate is not None else None
    cfg.agent.save_interval = min(50, cfg.agent.save_interval)
    starts, source = args.recorded_starts, None
    if starts is None and context.run_dir is not None:
        from .standup import joint_limits

        limits = {} if description["requires_backlash"] else joint_limits(
            cfg.env.scene.entities["robot"].spec_fn(), description["robot_joints"])
        starts, source = prepare_source(context, args.eureka_source or DEFAULT_SOURCE, limits)
    return RecordedStarts(args, cfg.agent.max_iterations, reward, teacher, gate, starts, source)


def configure_startup(env, forward):
    twist = env.commands["twist"]
    twist.ranges.lin_vel_x = (forward, forward)
    env.terminations.pop("fallen", None)


def policy_metadata(reward_configuration):
    forward = reward_configuration.get("startup_forward_m_s")
    if forward is None:
        return {}
    if not math.isfinite(forward) or forward <= 0:
        raise ValueError("startup forward command must be finite and positive")
    return {"microduck_default_twist": json.dumps([forward, 0.0, 0.0], allow_nan=False)}


def review_updates(iterations):
    if iterations >= 10 and iterations % 10 == 0:
        interval = iterations // 10
        return tuple(range(interval, iterations + 1, interval))
    return (iterations,)


def score(context, checkpoints):
    from training.scoring import read_json
    from .validation import startup_review, standup_review
    from .validation.round_gate import checkpoint_identity

    run = context.run_dir
    case_file = run / "score-cases.json"
    if not checkpoints or not context.can_replay or not case_file.is_file():
        return {"status": "pending", "reason": "Checkpoints, preview cases and native replay context are required"}
    cases = read_json(case_file)
    if not cases:
        return {"status": "pending", "reason": "The provider supplied no preview cases"}
    run_id = read_json(run / "round.json")["runId"]
    result = read_json(run / "run-result.json")
    planned = result.get("checkpoint_updates", ())
    selected = [item for item in checkpoints if item["iteration"] in planned] or checkpoints[-1:]
    fingerprint = read_json(run / "round-input.json")["execution_fingerprint"]
    forward = result["requested"].get("startup_forward_m_s")
    startup = None
    if forward is not None:
        startup = run / "score-startup.json"
        write_snapshot(startup, {"afterStep": 0, "rampSteps": 1, "forwardMS": forward})
    points = []
    for checkpoint in selected:
        checkpoint_id = checkpoint["id"]
        _, policy = checkpoint_identity(run, checkpoint_id)
        results = []
        for case in cases:
            try:
                replay = context.replay(run_id, checkpoint_id, steps=250, start=case["id"], startup=startup)
                metrics = (startup_review.score_checkpoint(Path(replay["logPath"]), run_id=run_id,
                           checkpoint=checkpoint_id, policy=policy, fingerprint=fingerprint) if startup
                           else standup_review.score(replay, case["group"], policy, case["id"], fingerprint))
                results.append({**case, **metrics})
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
                message = error.stderr.strip() if isinstance(error, subprocess.CalledProcessError) and error.stderr else str(error)
                results.append({**case, "pass": False, "error": message})
        points.append({"checkpoint": checkpoint_id, "passed": sum(row["pass"] for row in results),
                       "total": len(results), "cases": results})
        write_snapshot(run / "scores.json", {"task_id": TASK_ID, "status": "scoring", "points": points})
    return {"status": "partial" if any("error" in row for point in points for row in point["cases"])
            else "scored", "points": points}


class RecordedStarts:
    def __init__(self, args, iterations, reward, teacher, gate, starts, source):
        self.args = args
        self.reward = reward
        self.teacher = teacher
        self.gate = gate
        self.starts = starts
        self.source = source
        self.checkpoint_updates = () if args.startup_initialization_only else review_updates(iterations)

    @property
    def recording_models(self):
        return self.source["recording_models"] if self.source else {}

    def describe_inputs(self):
        return {
            "reward": self.reward.configuration,
            "startup_actor": self.teacher.reference if self.teacher is not None else None,
            "round_gate": self.gate,
            "source_provider": self.source,
            "checkpoint_updates": self.checkpoint_updates,
            **({"gait_clock_period_steps": self.args.gait_clock_period_steps}
               if self.args.gait_clock_period_steps is not None else {}),
        }

    def effective_parameters(self):
        return {"checkpoint_updates": list(self.checkpoint_updates)}

    def onnx_metadata(self):
        metadata = policy_metadata(self.reward.configuration)
        if self.args.gait_clock_period_steps is not None:
            metadata["microduck_gait_clock_steps"] = str(self.args.gait_clock_period_steps)
        return metadata

    def round_reference(self, cfg, profile, run_dir):
        from eureka.standup import install_starts

        if self.args.gait_clock_period_steps is not None:
            from .gait_clock import configure_gait_clock

            configure_gait_clock(cfg.env, self.args.gait_clock_period_steps)
        if self.gate is not None:
            verify_attempt_cases(run_dir, self.gate["plan"])
            save_gate(run_dir / SNAPSHOT_NAME, self.gate)
        reference = install_starts(cfg, self.starts, run_dir,
                                   self.reward, self.args.standup_trace_envs)
        if self.teacher is not None:
            self.teacher.snapshot(run_dir)
            reference["startup_actor"] = self.teacher.reference
        if self.gate is not None:
            reference["startup_gate_sha256"] = self.gate["plan"]["sha256"]
        return reference

    def learn(self, runner, train, run_dir, *, from_parent):
        if self.teacher is not None:
            self.teacher.initialize(runner, run_dir)
        if runner.logger.log_dir is None or runner.logger.disable_logs:
            if self.args.startup_initialization_only:
                raise ValueError("startup initialization export requires checkpoint logging")
            return train()

        start = runner.current_learning_iteration
        log = runner.logger.log

        def review_log(*args, **stats):
            log(*args, **stats)
            completed = stats["it"] - start + 1
            if completed in self.checkpoint_updates:
                runner.save(str(run_dir / f"update-{completed:03}.pt"), {"round_updates": completed})

        runner.save(str(run_dir / "update-000.pt"), {"round_updates": 0})
        if self.args.startup_initialization_only:
            review = run_dir / "reviews"
            review.mkdir(exist_ok=True)
            write_snapshot(review / "stopped.json", {"reason": "startup_actor_preflight", "checkpoint": "update-000"})
            return
        runner.logger.log = review_log
        try:
            return train()
        finally:
            runner.logger.log = log

    def final_onnx(self, run_dir):
        return run_dir / "checkpoints" / f"update-{self.checkpoint_updates[-1]:03}" / "policy.onnx"
