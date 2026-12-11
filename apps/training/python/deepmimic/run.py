"""Prepare and bind a recording reference for a DeepMimic run."""

import json
from pathlib import Path

from .motion import ReferenceMotion
from .recipe import resolved_recipe
from .reset import validate_history
from .task import add_options

ALGORITHM = "deepmimic.masked_ppo:MaskedPPO"


def validate_options(args):
    raw = args.deepmimic_clip is not None or args.deepmimic_recording is not None
    if args.operation == "evaluate-teacher" or (not raw and args.deepmimic_bundle is None):
        raise ValueError("DeepMimic training requires a recording, a clip or a prepared bundle")
    if raw and args.run_dir is None:
        raise ValueError("A recording or clip requires --run-dir to prepare the training reference")
    if args.deepmimic_playback is not None and not raw:
        raise ValueError("--deepmimic-playback requires a recording or clip")
    if args.deepmimic_baseline and (args.deepmimic_plan is not None or args.deepmimic_inline_plan is not None):
        raise ValueError("a walking plan requires a DeepMimic imitation run")
    if args.domain_randomization == "on":
        raise ValueError("the first DeepMimic recipe requires domain randomization off")
    return False


def bind(args, cfg, description, context):
    validate_config(cfg)
    bundle = args.deepmimic_bundle
    if args.deepmimic_clip is not None or args.deepmimic_recording is not None:
        from .convert import prepare_clip_reference, prepare_recording_reference

        playback = args.deepmimic_playback or "finite"
        try:
            if args.deepmimic_recording is not None:
                bundle = prepare_recording_reference(context, args.deepmimic_recording, playback)
            else:
                bundle = prepare_clip_reference(context.resolve(args.deepmimic_clip), context.run_dir, playback)
        except (KeyError, TypeError, OSError, ValueError) as error:
            selected = args.deepmimic_recording or args.deepmimic_clip
            raise ValueError(f"Cannot prepare DeepMimic reference from {selected}: {error}") from error
    return TrainingBinding(cfg, bundle, description,
                           expected_hash=args.deepmimic_manifest_sha256,
                           baseline=args.deepmimic_baseline,
                           plan=args.deepmimic_plan if args.deepmimic_plan is not None else args.deepmimic_inline_plan)


def score(context, checkpoints):
    from training.scoring import read_json

    if not checkpoints or not context.can_replay:
        return {"status": "pending", "reason": "A checkpoint and native replay context are required"}
    from .compare import compare

    run = context.run_dir
    metadata = read_json(run / "training-metadata.json")
    frames = metadata["bundle_manifest"]["clip"]["frames"]
    run_id = read_json(run / "round.json")["runId"]
    checkpoint = checkpoints[-1]["id"]
    steps = min(frames, 1500)
    replay = context.replay(run_id, checkpoint, steps=steps)
    return {"status": "scored", "checkpoint": checkpoint, "replay": replay["logPath"],
            "metrics": compare(Path(metadata["bundle_directory"]), Path(replay["logPath"]), max_frames=steps)}


def validate_config(cfg):
    from mjlab.rl import RslRlPpoAlgorithmCfg

    if (type(cfg.agent.algorithm) is not RslRlPpoAlgorithmCfg or cfg.agent.algorithm.class_name != "PPO"
            or cfg.agent.resume or cfg.wandb_run_path is not None):
        raise ValueError("DeepMimic requires randomly initialized actor/critic and plain PPO without checkpoint BC")
    if cfg.env.sim.mujoco.timestep != 0.005 or cfg.env.decimation != 4:
        raise ValueError("DeepMimic requires 5 ms physics and 20 ms control")
    if cfg.agent.seed < 0:
        raise ValueError("DeepMimic seed must be nonnegative")
    twist = cfg.env.commands["twist"]
    if (twist.ranges.lin_vel_x != (0.15, 0.15) or twist.ranges.lin_vel_y != (0.0, 0.0)
            or twist.ranges.ang_vel_z != (0.0, 0.0) or twist.heading_command
            or any(getattr(twist, name) != 0 for name in (
                "rel_standing_envs", "rel_heading_envs", "rel_turn_in_place_envs",
                "rel_world_envs", "rel_forward_envs", "init_velocity_prob"))):
        raise ValueError("DeepMimic requires a constant body-frame [0.15, 0, 0] twist")


def write_recipe(cfg, profile, run_dir):
    import os
    import torch

    reference = cfg.env.events.get("initialize_reference")
    result = resolved_recipe(cfg, reference.params["recipe"] if reference is not None else None)
    initialization = run_dir / "initialization.json"
    if initialization.is_file():
        parent = json.loads(initialization.read_bytes())
        result["initialization"] = parent["mode"]
        result["expected_parent_checkpoint_sha256"] = parent.get("checkpoint_sha256")
    elif "walking_plan" in result:
        result["initialization"] = "teacher_actor_random_critic"
    result["target_execution_fingerprint"] = profile.execution["execution_fingerprint"]
    result["target_model_kind"] = profile.model_kind
    result["runtime"] = {
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "uv_no_sync": os.environ.get("UV_NO_SYNC") == "1",
    }
    (run_dir / "deepmimic-recipe.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


class TrainingBinding:
    def __init__(self, cfg, bundle, description, *, expected_hash=None, baseline=False, plan=None):
        from training.runtime import describe_value

        if baseline and plan is not None:
            raise ValueError("a walking plan requires a DeepMimic imitation run")
        self.motion = ReferenceMotion(bundle)
        manifest = self.motion.manifest
        if expected_hash is not None and expected_hash != self.motion.manifest_sha256:
            raise ValueError("DeepMimic bundle manifest changed after selection")
        body = manifest["body"]
        if (body["model_kind"] != "xl330" or body["robot_xml"] != description["robot_xml"]
                or body["robot_sha256"] != description["robot_sha256"]
                or not description["requires_backlash"]
                or manifest["timing"]["control_s"] != description["periods"]["control_s"]
                or manifest["timing"]["physics_s"] != description["periods"]["physics_s"]
                or manifest["joint_names"] != [joint for joint in description["robot_joints"] if joint is not None]):
            raise ValueError("DeepMimic bundle body, periods or joint order does not match the task")
        self.recipe = resolved_recipe(cfg)
        self.method = "ppo-baseline" if baseline else "deepmimic"
        if baseline:
            for options in self.recipe["reference"].values():
                options["weight"] = 0.0
            self.recipe["reset"]["reference_probability"] = 0.0
        actuator = cfg.env.scene.entities["robot"].articulation.actuators[0]
        validate_history(self.motion, actuator.delay_max_lag, cfg.env.decimation, self.recipe)
        self.walking = None
        if plan is not None:
            from .walking import WalkingPlan

            self.walking = WalkingPlan(plan, self.motion)
            self.walking.configure(cfg, self)
        self.iterations = cfg.agent.max_iterations
        self.save_interval = min(50, cfg.agent.save_interval)
        self.snapshot = {
            "training_method": self.method,
            "bundle_directory": str(Path(bundle).resolve()),
            "bundle_manifest_sha256": self.motion.manifest_sha256,
            "clip_sha256": manifest["clip"]["sha256"],
            "bundle_manifest": manifest,
            "task": description,
            "recipe": self.recipe,
            "agent": describe_value(cfg.agent),
        }
        if self.walking is not None:
            self.snapshot["walking_plan"] = {
                **self.recipe["walking_plan"], "hold_reviews": self.walking.hold_reviews,
                "plan_sha256": self.walking.sha256,
            }

    def describe_inputs(self):
        return self.snapshot

    def effective_parameters(self):
        return {"algorithm": ALGORITHM, "save_interval": self.save_interval}

    def round_reference(self, cfg, profile, run_dir):
        body = self.motion.manifest["body"]
        if (profile.model_kind != "xl330" or any(
            body[key] != profile.execution["body"][key] for key in ("id", "version", "source_hash")
        )):
            raise ValueError("DeepMimic source and target body identities differ")
        cfg.agent.save_interval = self.save_interval
        return {
            "method": self.method,
            "manifest_sha256": self.motion.manifest_sha256,
            "recipe": {key: value for key, value in self.recipe.items() if key != "iterations"},
        }

    def learn(self, runner, train, run_dir, *, from_parent):
        if self.walking is None:
            return train()
        return self.walking.learn(runner, train, run_dir, self.iterations, from_teacher=not from_parent)

    def install(self, cfg, profile, run_dir):
        from training.runtime import describe_value
        from .state import install_reference

        cfg.agent.algorithm.class_name = ALGORITHM
        if self.walking is not None and self.walking.inline_source is not None:
            (run_dir / "walking-plan.json").write_bytes(self.walking.inline_source)
        install_reference(cfg, self.snapshot["bundle_directory"], run_dir, recipe=self.recipe,
                          expected_hash=self.motion.manifest_sha256)
        write_recipe(cfg, profile, run_dir)
        metadata = {
            **self.snapshot,
            "recipe": json.loads((run_dir / "deepmimic-recipe.json").read_bytes()),
            "target_execution_fingerprint": profile.execution["execution_fingerprint"],
            "target_execution_profile": profile.execution,
            "target_backend": profile.backend,
            "agent": describe_value(cfg.agent),
        }
        (run_dir / "training-metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8",
        )
