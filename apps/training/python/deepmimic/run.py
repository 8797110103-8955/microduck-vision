"""Prepare and bind a recording reference for a DeepMimic run."""

import json
from pathlib import Path

from .motion import ReferenceMotion
from .recipe import resolved_recipe
from .reset import validate_history
from .schema import METHOD
from .task import add_options as add_options  # noqa: PLC0414 - training adapter export
from .task import make_env_cfg

ALGORITHM = "deepmimic.masked_ppo:MaskedPPO"


def target_environment(model):
    return make_env_cfg(model) if model != "xl330" else None


def validate_options(args):
    raw = any(source is not None for source in (args.deepmimic_clip, args.deepmimic_clip_id, args.deepmimic_recording))
    if args.operation == "evaluate-teacher" or (not raw and args.deepmimic_bundle is None):
        raise ValueError("DeepMimic training requires a recording, a clip or a prepared bundle")
    if raw and args.run_dir is None:
        raise ValueError("A recording or clip requires --run-dir to prepare the training reference")
    if args.deepmimic_playback is not None and not raw:
        raise ValueError("--deepmimic-playback requires a recording or clip")


def bind(args, cfg, description, context):
    validate_config(cfg)
    bundle = context.resolve(args.deepmimic_bundle) if args.deepmimic_bundle is not None else None
    source = next(
        (
            value
            for value in (args.deepmimic_recording, args.deepmimic_clip_id, args.deepmimic_clip)
            if value is not None
        ),
        None,
    )
    if source is not None:
        from .convert import prepare_clip_reference, prepare_recording_reference

        playback = args.deepmimic_playback or "finite"
        try:
            if args.deepmimic_recording is not None:
                bundle = prepare_recording_reference(context, args.deepmimic_recording, playback)
            else:
                clip = (
                    context.clip_directory(args.deepmimic_clip_id)
                    if args.deepmimic_clip_id is not None
                    else context.resolve(args.deepmimic_clip)
                )
                bundle = prepare_clip_reference(clip, context.run_dir, playback)
        except (KeyError, TypeError, OSError, ValueError) as error:
            raise ValueError(f"Cannot prepare DeepMimic reference from {source}: {error}") from error
    return TrainingBinding(
        cfg,
        bundle,
        description,
        target_model=context.target_model,
        expected_hash=args.deepmimic_manifest_sha256,
        plan=(context.resolve(args.deepmimic_plan) if args.deepmimic_plan is not None else args.deepmimic_inline_plan),
    )


def run_metadata(args, cfg, binding):
    manifest = binding.motion.manifest
    recording_id = manifest["source"]["recording_id"]
    bundle_id = recording_id if args.deepmimic_recording is not None else manifest["bundle_id"]
    source = f"recording:{recording_id}" if bundle_id == recording_id else f"recording-clip:{bundle_id}"
    return {
        "recipe": METHOD,
        "teacherMotionProvenance": source,
        "deepmimic": {
            "trainingMethod": METHOD,
            "bundleId": bundle_id,
            "sourceRecordingId": recording_id,
            "seed": cfg.agent.seed,
            "numEnvs": cfg.env.scene.num_envs,
            "iterations": cfg.agent.max_iterations,
            "metadataFile": "training-metadata.json",
        },
    }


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
    return {
        "status": "scored",
        "checkpoint": checkpoint,
        "replay": replay["logPath"],
        "metrics": compare(Path(metadata["bundle_directory"]), Path(replay["logPath"]), max_frames=steps),
    }


def validate_config(cfg):
    from mjlab.rl import RslRlPpoAlgorithmCfg

    if (
        type(cfg.agent.algorithm) is not RslRlPpoAlgorithmCfg
        or cfg.agent.algorithm.class_name != "PPO"
        or cfg.agent.resume
        or cfg.wandb_run_path is not None
    ):
        raise ValueError("DeepMimic requires randomly initialized actor/critic and plain PPO without checkpoint BC")
    if cfg.env.sim.mujoco.timestep != 0.005 or cfg.env.decimation != 4:
        raise ValueError("DeepMimic requires 5 ms physics and 20 ms control")
    if cfg.agent.seed < 0:
        raise ValueError("DeepMimic seed must be nonnegative")
    twist = cfg.env.commands["twist"]
    if (
        twist.ranges.lin_vel_x != (0.15, 0.15)
        or twist.ranges.lin_vel_y != (0.0, 0.0)
        or twist.ranges.ang_vel_z != (0.0, 0.0)
        or twist.heading_command
        or any(
            getattr(twist, name) != 0
            for name in (
                "rel_standing_envs",
                "rel_heading_envs",
                "rel_turn_in_place_envs",
                "rel_world_envs",
                "rel_forward_envs",
                "init_velocity_prob",
            )
        )
    ):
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
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "uv_no_sync": os.environ.get("UV_NO_SYNC") == "1",
    }
    (run_dir / "deepmimic-recipe.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


class TrainingBinding:
    def __init__(self, cfg, bundle, description, *, target_model="xl330", expected_hash=None, plan=None):
        from training.runtime import describe_value

        self.motion = ReferenceMotion(bundle)
        manifest = self.motion.manifest
        if expected_hash is not None and expected_hash != self.motion.manifest_sha256:
            raise ValueError("DeepMimic bundle manifest changed after selection")
        body = manifest["body"]
        if (
            manifest["timing"]["control_s"] != description["periods"]["control_s"]
            or manifest["timing"]["physics_s"] != description["periods"]["physics_s"]
            or manifest["joint_names"] != [joint for joint in description["robot_joints"] if joint is not None]
        ):
            raise ValueError("DeepMimic reference timing or joint order does not match the task")
        self.remap_actions = body["model_kind"] != target_model or body["robot_sha256"] != description["robot_sha256"]
        self.recording_models = {manifest["source"]["recording_id"]: [body["model_kind"]]}
        self.recipe = resolved_recipe(cfg)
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
            "training_method": METHOD,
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
                **self.recipe["walking_plan"],
                "hold_reviews": self.walking.hold_reviews,
                "plan_sha256": self.walking.sha256,
            }

    def describe_inputs(self):
        return self.snapshot

    def effective_parameters(self):
        return {"algorithm": ALGORITHM, "save_interval": self.save_interval}

    def round_reference(self, cfg, profile, run_dir):
        cfg.agent.save_interval = self.save_interval
        return {
            "method": METHOD,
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
        install_reference(
            cfg,
            self.snapshot["bundle_directory"],
            run_dir,
            recipe=self.recipe,
            expected_hash=self.motion.manifest_sha256,
            remap_actions=self.remap_actions,
        )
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
            json.dumps(metadata, indent=2, allow_nan=False),
            encoding="utf-8",
        )
