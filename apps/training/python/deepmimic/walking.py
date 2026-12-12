"""Teacher-initialized DeepMimic for preserving and improving forward motion."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path


class WalkingPlan:
    def __init__(self, source, motion):
        self.inline_source = source.encode("utf-8") if isinstance(source, str) else None
        data = self.inline_source if self.inline_source is not None else source.read_bytes()
        document = json.loads(data)
        self.sha256 = hashlib.sha256(data).hexdigest()
        teacher = Path(document["teacher_onnx"])
        if self.inline_source is None:
            teacher = source.parent / teacher
        elif not teacher.is_absolute():
            raise ValueError("an inline DeepMimic walking plan requires an absolute teacher ONNX path")
        self.teacher = teacher.read_bytes()
        self.teacher_sha256 = hashlib.sha256(self.teacher).hexdigest()
        if self.teacher_sha256 != motion.manifest["source"]["onnx_sha256"]:
            raise ValueError("initializing ONNX must be the teacher recorded in the action bundle")
        self.learning_rate = float(document.get("learning_rate", 1e-5))
        self.exploration_std = float(document.get("exploration_std", 0.08))
        self.forward_weight = float(document.get("forward_weight", 0.8))
        self.hold_reviews = document.get("hold_reviews", False)
        if not (
            0 < self.learning_rate <= 0.001
            and 0 < self.exploration_std <= 1
            and 0 < self.forward_weight <= 5
            and isinstance(self.hold_reviews, bool)
        ):
            raise ValueError("invalid DeepMimic walking plan")
        self.observations = motion.arrays["teacher_observation"].numpy()
        self.actions = motion.arrays["teacher_action"].numpy()

    def configure(self, cfg, binding):
        # Apply the same plan before capturing both the describe and run snapshots.
        binding.recipe = deepcopy(binding.recipe)
        binding.recipe["walking_plan"] = {
            "teacher_onnx_sha256": self.teacher_sha256,
            "learning_rate": self.learning_rate,
            "exploration_std": self.exploration_std,
            "forward_weight": self.forward_weight,
        }
        binding.recipe["reference"]["forward_velocity"] = {
            "weight": self.forward_weight,
            "scale": 0.14,
            "unit": "m/s",
        }
        cfg.env.rewards["track_linear_velocity"].weight = self.forward_weight
        cfg.agent.actor.distribution_cfg = {
            **cfg.agent.actor.distribution_cfg,
            "init_std": self.exploration_std,
            "std_type": "log",
        }
        cfg.agent.algorithm.learning_rate = self.learning_rate
        cfg.agent.algorithm.schedule = "fixed"
        cfg.agent.algorithm.entropy_coef = 0.001

    def initialize(self, actor, *, from_teacher):
        normalizer = actor.obs_normalizer
        # The input scaling was learned by the recorded teacher. Keep it fixed
        # through PPO even as the reference-state reset mixture changes.
        normalizer.until = 0
        if not from_teacher:
            return None
        import numpy as np

        from training.actor_transfer import transfer_onnx_actor

        expected, transfer_error = transfer_onnx_actor(actor, self.teacher, self.observations)
        if not np.allclose(expected, self.actions, atol=1e-4, rtol=1e-4):
            raise ValueError("teacher ONNX does not reproduce actions from the recorded observations")
        return {
            "teacher_sha256": self.teacher_sha256,
            "validated_observations": len(expected),
            "transfer_max_action_error": transfer_error,
            "recording_max_action_error": float(np.max(np.abs(expected - self.actions))),
        }

    def learn(self, runner, train, run_dir, iterations, *, from_teacher):
        from .review import Reviews, StopAtReview, write_json

        reviews = Reviews(run_dir, self.hold_reviews, iterations)
        transfer = self.initialize(runner.alg.actor, from_teacher=from_teacher)
        if transfer is not None:
            write_json(reviews.directory / "teacher-transfer.json", transfer)
        reviews.attach(runner)
        try:
            if transfer is not None:
                reviews.checkpoint(runner, 0, 0, "teacher_initialization")
            return train()
        except StopAtReview:
            if runner.logger.writer is not None:
                runner.logger.stop_logging_writer()
