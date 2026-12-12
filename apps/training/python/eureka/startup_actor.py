"""Initialize startup training from a walking actor with the same deployment layout."""

import json
import math

from eureka.standup_program import digest
from training.actor_transfer import transfer_onnx_actor
from training.runtime import verify_snapshot, write_snapshot

SEED_ONNX = "startup-actor.onnx"


class StartupActor:
    def __init__(self, plan, description, gait_clock_period_steps=None):
        import onnx

        request = json.loads(plan.read_bytes())
        if not isinstance(request, dict) or set(request) != {"onnx", "learningRate", "explorationStd"}:
            raise ValueError("startup warm start requires onnx, learningRate and explorationStd")
        self.source = (plan.parent / request["onnx"]).read_bytes()
        self.learning_rate = float(request["learningRate"])
        self.exploration_std = float(request["explorationStd"])
        if not (0 < self.learning_rate <= 0.001 and 0 < self.exploration_std <= 1):
            raise ValueError("invalid startup warm-start learning rate or exploration")
        metadata = {prop.key: prop.value for prop in onnx.load_model_from_string(self.source).metadata_props}
        layout = description["policy_layout"]
        (action,) = layout["actions"]
        home_by_joint = dict(zip(description["joint_order"], description["home_pose_rad"], strict=True))
        home = [home_by_joint[joint] for joint in action["joints"]]
        teacher_home = [float(value) for value in metadata["default_joint_pos"].split(",")]
        if (
            metadata["joint_names"].split(",") != action["joints"]
            or metadata["observation_names"].split(",") != [term["name"] for term in layout["observations"]]
            or metadata["command_names"].split(",") != ["twist", "head_pose", "body_pose"]
            or not math.isclose(float(metadata["action_scale"]), action["configuration"]["scale"])
            or len(teacher_home) != len(home)
            or any(not math.isclose(a, b, abs_tol=5.1e-4) for a, b in zip(teacher_home, home, strict=True))
        ):
            raise ValueError("startup teacher does not match the Eureka observation and action contract")
        self.reference = {
            "onnx_sha256": digest(self.source),
            "learning_rate": self.learning_rate,
            "exploration_std": self.exploration_std,
        }
        self.clocked = gait_clock_period_steps is not None

    def configure(self, agent):
        agent.actor.distribution_cfg = {
            **agent.actor.distribution_cfg,
            "init_std": self.exploration_std,
            "std_type": "log",
        }
        agent.algorithm.learning_rate = self.learning_rate
        agent.algorithm.schedule = "fixed"
        agent.algorithm.entropy_coef = 0.001

    def snapshot(self, run_dir):
        run_dir.mkdir(parents=True, exist_ok=True)
        artifact, source = run_dir / "startup-warm-start.json", run_dir / SEED_ONNX
        if artifact.exists():
            verify_snapshot(artifact, self.reference)
            if digest(source.read_bytes()) != self.reference["onnx_sha256"]:
                raise ValueError("startup teacher changed between describe and run")
        else:
            source.write_bytes(self.source)
            write_snapshot(artifact, self.reference)

    def initialize(self, runner, run_dir):
        observations = runner.env.get_observations()["actor"].detach().cpu().numpy()
        source = self.source
        if self.clocked:
            from eureka.gait_clock import clock_neutral_teacher

            source = clock_neutral_teacher(source)
        expected, error = transfer_onnx_actor(runner.alg.actor, source, observations)
        write_snapshot(
            run_dir / "startup-actor-transfer.json",
            {
                **self.reference,
                "validated_observations": len(expected),
                "transfer_max_action_error": error,
                "actor": "loaded",
                "actor_normalization": "frozen",
                "critic": "fresh",
                "optimizer": "fresh",
            },
        )
