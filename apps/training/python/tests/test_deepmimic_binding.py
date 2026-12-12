import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from deepmimic.schema import METHOD, SCHEMA_VERSION, UNITS, array_shapes

JOINTS = [
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "mouth",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
]


def make_bundle(path, description, *, frames=12):
    arrays = {name: np.zeros(shape) for name, shape in array_shapes(frames, True).items()}
    arrays["time_s"][:] = np.arange(frames) * 0.02
    arrays["root_pos"][:, 2] = 0.125
    arrays["root_quat_wxyz"][:, 0] = 1
    np.savez(path / "motion.npz", allow_pickle=False, **arrays)
    teacher = b"teacher bytes"
    (path / "teacher.onnx").write_bytes(teacher)
    identity = {"id": "official", "version": 1, "source_hash": "test"}
    robot = {key: description[key] for key in ("robot_xml", "robot_sha256")}
    profile = {
        "joint_order": JOINTS,
        "format_version": 1,
        "execution_kind": "simulation",
        "model_kind": "xl330",
        "body": identity,
        "periods": description["periods"],
        "execution_fingerprint": "a" * 64,
        "simulation": {
            "scenario": robot,
            "motor": {},
            "nominal_motor": {},
            "response": {"encoder_through_backlash": True},
            "source_assets": [{"path": robot["robot_xml"], "sha256": robot["robot_sha256"]}],
        },
    }
    manifest = {
        "training_method": METHOD,
        "schema_version": SCHEMA_VERSION,
        "bundle_id": "test-motion",
        "name": "generated",
        "created_at": "test",
        "converter_version": "test",
        "body": {**identity, **robot, "model_kind": "xl330"},
        "source": {
            "recording_id": "source",
            "interval_id": "interval",
            "segment_id": 1,
            "first_frame": 0,
            "last_frame": frames - 1,
            "first_simulation_s": 0.0,
            "last_simulation_s": float(arrays["time_s"][-1]),
            "mcap_sha256": "b" * 64,
            "onnx_sha256": hashlib.sha256(teacher).hexdigest(),
            "execution_profile": profile,
        },
        "timing": {
            "physics_s": 0.005,
            "control_s": 0.02,
            "units": UNITS,
            "world_basis": "right-handed-z-up",
            "quaternion_order": "wxyz",
        },
        "joint_names": [name for name in JOINTS if name != "mouth"],
        "feet": [
            {"site": f"{side}_foot", "body": f"{side}_foot", "local_position": [0] * 3} for side in ("left", "right")
        ],
        "clip": {
            "file": "motion.npz",
            "frames": frames,
            "duration_s": float(arrays["time_s"][-1]),
            "playback": "finite",
            "sha256": hashlib.sha256((path / "motion.npz").read_bytes()).hexdigest(),
            "arrays": {name: {"shape": list(array.shape), "dtype": str(array.dtype)} for name, array in arrays.items()},
        },
        "processing": {
            "state_timebase": "simulation.time",
            "tolerances": {},
            "cyclic_thresholds": {},
            "velocity_method": "central-difference-one-sided-endpoints",
            "angular_velocity_method": "quaternion-log-world",
            "teacher_semantics": "pre-step-policy-for-transition-to-state",
            "teacher_command_encoding": "constant",
        },
        "quality": {
            "contact_available": False,
            "applied_targets_available": True,
            "warnings": [],
            "excluded_frames": 0,
            "target_range_exceeded_frames": 0,
            "fk_max_error": {},
            "seam_errors": {},
        },
    }
    data = json.dumps(manifest).encode()
    (path / "manifest.json").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


class DeepMimicBindingTests(unittest.TestCase):
    def test_bundle_digest_layout_and_history_window(self):
        from deepmimic.run import TrainingBinding
        from deepmimic.task import TASK_ID, make_env_cfg
        from training.runtime import describe_task, task_config

        cfg = task_config(TASK_ID, [], num_envs=2, seed=17, iterations=3)
        task = describe_task(TASK_ID, cfg.env, JOINTS)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            digest = make_bundle(path, task)
            described = TrainingBinding(cfg, path, task, expected_hash=digest).describe_inputs()
            self.assertEqual(described["training_method"], METHOD)
            target = task_config(TASK_ID, [], environment=make_env_cfg("hd1910"), num_envs=2)
            target_task = describe_task(TASK_ID, target.env, JOINTS)
            binding = TrainingBinding(target, path, target_task, target_model="hd1910")
            self.assertFalse(target_task["requires_backlash"])
            self.assertTrue(binding.remap_actions)
            self.assertIn(["xl330"], binding.recording_models.values())
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                TrainingBinding(cfg, path, task, expected_hash="c" * 64)
            with self.assertRaisesRegex(ValueError, "joint order"):
                TrainingBinding(cfg, path, {**task, "robot_joints": task["robot_joints"][::-1]})
            (path / "motion.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "NPZ hash mismatch"):
                TrainingBinding(cfg, path, task)
            make_bundle(path, task, frames=3)
            with self.assertRaisesRegex(ValueError, "too short"):
                TrainingBinding(cfg, path, task)

    def test_describe_and_intercepted_run_support_imitation_and_walking(self):
        import os
        from unittest.mock import patch

        import train
        from deepmimic.task import TASK_ID
        from training.runtime import describe_task, task_config

        cfg = task_config(TASK_ID, [], num_envs=2, seed=17, iterations=3)
        task = describe_task(TASK_ID, cfg.env, JOINTS)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            digest = make_bundle(path, task)
            profile = SimpleNamespace(
                task=task,
                model_kind="xl330",
                fit_path=path / "fit.json",
                robot_spec=cfg.env.scene.entities["robot"].spec_fn,
                backend={
                    "encoder_through_backlash": True,
                    "actuator": {
                        "voltage_drop_gain": 0.1,
                        "max_pwm": 1.0,
                        "error_gain": 0.003,
                    },
                },
                execution={
                    "joint_order": JOINTS,
                    "periods": task["periods"],
                    "execution_fingerprint": "a" * 64,
                    "body": {"id": "official", "version": 1, "source_hash": "test"},
                },
            )
            plan = path / "plan.json"
            plan.write_text('{"teacher_onnx":"teacher.onnx","learning_rate":0.00002}')
            inline_plan = json.dumps({"teacher_onnx": str(path / "teacher.onnx"), "learning_rate": 0.00002})
            common = [
                TASK_ID,
                "--deepmimic-bundle",
                str(path),
                "--deepmimic-manifest-sha256",
                digest,
                "--num-envs",
                "2",
                "--iterations",
                "3",
            ]
            with patch("builtins.print") as output, patch("training.pipeline.secrets.randbelow") as draw:
                train.main(["describe", *common, "--client", "desktop", "--joint-order", json.dumps(JOINTS)])
            desktop = json.loads(output.call_args.args[0])
            self.assertEqual(desktop["training_parameters"]["effective"]["seed"], 42)
            self.assertEqual(desktop["run_arguments"], [])
            draw.assert_not_called()

            for name, flags in (
                ("imitation", []),
                ("walking", ["--deepmimic-plan", str(plan)]),
                ("walking-inline", ["--deepmimic-inline-plan", inline_plan]),
            ):
                with self.subTest(name=name):
                    run = path / name
                    run.mkdir()
                    seed = [] if name == "imitation" else ["--seed", "17"]
                    params = [*common, *seed, "--run-dir", str(run), *flags]
                    with (
                        patch("builtins.print") as output,
                        patch("training.pipeline.secrets.randbelow", return_value=16) as draw,
                    ):
                        train.main(["describe", *params, "--joint-order", json.dumps(JOINTS)])
                    description = json.loads(output.call_args.args[0])
                    described_sha256 = description["training_inputs_sha256"]
                    run_arguments = ["--resolved-seed", "17"] if name == "imitation" else []
                    self.assertEqual(draw.call_count, int(name == "imitation"))
                    self.assertEqual(description["run_arguments"], run_arguments)
                    self.assertEqual(description["run_metadata"]["deepmimic"]["seed"], 17)
                    self.assertTrue(description["training_parameters"]["effective"]["domain_randomization"])
                    self.assertEqual(list(run.iterdir()), [])

                    def check(task_id, effective, *, run=run, name=name):
                        signature = json.loads((run / "round-input.json").read_bytes())
                        plan = json.loads((run / "domain-randomization.json").read_bytes())
                        self.assertEqual((plan["seed"], plan["num_envs"]), (17, 2))
                        self.assertEqual(effective.env.events["domain_randomization"].mode, "startup")
                        self.assertEqual(task_id, TASK_ID)
                        self.assertEqual(effective.agent.seed, 17)
                        self.assertEqual(effective.agent.algorithm.class_name, "deepmimic.masked_ppo:MaskedPPO")
                        self.assertIn("reference_complete", effective.env.terminations)
                        reference = effective.env.events["initialize_reference"].params["recipe"]
                        self.assertEqual(signature["reference"]["recipe"]["reference"], reference["reference"])
                        self.assertGreater(reference["reset"]["reference_probability"], 0)
                        self.assertGreater(reference["reference"]["joint_position"]["weight"], 0)
                        if name.startswith("walking"):
                            self.assertEqual(effective.agent.algorithm.learning_rate, 0.00002)
                            self.assertIn("walking_plan", signature["reference"]["recipe"])
                        (run / "reviews").mkdir()
                        (run / "reviews" / "stopped.json").touch()

                    with (
                        patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}),
                        patch("training.body.load_profile", return_value=profile),
                        patch("mjlab.scripts.train.launch_training", side_effect=check) as launch,
                    ):
                        if name == "imitation":
                            rejected = path / "rejected"
                            with self.assertRaisesRegex(ValueError, "changed between describe and run"):
                                train.main(
                                    [
                                        "run",
                                        *common,
                                        "--run-dir",
                                        str(rejected),
                                        "--profile",
                                        str(path / "profile.json"),
                                        "--seed",
                                        "18",
                                        "--described-input-sha256",
                                        described_sha256,
                                    ]
                                )
                            launch.assert_not_called()
                        train.main(
                            [
                                "run",
                                *params,
                                "--profile",
                                str(path / "profile.json"),
                                "--described-input-sha256",
                                described_sha256,
                                *run_arguments,
                            ]
                        )
                        launch.assert_called_once()
                    result = json.loads((run / "run-result.json").read_bytes())
                    self.assertEqual(result["effective"]["seed"], 17)
                    self.assertEqual(result["requested"]["seed"], None if name == "imitation" else 17)
                    archived = run / "walking-plan.json"
                    if name == "walking-inline":
                        self.assertEqual(archived.read_bytes(), inline_plan.encode("utf-8"))
                        metadata = json.loads((run / "training-metadata.json").read_bytes())
                        self.assertEqual(
                            metadata["walking_plan"]["plan_sha256"], hashlib.sha256(archived.read_bytes()).hexdigest()
                        )
                    else:
                        self.assertFalse(archived.exists())

            with self.assertRaises(SystemExit):
                train.main(["describe", *common, "--joint-order", json.dumps(JOINTS), "--deepmimic-baseline"])
            with self.assertRaises(SystemExit):
                train.main(["describe", *common, "--deepmimic-plan", str(plan), "--deepmimic-inline-plan", inline_plan])

    def test_walking_reviews_use_current_budget_and_explicit_decisions(self):
        from deepmimic.review import Reviews, StopAtReview

        with TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "round.json").write_text('{"runId":"generated"}')
            review = Reviews(run, hold=True, iterations=3)
            self.assertEqual(review.milestones, {1: 20, 2: 60, 3: 100})
            runner = SimpleNamespace(save=lambda path: Path(path).touch())
            (review.directory / "020-decision.json").write_text('{"decision":"continue"}')
            review.checkpoint(runner, 20, 1, "deepmimic")
            self.assertFalse((review.directory / "stopped.json").exists())
            (review.directory / "060-decision.json").write_text('{"decision":"stop"}')
            with self.assertRaises(StopAtReview):
                review.checkpoint(runner, 60, 2, "deepmimic")
            stopped = json.loads((review.directory / "stopped.json").read_bytes())
            self.assertEqual(stopped["iterations_completed"], 2)
