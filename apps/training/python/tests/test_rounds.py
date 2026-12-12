import unittest
from copy import deepcopy
from typing import Any

from training.rounds import changed_input_fields, initialization_log


class RoundInitializationLogTests(unittest.TestCase):
    def setUp(self):
        self.parent: dict[str, Any] = {
            "task_id": "task",
            "layout": {"observations": ["angle"], "action_len": 14},
            "joint_order": ["leg"],
            "control_s": 0.02,
            "execution_fingerprint": "body-a",
            "environment": {"friction": 1},
            "agent": {"learning_rate": 0.001},
            "reference": None,
        }

    def test_reports_changed_dynamics_layout_and_motion(self):
        current = deepcopy(self.parent)
        current["execution_fingerprint"] = "body-b"
        current["environment"]["friction"] = 0.5
        current["layout"]["observations"] = ["position"]
        current["reference"] = {"starts_sha256": "different"}
        self.assertEqual(
            changed_input_fields(current, self.parent),
            [
                "environment.friction",
                "execution_fingerprint",
                "layout.observations",
                "reference",
            ],
        )
        self.assertEqual(changed_input_fields(self.parent, self.parent), [])

    def test_unavailable_parent_metadata_is_only_logged(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            record = initialization_log(
                self.parent,
                {
                    "mode": "resume",
                    "parent_directory": directory,
                    "checkpoint_path": str(Path(directory) / "missing.pt"),
                    "checkpoint_sha256": "a" * 64,
                },
            )
            self.assertIsNone(record["changed_input_fields"])
            self.assertIsNone(record["checkpoint_sha256"])
            self.assertIn("round-input.json", record["parent_input_error"])
            self.assertIn("missing.pt", record["checkpoint_digest_error"])


class CheckpointLoadingTests(unittest.TestCase):
    def test_resume_preserves_frozen_actor_but_updates_critic_normalization(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace

        import torch
        from rsl_rl.modules.normalization import EmpiricalNormalization

        from training.rounds import load_parent

        def model():
            result = torch.nn.Module()
            result.obs_normalizer = EmpiricalNormalization(2)
            return result

        for origin, expected in (("transfer", "frozen"), ("resume", "frozen"), ("fresh", "loaded")):
            with self.subTest(origin=origin), TemporaryDirectory() as directory:
                parent = Path(directory)
                initialization = {"components": {"actor_normalization": "frozen"}} if origin == "resume" else None
                (parent / "run-result.json").write_text(
                    json.dumps({"initialization": initialization}), encoding="utf-8"
                )
                if origin == "transfer":
                    (parent / "startup-actor-transfer.json").write_text(
                        json.dumps({"actor_normalization": "frozen"}), encoding="utf-8"
                    )
                actor, critic = model(), model()
                runner = SimpleNamespace(alg=SimpleNamespace(actor=actor, critic=critic), load=lambda _: None)
                actor.obs_normalizer._mean.fill_(2)
                components = load_parent(
                    runner,
                    {"mode": "resume", "parent_directory": directory, "checkpoint_path": str(parent / "model.pt")},
                )
                observations = torch.ones(3, 2)
                actor.obs_normalizer.update(observations)
                critic.obs_normalizer.update(observations)
                self.assertEqual(components["actor_normalization"], expected)
                self.assertEqual(components["critic_normalization"], "loaded")
                torch.testing.assert_close(
                    actor.obs_normalizer.mean, torch.full((2,), 2.0 if expected == "frozen" else 1.0)
                )
                self.assertEqual(critic.obs_normalizer.count.item(), 3)

    def test_adaptation_loads_only_actor_and_can_reset_its_normalizer(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        import torch

        from training.rounds import load_parent

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            torch.save(
                {
                    "actor_state_dict": {"mlp.weight": torch.tensor([3.0]), "obs_normalizer.mean": torch.tensor([7.0])},
                    "critic_state_dict": {"weight": torch.tensor([4.0])},
                    "optimizer_state_dict": {"old": True},
                },
                checkpoint,
            )
            loaded = []
            actor = SimpleNamespace(
                state_dict=lambda: {"mlp.weight": torch.tensor([0.0]), "obs_normalizer.mean": torch.tensor([0.0])}
            )
            runner = SimpleNamespace(
                device="cpu",
                alg=SimpleNamespace(actor=actor, load=lambda state, cfg, strict: loaded.append((state, cfg, strict))),
                load=lambda path: loaded.append(path),
            )
            parent = {"mode": "adapt", "checkpoint_path": str(checkpoint), "checkpoint_sha256": "a" * 64}
            components = load_parent(runner, parent)
            self.assertEqual(components["optimizer"], "fresh")
            self.assertEqual(loaded[-1][1], {"actor": True})
            self.assertEqual(loaded[-1][0]["actor_state_dict"]["obs_normalizer.mean"].item(), 7)
            components = load_parent(runner, {**parent, "reset_normalization": True})
            self.assertEqual(components["actor_normalization"], "fresh")
            self.assertEqual(loaded[-1][0]["actor_state_dict"]["obs_normalizer.mean"].item(), 0)
            self.assertEqual(loaded[-1][0]["actor_state_dict"]["mlp.weight"].item(), 3)
            load_parent(runner, {**parent, "mode": "resume"})
            self.assertEqual(loaded[-1], str(checkpoint))

    def test_resume_loads_selected_weights_and_records_mismatches_before_loading(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch

        from training.rounds import digest, install, record_execution

        class Runner:
            env = SimpleNamespace(num_envs=2, unwrapped=SimpleNamespace(common_step_counter=0))
            alg = SimpleNamespace()
            logger = SimpleNamespace(log=lambda **_: None)
            current_learning_iteration = 0

            def save(self, *_):
                pass

            def load(self, value):
                load_log = json.loads((active / "run-result.json").read_bytes())
                self.loaded = value
                self.initialization = load_log["initialization"]
                self.env.unwrapped.common_step_counter = 120

            def learn(self):
                self.logger.log(it=0)

        profile = SimpleNamespace(
            task={"policy_layout": {}},
            execution={
                "joint_order": ["leg"],
                "periods": {"control_s": 0.02},
                "execution_fingerprint": "body",
            },
        )
        cfg = SimpleNamespace(agent={}, env={"friction": 1})
        with TemporaryDirectory() as directory, patch("mjlab.tasks.registry.load_runner_cls", return_value=Runner):
            parent = Path(directory)
            active = parent / "resumed"
            active.mkdir()
            checkpoint = parent / "model.pt"
            checkpoint.write_bytes(b"replacement checkpoint")
            (parent / "round-input.json").write_text(
                json.dumps(
                    {
                        "task_id": "task",
                        "layout": {},
                        "joint_order": ["leg"],
                        "control_s": 0.02,
                        "execution_fingerprint": "body",
                        "environment": {"friction": 2},
                        "agent": {},
                        "reference": {"starts_sha256": "old"},
                    }
                ),
                encoding="utf-8",
            )
            request = active / "initialization.json"
            request.write_text(
                json.dumps(
                    {
                        "mode": "resume",
                        "parent_directory": str(parent),
                        "checkpoint_path": str(checkpoint),
                        "checkpoint_sha256": "a" * 64,
                    }
                ),
                encoding="utf-8",
            )
            with record_execution(active, "task", {}) as result:
                result["effective"]["steps_per_env"] = 2
                with install(
                    "task",
                    cfg,
                    profile,
                    active,
                    request,
                    domain_randomization=False,
                    reference={"starts_sha256": "new"},
                    result=result,
                ):
                    runner = Runner()
                    runner.learn()
            self.assertEqual(runner.loaded, str(checkpoint))
            self.assertEqual(runner.initialization["expected_checkpoint_sha256"], "a" * 64)
            self.assertEqual(runner.initialization["checkpoint_sha256"], digest(checkpoint))
            self.assertFalse(runner.initialization["checkpoint_hash_matches"])
            self.assertEqual(
                runner.initialization["changed_input_fields"], ["environment.friction", "reference.starts_sha256"]
            )
            self.assertEqual(result["initialization"]["components"]["optimizer"], "loaded")
            self.assertEqual(result["rollout_step_offset"], 120)

    def test_completed_snapshot_is_visible_without_a_final_artifact_and_hooks_are_scoped(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch

        from training.rounds import digest, install

        class Runner:
            env = SimpleNamespace(unwrapped=None)
            current_learning_iteration = 3

            def learn(self):
                raise AssertionError("saving a test checkpoint should not start learning")

            def save(self, path, infos=None):
                Path(path).write_bytes(b"checkpoint")

            def export_policy_to_onnx(self, directory, name):
                (Path(directory) / name).write_bytes(b"model")

        original_save = Runner.save
        profile = SimpleNamespace(
            task={"policy_layout": {}},
            execution={
                "joint_order": ["leg"],
                "periods": {"control_s": 0.02},
                "execution_fingerprint": "body",
            },
        )
        cfg = SimpleNamespace(agent={}, env={})
        with (
            TemporaryDirectory() as directory,
            patch("mjlab.tasks.registry.load_runner_cls", return_value=Runner),
            patch("mjlab.rl.exporter_utils.get_base_metadata"),
            patch("mjlab.rl.exporter_utils.attach_metadata_to_onnx"),
            patch("training.artifacts.write_artifact") as write_artifact,
        ):
            folder = Path(directory)
            metadata = {"microduck_default_twist": "[0.25, 0.0, 0.0]"}
            with install("task", cfg, profile, folder, None, domain_randomization=False, onnx_metadata=metadata):
                checkpoint = folder / "update-003.pt"
                Runner().save(str(checkpoint), {"round_updates": 3})
                self.assertEqual(write_artifact.call_args.kwargs["onnx_metadata"], metadata)
                record = json.loads((folder / "checkpoints/update-003/checkpoint.json").read_bytes())
                self.assertEqual(
                    record,
                    {
                        "id": "update-003",
                        "file": "update-003.pt",
                        "iteration": 3,
                        "sha256": digest(checkpoint),
                        "onnx_sha256": digest(folder / "checkpoints/update-003/policy.onnx"),
                    },
                )
                self.assertFalse((folder / "artifact.json").exists())
                self.assertEqual(json.loads((folder / "round-input.json").read_bytes())["task_id"], "task")
            self.assertIs(Runner.save, original_save)
