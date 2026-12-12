import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from training.randomization import GROUND_CONTACT_PARAMETERS, install, samples


class DomainRandomizationTests(unittest.TestCase):
    def test_seed_and_environment_count_determine_every_sample(self):
        fields = GROUND_CONTACT_PARAMETERS
        draws = samples(42, 8, fields)
        self.assertEqual(draws, samples(42, 8, tuple(reversed(fields))))
        self.assertEqual(samples(0, 8, fields), {})
        for field in fields:
            key = field["key"]
            with self.subTest(parameter=key):
                values = draws[key]
                self.assertEqual(len(values), 8)
                self.assertTrue(all(field["minimum"] <= value <= field["maximum"] for value in values))
                self.assertNotEqual(values, samples(43, 8, fields)[key])
                self.assertNotEqual(values, samples(42, 9, fields)[key][:8])

    def test_startup_uses_the_archived_values(self):
        import torch

        cfg = SimpleNamespace(scene=SimpleNamespace(num_envs=3), events={})
        with TemporaryDirectory() as path:
            run_dir = Path(path)
            archive = run_dir / "domain-randomization.json"
            install(cfg, run_dir, 0, GROUND_CONTACT_PARAMETERS)
            self.assertEqual(cfg.events, {})
            self.assertEqual(json.loads(archive.read_bytes())["samples"], {})

            install(cfg, run_dir, 42, GROUND_CONTACT_PARAMETERS)
            event = cfg.events["domain_randomization"]
            self.assertEqual(event.mode, "startup")
            self.assertEqual(event.func.model_fields, ("geom_friction",))
            event.params["feet"].geom_ids = [0, 1]
            motor = SimpleNamespace(
                vin_tensor=torch.zeros(3, 1),
                vin_drop_gain=torch.zeros(3, 1),
                friction_scale=torch.ones(3, 1),
                default_friction_scale=torch.ones(3, 1),
            )
            robot = SimpleNamespace(actuators=[motor], indexing=SimpleNamespace(geom_ids=torch.tensor([1, 3])))
            friction = torch.ones(3, 6, 3)
            env = SimpleNamespace(
                num_envs=3,
                device="cpu",
                scene={"robot": robot},
                sim=SimpleNamespace(model=SimpleNamespace(geom_friction=friction)),
            )
            event.func(env, None, **event.params)
            stored = json.loads(archive.read_bytes())["samples"]
            torch.testing.assert_close(motor.vin_tensor[:, 0], torch.tensor(stored["vin"]))
            torch.testing.assert_close(motor.vin_drop_gain[:, 0], torch.tensor(stored["vin_drop_gain"]))
            torch.testing.assert_close(motor.friction_scale[:, 0], torch.tensor(stored["bam_friction_scale"]))
            torch.testing.assert_close(friction[:, 1, 0], torch.tensor(stored["foot_friction"]))
            torch.testing.assert_close(friction[:, 3, 0], friction[:, 1, 0])
            torch.testing.assert_close(friction[:, [0, 2, 4, 5]], torch.ones(3, 4, 3))
