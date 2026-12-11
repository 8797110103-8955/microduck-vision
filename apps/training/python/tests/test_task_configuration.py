import json
import unittest

from training.tasks import registered_tasks, task_configuration
from training.runtime import task_config


class TaskConfigurationTests(unittest.TestCase):
    def test_all_registered_tasks_expose_serializable_training_play_and_rl_defaults(self):
        tasks = registered_tasks()
        self.assertIn("Mjlab-Velocity-Flat-MicroDuck", tasks)
        self.assertIn("Microduck-DeepMimic-Velstand-Flat-v1", tasks)
        for task_id in tasks:
            with self.subTest(task=task_id):
                result = task_configuration(task_id)
                self.assertEqual(result["taskId"], task_id)
                self.assertTrue(result["runner"])
                self.assertGreater(result["maxIterations"], 0)
                self.assertEqual(result["training"]["numEnvs"], 6912)
                fields = {parameter["key"]: parameter for parameter in result["parameters"]}
                self.assertEqual(fields["num_envs"]["flag"], "--num-envs")
                self.assertEqual(fields["num_envs"]["defaultValue"], result["training"]["numEnvs"])
                self.assertEqual(fields["iterations"]["defaultValue"], result["maxIterations"])
                self.assertEqual(fields["seed"]["minimum"], 0)
                self.assertIsNone(fields["learning_rate"]["flag"])
                self.assertEqual("deepmimic_plan" in fields, task_id.startswith("Microduck-DeepMimic-"))
                for mode in ("training", "play"):
                    self.assertGreater(result[mode]["controlHz"], 0)
                    config = json.loads(result[mode]["json"])
                    self.assertIn("terminations", config)
                    self.assertIn("rewards", config)
                    self.assertEqual(config["scene"]["num_envs"], result[mode]["numEnvs"])
                self.assertEqual(json.loads(result["rlJson"])["algorithm"]["class_name"], result["algorithm"])

    def test_unknown_task_is_rejected(self):
        registered_tasks()
        for task_id in ("missing-task", "Microduck-DeepMimic-unknown"):
            with self.subTest(task_id=task_id), self.assertRaises(KeyError):
                task_configuration(task_id)

    def test_repeat_queries_and_upstream_defaults(self):
        from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
        from training.runtime import describe_value

        for task_id in ("Mjlab-Velocity-Flat-MicroDuck", "Mjlab-VelStand-Flat-Backlash-MicroDuck",
                        "Mjlab-StandUp-Flat-Backlash-MicroDuck", "Microduck-DeepMimic-Velstand-Flat-v1"):
            with self.subTest(task_id=task_id):
                before = task_configuration(task_id)
                self.assertEqual(task_config(task_id, []).env.scene.num_envs, 6912)
                override = task_config(task_id, [], num_envs=2, seed=13, iterations=3)
                self.assertEqual(override.env.scene.num_envs, 2)
                self.assertEqual(before, task_configuration(task_id))
                registered = describe_value(load_env_cfg(task_id))
                registered["scene"]["num_envs"] = 6912
                self.assertEqual(json.loads(before["training"]["json"]), registered)
                self.assertEqual(json.loads(before["play"]["json"]), describe_value(load_env_cfg(task_id, play=True)))
                self.assertEqual(json.loads(before["rlJson"]), describe_value(load_rl_cfg(task_id)))
                runner = load_runner_cls(task_id)
                self.assertEqual(before["runner"], f"{runner.__module__}.{runner.__qualname__}")

if __name__ == "__main__":
    unittest.main()
