import json
import unittest

from eureka.task import TASK_ID
from training.runtime import task_config
from training.tasks import desktop_tasks, registered_tasks, task_configuration


class TaskConfigurationTests(unittest.TestCase):
    def test_desktop_presentations_select_registered_tasks_and_parameters(self):
        tasks = desktop_tasks()
        self.assertEqual([task["source"]["kind"] for task in tasks], ["recording", "script"])
        self.assertIn(tasks[0]["taskId"], registered_tasks())
        script = tasks[1]
        self.assertEqual(script["taskId"], TASK_ID)
        fields = {field["key"]: field for field in task_configuration(TASK_ID)["parameters"]}
        parameter = fields[script["source"]["parameterKey"]]
        self.assertEqual(parameter["kind"], "path")
        self.assertIn(parameter["defaultValue"], script["source"]["placeholder"])
        self.assertTrue(fields["iterations"]["label"])
        reward = fields["reward"]
        self.assertEqual(reward["flag"], "--reward")
        self.assertEqual(reward["defaultValue"], reward["choices"][-1])
        self.assertEqual(reward["choices"], list(reward["choiceLabels"]))
        batches = [int(key.partition("-")[0]) for key in reward["choices"]]
        self.assertEqual(batches, sorted(batches))
        expected = {"num_envs": 6912, "iterations": 30, "seed": 42}
        for task in tasks:
            with self.subTest(task=task["taskId"]):
                self.assertNotIn("baseline", task)
                configuration = task_configuration(task["taskId"])
                self.assertEqual(
                    {field["key"] for field in configuration["randomization"]},
                    {"vin", "vin_drop_gain", "bam_friction_scale", "foot_friction"},
                )
                cfg = task_config(task["taskId"], [])
                self.assertEqual(
                    {
                        "num_envs": cfg.env.scene.num_envs,
                        "iterations": cfg.agent.max_iterations,
                        "seed": cfg.agent.seed,
                    },
                    expected,
                )
                defaults = {
                    field["key"]: field["defaultValue"]
                    for field in configuration["parameters"]
                    if field["label"] and field["flag"] and field["kind"] == "integer"
                }
                self.assertEqual(defaults, expected)

    def test_all_registered_tasks_expose_serializable_training_play_and_rl_defaults(self):
        tasks = registered_tasks()
        self.assertIn("Mjlab-Velocity-Flat-MicroDuck", tasks)
        self.assertIn("Microduck-DeepMimic-Velstand-Flat-v1", tasks)
        self.assertIn(TASK_ID, tasks)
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
                for key in ("report_env_origins", "live_preview"):
                    self.assertIsNone(fields[key]["label"])
                    self.assertEqual(fields[key]["defaultValue"], "off")
                    self.assertEqual(fields[key]["choices"], ["off", "on"])
                self.assertIsNone(fields["learning_rate"]["flag"])
                self.assertEqual("standup_reward" in fields, task_id == TASK_ID)
                self.assertEqual("reward" in fields, task_id == TASK_ID)
                self.assertEqual("deepmimic_plan" in fields, task_id.startswith("Microduck-DeepMimic-"))
                self.assertNotIn("deepmimic_baseline", fields)
                for mode in ("training", "play"):
                    self.assertGreater(result[mode]["controlHz"], 0)
                    config = json.loads(result[mode]["json"])
                    self.assertIn("terminations", config)
                    self.assertIn("rewards", config)
                    self.assertEqual(config["scene"]["num_envs"], result[mode]["numEnvs"])
                self.assertEqual(json.loads(result["rlJson"])["algorithm"]["class_name"], result["algorithm"])

    def test_unknown_task_is_rejected(self):
        registered_tasks()
        for task_id in ("missing-task", "Microduck-DeepMimic-unknown", "Microduck-Eureka-unknown"):
            with self.subTest(task_id=task_id), self.assertRaises(KeyError):
                task_configuration(task_id)

    def test_repeat_queries_and_upstream_defaults(self):
        from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

        from training.runtime import describe_value

        for task_id in (
            "Mjlab-Velocity-Flat-MicroDuck",
            "Mjlab-VelStand-Flat-Backlash-MicroDuck",
            "Mjlab-StandUp-Flat-Backlash-MicroDuck",
            "Microduck-DeepMimic-Velstand-Flat-v1",
            TASK_ID,
        ):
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
                assert runner is not None
                self.assertEqual(before["runner"], f"{runner.__module__}.{runner.__qualname__}")

    def test_standup_reuses_the_task_overrides_and_body_observations(self):
        cfg = task_config(TASK_ID, [], num_envs=2, seed=0, iterations=5)
        self.assertEqual(cfg.env.scene.num_envs, 2)
        self.assertEqual(cfg.env.seed, 0)
        self.assertEqual(cfg.agent.seed, 0)
        self.assertEqual(cfg.agent.max_iterations, 5)
        self.assertAlmostEqual(cfg.env.sim.mujoco.timestep * cfg.env.decimation, 0.02)
        actor = cfg.env.observations["actor"]
        self.assertEqual(actor.terms["base_ang_vel"].func.__name__, "base_ang_vel")
        self.assertEqual(actor.terms["projected_gravity"].func.__name__, "projected_gravity")
        self.assertEqual(actor.terms["joint_vel"].delay_max_lag, 1)
        self.assertFalse(actor.enable_corruption)

    def test_deepmimic_uses_the_ground_contact_buffer_defaults(self):
        task = "Microduck-DeepMimic-Velstand-Flat-v1"
        cfg = task_config(task, [])
        self.assertEqual(cfg.env.scene.num_envs, 6912)
        self.assertEqual(cfg.env.sim.nconmax, 64)
        override = task_config(task, ["--env.sim.nconmax", "200"])
        self.assertEqual(override.env.sim.nconmax, 200)


if __name__ == "__main__":
    unittest.main()
