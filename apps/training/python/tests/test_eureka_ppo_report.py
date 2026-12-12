import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from eureka.run import review_updates
from eureka.standup_program import digest, select_reward
from eureka.validation.ppo_report import checkpoint_reports, compare, summarize
from eureka.validation.round_gate import ppo_reviews, save
from eureka.validation.startup_report import compare_startup, verify_replication
from training.sources import default_training_scratch


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def sample_run(round_dir, seed, peak, *, reward=None, run_id=None, initial=b"initial actor"):
    round_dir.mkdir()
    run_id = run_id or f"run-{seed}"
    reward = reward or select_reward(None, 0.02)
    reward.snapshot(round_dir)
    write(round_dir / "round.json", {"runId": run_id})
    write(
        round_dir / "round-input.json",
        {
            "execution_fingerprint": "xl330",
            "reference": {"starts_sha256": "starts"},
            "agent": {"seed": seed},
            "environment": {"seed": seed, "recorders": {}},
        },
    )
    write(
        round_dir / "run-result.json",
        {
            "task_id": "Microduck-Eureka-StandUp-Flat-v1",
            "status": "finished",
            "completed_updates": 10,
            "effective": {"iterations": 10, "seed": seed, "environment_seed": seed},
        },
    )
    for update in range(11):
        model = b"mock onnx" if update else initial
        policy = digest(model)
        checkpoint = f"update-{update:03}"
        snapshot = round_dir / "checkpoints" / checkpoint
        snapshot.mkdir(parents=True)
        (round_dir / f"{checkpoint}.pt").write_bytes(b"weights")
        (snapshot / "policy.onnx").write_bytes(model)
        write(snapshot / "artifact.json", {"onnx_sha256": policy})
        write(
            snapshot / "checkpoint.json",
            {
                "id": checkpoint,
                "iteration": update,
                "file": f"{checkpoint}.pt",
                "sha256": digest(b"weights"),
            },
        )
        if update == 0:
            continue
        fraction = peak if update in (seed, seed + 1) else 0.1
        write(
            round_dir / "reviews" / "ppo" / "diagnostic" / "plan" / f"{checkpoint}.json",
            {
                "run_id": run_id,
                "policy_sha256": policy,
                "update": update,
                "checkpoint": checkpoint,
                "stage": "diagnostic",
                "plan_sha256": "plan",
                "seed": seed,
                "reward": reward.configuration,
                "status": "complete",
                "environment_steps": update * 24,
                "walking": {},
                "expectations_met": {"fraction": fraction},
                "groups": {},
                "reward_error": None,
                "replay_errors": [],
                "reward_audit": {"terms": {"action_change": {"contribution_mean": -peak}}},
            },
        )


class EurekaPpoReportTests(unittest.TestCase):
    def test_replay_plans_use_the_selected_output_directory(self):
        self.assertEqual(default_training_scratch().parts[-2:], ("target", "training"))
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            default = root / "default"
            explicit = root / "explicit"
            with (
                patch("training.sources.default_training_scratch", return_value=default),
                patch("eureka.validation.startup_report.replay_startup") as replay,
            ):
                for arg, expected in ((None, default), (explicit, explicit)):
                    compare_startup(SimpleNamespace(output_dir=arg), 0.25, {})
                    path = replay.call_args.args[3]
                    self.assertEqual(path.parent, expected)
                    self.assertTrue(path.name.startswith("eureka-replay-"))
                    self.assertFalse(path.exists())

    @unittest.skipUnless(os.name == "nt", "Windows legacy path limit")
    def test_checkpoint_query_reads_a_report_beyond_max_path(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = {"sha256": "a" * 64}
            suffix = Path("reviews/ppo/diagnostic") / plan["sha256"]
            round_dir = root / ("x" * (246 - len(str(root / suffix)) - 1))
            name = "update-003.json"
            self.assertGreaterEqual(len(str(round_dir / suffix / name)), 260)
            report = ppo_reviews(round_dir, "diagnostic") / plan["sha256"] / name
            point = {"plan_sha256": plan["sha256"], "update": 3}
            try:
                save(report, point)
                self.assertEqual(checkpoint_reports(round_dir, plan), [point])
            finally:
                report.unlink(missing_ok=True)

    def test_reward_search_reports_batch_leaders_and_incumbent_separately(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            module = root / "reward.py"
            module.write_text(
                'REWARD_TERMS = ("action_change",)\ndef evaluate(signals, parameters): return {}\n', encoding="utf-8"
            )
            config = root / "reward.json"
            runs = []
            for run_id, peak in (("incumbent", 0.8), ("a", 0.7), ("b", 0.7), ("c", 0.3)):
                write(config, {"module": module.name, "parameters": {"variant": run_id}})
                run = root / run_id
                sample_run(run, 1, peak, run_id=run_id, reward=select_reward(config, 0.02))
                runs.append(run)
            incumbent, *candidates = runs
            result = compare(candidates, {"sha256": "plan"}, 1, incumbent=incumbent)
            a, b, c = result["candidates"]
            self.assertEqual(result["leading_reward_sha256"], [a["reward_sha256"], b["reward_sha256"]])
            self.assertEqual(result["ranked_reward_sha256"][-1], c["reward_sha256"])
            self.assertAlmostEqual(result["score_delta_vs_incumbent"], -0.1)
            self.assertEqual(a["best"]["reward_audit"]["terms"]["action_change"]["contribution_mean"], -0.7)
            write(config, a["reward_input"])
            self.assertEqual(select_reward(config, 0.02).configuration["sha256"], a["reward_sha256"])

            (candidates[2] / "reviews/ppo/diagnostic/plan/update-003.json").unlink()
            result = compare(candidates, {"sha256": "plan"}, 1)
            self.assertEqual(len(result["ranked_reward_sha256"]), 2)
            self.assertFalse(result["candidates"][2]["complete"])

            (candidates[0] / "checkpoints/update-000/policy.onnx").write_bytes(b"modified actor")
            result = compare(candidates, {"sha256": "plan"}, 1)
            self.assertIn("cannot verify update-000", result["candidates"][0]["evidence_error"])
            self.assertEqual(result["leading_reward_sha256"], [b["reward_sha256"]])

    def test_reward_search_rejects_different_initial_policy_for_candidates(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "reward.json"
            write(config, {"overrides": {"hold_weight": 0.8}})
            a, b = root / "a", root / "b"
            sample_run(a, 1, 0.4, run_id="a")
            sample_run(b, 1, 0.5, run_id="b", reward=select_reward(config, 0.02), initial=b"different actor")
            with self.assertRaisesRegex(ValueError, "same training configuration and initial policy"):
                compare([a, b], {"sha256": "plan"}, 1)

    def test_reward_only_heading_cache_leaves_the_comparison_protocol_unchanged(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "reward.json"
            write(config, {"overrides": {"hold_weight": 0.8}})
            a, b = root / "a", root / "b"
            sample_run(a, 1, 0.4, run_id="a")
            sample_run(b, 1, 0.5, run_id="b", reward=select_reward(config, 0.02))
            for run, params in ((a, {"weights": [0.5, 0.5]}), (b, {"weights": [0.5, 0.5], "track_heading": True})):
                path = run / "round-input.json"
                payload = json.loads(path.read_bytes())
                payload["environment"]["events"] = {"recorded_start": {"params": params}}
                write(path, payload)
            result = compare([a, b], {"sha256": "plan"}, 1)
            self.assertEqual(result["leading_score"], 0.5)
            payload["environment"]["events"]["recorded_start"]["params"]["weights"] = [0.7, 0.3]
            write(b / "round-input.json", payload)
            with self.assertRaisesRegex(ValueError, "same training configuration and initial policy"):
                compare([a, b], {"sha256": "plan"}, 1)

    def test_review_points_have_the_same_fixed_interval(self):
        self.assertEqual(review_updates(50), tuple(range(5, 51, 5)))
        self.assertEqual(review_updates(10), tuple(range(1, 11)))
        self.assertEqual(review_updates(3), (3,))

    def test_five_peaks_recompute_and_missing_inputs_do_not_produce_a_mean(self):
        with TemporaryDirectory() as directory:
            runs = []
            seeds = [1, 2, 3, 4, 5]
            for seed, peak in zip(seeds, [0.4, 0.5, 0.6, 0.7, 0.9], strict=True):
                run = Path(directory) / f"run-{seed}"
                sample_run(run, seed, peak)
                runs.append(run)

            plan = {"sha256": "plan"}
            result = summarize(runs, plan, seeds)
            self.assertTrue(result["complete"])
            self.assertAlmostEqual(result["mean_peak_score"], 0.62)
            self.assertEqual([run["best"]["update"] for run in result["runs"]], seeds)
            report = Path(directory) / "replication.json"
            write(report, result)
            verify_replication(report, "run-1", "update-001", digest(b"mock onnx"), result["reward_sha256"], plan)
            with self.assertRaisesRegex(ValueError, "not part of the five-run replication"):
                verify_replication(
                    report, "run-other", "update-001", digest(b"mock onnx"), result["reward_sha256"], plan
                )

            with self.assertRaisesRegex(ValueError, "independent run"):
                summarize([*runs, runs[0]], plan, seeds)
            (runs[0] / "reviews/ppo/diagnostic/plan/update-003.json").unlink()
            (runs[1] / "checkpoints/update-002/policy.onnx").write_bytes(b"changed")
            incomplete = summarize(runs[:-1], plan, seeds)
            self.assertIsNone(incomplete["mean_peak_score"])
            self.assertEqual(incomplete["missing_seeds"], [5])
            self.assertEqual(incomplete["incomplete_seeds"], [1, 2])
            self.assertEqual(incomplete["runs"][0]["points"][2]["reason"], "not scored")
            self.assertEqual(incomplete["runs"][1]["points"][1]["status"], "invalid")
