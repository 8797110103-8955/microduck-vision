import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from eureka.standup import read_starts, restore_start
from eureka.standup_reward import FIXED_REWARD, TERMS, evaluate, load_recipe, progress_delta, reward_config
from eureka.validation.standup_review import (
    ReplayRules,
    audit_rewards,
    compare_controls,
    controls,
    load_rules,
    middle_recordings,
    middle_results,
    physical_events,
)


def start(case_id, height):
    return {
        "id": case_id,
        "jointNames": ["knee"],
        "jointPositions": [0],
        "jointVelocities": [0],
        "rootPose": [0, 0, height, 1, 0, 0, 0],
        "rootVelocity": [0] * 6,
    }


class StandUpTests(unittest.TestCase):
    def test_fixed_reward_uses_physical_support_and_counts_downward_progress(self):
        def f(values):
            return torch.tensor(values, dtype=torch.float64)

        def flags(values):
            return torch.tensor(values, dtype=torch.bool)

        angle = math.radians(25)
        height = f([0.115] * 7)
        tilt = f([0, 0, 0, 0, angle, angle + 1e-6, 0])
        feet = flags([[1, 1], [1, 1], [0, 0], [0, 0], [1, 0], [1, 1], [1, 1]])
        other = flags([0, 1, 0, 0, 0, 0, 0])
        zero = torch.zeros_like(height)
        delta = f([0, 2 / 60, 2 / 60, -2 / 60, 2 / 60, 2 / 60, 0])
        raw = evaluate(FIXED_REWARD, height, tilt, feet, other, zero, zero, zero, delta, f([0] * 6 + [0.05**2]))
        terms = raw * f([0.02, 0.004, -0.0004])
        self.assertAlmostEqual(terms[0].sum().item(), 0.02)
        self.assertEqual(terms[1].sum().item(), 0)
        torch.testing.assert_close(terms[:, 1], f([0, 0, 0, -0.004 * 2 / 60, 0.004 * 2 / 60, 0, 0]))
        self.assertAlmostEqual(terms[6, 2].item(), -1e-6)

    def test_same_transition_at_any_episode_step_and_partial_reset(self):
        class Scene(dict):
            env_origins = torch.zeros(2, 3)

        robot = SimpleNamespace(
            joint_names=["knee"],
            write_root_state_to_sim=lambda *_a, **_k: None,
            write_joint_state_to_sim=lambda *_a, **_k: None,
        )
        env = SimpleNamespace(scene=Scene(robot=robot), cfg=SimpleNamespace(seed=0), num_envs=2, device="cpu")
        starts = [start("low-b", 0.055)]
        restore_start(env, None, starts, [1])
        env.episode_length_buf = torch.tensor([1, 149])
        raised = torch.full((2,), 0.057)
        delta = progress_delta(env, FIXED_REWARD, raised)
        torch.testing.assert_close(delta, torch.full((2,), 2 / 60))
        restored = progress_delta(env, FIXED_REWARD, torch.full((2,), 0.055))
        torch.testing.assert_close(delta + restored, torch.zeros(2))
        progress_delta(env, FIXED_REWARD, raised)
        restore_start(env, torch.tensor([0]), starts, [1])
        torch.testing.assert_close(progress_delta(env, FIXED_REWARD, raised), torch.tensor([2 / 60, 0]))
        self.assertEqual(env._standup_reset_counts.tolist(), [3])

    def test_reset_weights_and_reward_overrides_are_checked(self):
        groups = [
            {"id": "low", "weight": 0.3, "starts": [start("a", 0.05), start("b", 0.05)]},
            {"id": "standing", "weight": 0.7, "starts": [start("c", 0.115)]},
        ]
        cases, weights = read_starts(json.dumps({"groups": groups}))
        self.assertEqual([case["id"] for case in cases], ["a", "b", "c"])
        self.assertEqual(weights, [0.15, 0.15, 0.7])
        with self.assertRaises(ValueError):
            read_starts(json.dumps(cases))
        with TemporaryDirectory() as directory:
            recipe = Path(directory) / "reward.json"
            recipe.write_text('{"overrides":{"progress_weight":0.4}}')
            self.assertEqual(load_recipe(recipe).progress_weight, 0.4)
            recipe.write_text('{"overrides":{"phase_step":10}}')
            with self.assertRaises(ValueError):
                load_recipe(recipe)

    def test_native_score_uses_own_contact_events_and_full_stable_suffix(self):
        low = {"feet_only": False, "nonfoot": True, "tilt": 10, "height": 0.06, "omega": 0, "vz": 0}
        stand = {"feet_only": True, "nonfoot": False, "tilt": 10, "height": 0.105, "omega": 0.5, "vz": 0.05}
        fall = dict(low, tilt=50)
        trajectory = [low] * 141 + [stand] * 110
        events = physical_events(trajectory)
        self.assertEqual(events["stand"], 141)
        self.assertEqual(events["support"], 141)
        self.assertEqual(events["settle_confirmed_at"], 150)
        self.assertTrue(events["pass"])
        self.assertFalse(physical_events([low, *trajectory[:-1]])["pass"])
        momentary = [stand, low, *trajectory[2:-1], fall]
        events = physical_events(momentary)
        self.assertFalse(events["pass"])
        self.assertEqual(events["lift"], 141)
        self.assertEqual(events["fall_after_lift"], 250)
        self.assertEqual(events["failure"]["reason"], "lost_standing_hold")
        self.assertFalse(physical_events(trajectory[:-1])["pass"])
        self.assertEqual(physical_events([stand] * 251)["support"], 0)

    def test_standing_checks_reject_fast_landing_contact_gaps_and_a_recovery_after_fall(self):
        settled = {"feet_only": True, "nonfoot": False, "tilt": 10, "height": 0.11, "omega": 0, "vz": 0}
        peak = dict(settled, omega=3.1, tilt=26, vz=0.09)
        events = physical_events([peak] * 251)
        self.assertEqual(events["lift"], 0)
        self.assertEqual(events["longest_settle_steps"], 0)
        self.assertEqual(events["failure"]["reason"], "no_settle_by_deadline")
        fast_vertical = physical_events([dict(settled, vz=-0.051)] * 251)
        self.assertEqual(fast_vertical["longest_settle_steps"], 0)
        for standing in (True, False):
            events = physical_events([settled] * 250 + [dict(settled, feet_only=False)], standing)
            self.assertEqual(events["failure"]["reason"], "unstable_final_window")
            self.assertEqual(events["failure"]["step"], 250)
        no_bilateral = dict(settled, feet_only=False)
        with_gaps = [settled] * 11 + [no_bilateral] * 25 + [settled] * 215
        self.assertTrue(physical_events(with_gaps)["pass"])
        with_gaps[36] = no_bilateral
        self.assertEqual(physical_events(with_gaps)["failure"]["reason"], "insufficient_foot_contact")
        events = physical_events([settled] * 11 + [dict(settled, feet_only=False, nonfoot=True)] + [settled] * 239)
        self.assertFalse(events["pass"])
        self.assertEqual(events["failure"], {"reason": "lost_standing_hold", "step": 11, "checks": ["other_contact"]})

    def test_middle_gate_requires_independent_recordings_and_checks_each_contribution(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "candidate" / "round-0001"
            starts = root / "starts"
            starts.mkdir(parents=True)
            (root / "round.json").write_text('{"runId":"candidate","initialization":null}')
            source = {
                "recordings": [{"recordingId": str(i), "mcapSha256": str(i) * 64} for i in range(4)],
                "trainingGroups": [{"starts": ["train"]}],
            }

            def save(start_id, recording, height=0.087):
                document = {**source["recordings"][recording], "initialState": {"rootPose": [0, 0, height, 1, 0, 0, 0]}}
                (starts / f"{start_id}.json").write_text(json.dumps(document))

            save("train", 0)
            cases = []
            for i in range(20):
                case = {"id": f"middle-{i}", "origin": "recorded"}
                save(case["id"], 1 if i < 8 else 2 if i < 14 else 3)
                cases.append(case)
            with self.assertRaisesRegex(ValueError, "independent MCAP"):
                middle_recordings(root, source, cases[:5], "screen")
            self.assertEqual(len(middle_recordings(root, source, cases[5:10], "screen")), 5)
            save("middle-5", 1, height=0.115)
            with self.assertRaisesRegex(ValueError, "step zero"):
                middle_recordings(root, source, cases[5:10], "screen")
            save("middle-5", 1)
            identities = middle_recordings(root, source, cases, "acceptance")
            results = middle_results([{**case, "pass": i < 18} for i, case in enumerate(cases)], identities)
            self.assertEqual(sum(row["passed"] for row in results.values()), 18)
            self.assertFalse(results["3"]["meets_minimum"])
            save("train", 1)
            with self.assertRaisesRegex(ValueError, "held out"):
                middle_recordings(root, source, cases, "acceptance")
            save("train", 0)
            parent = Path(directory) / "previous" / "round-0001"
            (parent / "starts").mkdir(parents=True)
            (parent / "round.json").write_text('{"runId":"previous","initialization":null}')
            (parent / "data-source.json").write_text(json.dumps(source))
            (parent / "starts" / "train.json").write_text(json.dumps(source["recordings"][1]))
            (root / "round.json").write_text('{"runId":"candidate","initialization":{"parentRunId":"previous"}}')
            with self.assertRaisesRegex(ValueError, "held out"):
                middle_recordings(root, source, cases, "acceptance")

    def test_only_diagnostics_can_relax_the_default_checks(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rules.json"
            path.write_text('{"stand_omega_rad_s":1}')
            self.assertEqual(load_rules(path).stand_omega_rad_s, 1)
            with self.assertRaisesRegex(ValueError, "meet or tighten"):
                load_rules(path, "acceptance")
            path.write_text('{"settle_steps":12}')
            self.assertEqual(load_rules(path, "screen").settle_steps, 12)

    def test_audit_recomputes_progress_and_action_rate_and_reports_first_error(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            config = reward_config(FIXED_REWARD, 0.02)
            (path / "reward-config.json").write_text(json.dumps(config))
            header = {"version": 2, "reward_sha256": config["sha256"], "reward_columns": TERMS}
            row = {
                "step": 1,
                "env": 0,
                "start": "a",
                "transition": {
                    "start_height_m": 0.055,
                    "previous_height_m": 0.055,
                    "previous_progress": 0.0,
                    "progress": 0.1,
                    "action": [0.5, -0.5],
                    "previous_action": [0, 0],
                },
                "inputs": [0.061, 0, 1, 1, 0, 0, 0, 0, 0.1, 0.25],
            }
            raw = [math.exp(-(((0.061 - 0.115) / 0.035) ** 2)), 0.1, 0.25]
            contribution = [value * weight for value, weight in zip(raw, (0.02, 0.004, -0.0004))]
            row.update(raw=raw, contribution=contribution, total=sum(contribution))
            path.joinpath("reward-steps.jsonl").write_text("\n".join(map(json.dumps, (header, row))))
            audited = audit_rewards(path, start_id="a", env=0, first_step=1, last_step=1)
            self.assertEqual(audited["checked_steps"], 1)
            self.assertIsNone(audited["first_mismatch"])
            self.assertEqual(audited["trigger_counts"], dict.fromkeys(TERMS, 1))
            self.assertAlmostEqual(audited["rows"][0]["recomputed"][-1], -0.0001)
            row["inputs"][-1] = 0
            path.joinpath("reward-steps.jsonl").write_text("\n".join(map(json.dumps, (header, row))))
            self.assertEqual(audit_rewards(path)["first_mismatch"]["signal"], "action_rate")

    def test_comparison_marks_missing_unexecuted_and_failed_steps(self):
        sample = {"step": 1, "start": "a", "observation": [0.0] * 61, "action": [0.1] * 14}
        with TemporaryDirectory() as directory:
            left, right = (Path(directory) / name for name in ("left.jsonl", "right.jsonl"))
            left.write_text("\n".join(map(json.dumps, (sample, {**sample, "step": 2}, {**sample, "step": 3}))))
            native = {key: value for key, value in sample.items() if key != "start"}
            record = {"timestamp_ms": 1, "app_session_id": "test", "category": "training.preview", "level": "info"}
            right.write_text(
                "\n".join(
                    map(
                        json.dumps,
                        (
                            {**record, "event": "request", "context": {"startId": "a"}},
                            {**record, "event": "sample", "context": {**native, "action": [0.2] * 14}},
                            {**record, "event": "policy_trace", "category": "policy", "context": None},
                            {
                                **record,
                                "event": "sample",
                                "context": {**native, "step": 3, "lastError": "bad inference"},
                            },
                        ),
                    )
                )
            )
            result = compare_controls(controls(left), controls(right), 1e-6)
        self.assertEqual(result["first_mismatch"]["signal"], "action")
        self.assertEqual(result["rows"][0]["signals"]["actuator_history"]["status"], "missing")
        self.assertEqual(result["rows"][1]["status"], "not_executed")
        self.assertEqual(result["rows"][2]["status"], "replay_error")
        upright = {"feet_only": True, "nonfoot": False, "tilt": 10, "height": 0.11, "omega": 0, "vz": 0}
        self.assertFalse(
            physical_events(
                [upright] * 9,
                True,
                ReplayRules(steps=8, settle_steps=3, stand_by_step=3, final_contact_steps=4, hold_min_m=0.12),
            )["pass"]
        )
