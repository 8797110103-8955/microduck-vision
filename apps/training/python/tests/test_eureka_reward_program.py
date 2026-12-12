import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from eureka.rewards import REWARD_ROOT, REWARDS, select_registered_reward
from eureka.standup_program import (
    BODY_ACTION_DELTA_SIGNALS,
    BODY_ACTION_REGIONS,
    LAUNCH_ACTION_SIGNALS,
    SIGNALS,
    SOURCE_FILE,
    START_HEADING_SIGNALS,
    SUPPORT_TRANSFER_SIGNALS,
    body_action_channels,
    compute_terms,
    load_snapshot,
    root_heading,
    round_reward,
    select_reward,
)
from eureka.validation.standup_review import audit_rewards, program_reward_sample

CANDIDATE = REWARD_ROOT / "batch_012" / "launch_transfer.py"


class EurekaRewardProgramTests(unittest.TestCase):
    def test_registered_presets_snapshot_and_evaluate_with_their_registered_inputs(self):
        for reward_id in REWARDS:
            with self.subTest(reward=reward_id), TemporaryDirectory() as directory:
                round_dir = Path(directory)
                selected = select_registered_reward(reward_id, 0.02, startup_forward_m_s=None)
                selected.snapshot(round_dir)
                config = round_reward(round_dir).configuration
                self.assertEqual(config["reward"], reward_id)
                self.assertEqual(config["startup_forward_m_s"], 0.25)
                selected.snapshot(round_dir)
                row = torch.zeros((1, len(config["signals"])))
                for signal, value in {"start_height_m": 0.06, "episode_step": 5, "left_sole": 1}.items():
                    if signal in config["signals"]:
                        row[0, config["signals"].index(signal)] = value
                evaluate = load_snapshot(round_dir, config)
                result = compute_terms(evaluate, config["terms"], row, config["parameters"], config["signals"])
                self.assertEqual(result.shape, (1, len(config["terms"])))

    def test_batch_030_reward_runs_as_a_single_file(self):
        source = REWARD_ROOT / "batch_030" / "reward.py"
        selected = select_reward(source, 0.02, startup_forward_m_s=0.25)
        config = selected.configuration
        with TemporaryDirectory() as directory:
            round_dir = Path(directory)
            selected.snapshot(round_dir)
            evaluate = load_snapshot(round_dir, config)
            row = torch.zeros((1, len(config["signals"])))
            for signal, value in {"start_height_m": 0.087, "episode_step": 5, "left_sole": 1}.items():
                row[0, config["signals"].index(signal)] = value
            terms = compute_terms(evaluate, config["terms"], row, config["parameters"], config["signals"])
        self.assertEqual(config["parameters"], {})
        self.assertLess(terms[0, config["terms"].index("middle_rise_ankle_reference")], 0)

    def test_batch_033_scores_loaded_seated_lift_before_speed_tracking(self):
        seated = {
            "start_height_m": 0.059,
            "height_m": 0.085,
            "previous_height_m": 0.081,
            "episode_step": 5,
            "left_sole": 1,
            "right_sole": 1,
            "left_sole_load_ratio": 0.4,
            "right_sole_load_ratio": 0.4,
            "start_forward_m_s": 0.18,
            "command_forward_m_s": 0.25,
            "heading_alignment": 1,
        }
        cases = {
            "bearing": {**seated, "other_ground_contact": 1},
            "light_load": {**seated, "left_sole_load_ratio": 0.1, "right_sole_load_ratio": 0.1},
            "unplanted": {**seated, "left_sole": 0, "right_sole": 0},
            "stationary": {**seated, "previous_height_m": 0.085},
            "descending": {**seated, "previous_height_m": 0.089},
            "capped": {**seated, "previous_height_m": 0.079},
            "more_load_and_speed": {**seated, "previous_height_m": 0.065, "right_sole_load_ratio": 1},
            "before_recovery": seated,
            "after_recovery": {**seated, "height_m": 0.10, "regained_support": 1},
            "stepping": {**seated, "height_m": 0.11, "regained_support": 1, "startup_phase": 1},
            "walking": {**seated, "height_m": 0.115, "regained_support": 1, "startup_phase": 2},
            "crouch": {**seated, "start_height_m": 0.047},
            "middle": {**seated, "start_height_m": 0.087},
            "standing": {**seated, "start_height_m": 0.115},
        }
        results = []
        with TemporaryDirectory() as directory:
            for reward_id in ("032-middle-ankle", "033-seated-load-transfer"):
                round_dir = Path(directory) / reward_id
                selected = select_registered_reward(reward_id, 0.02, startup_forward_m_s=0.25)
                selected.snapshot(round_dir)
                config = round_reward(round_dir).configuration
                if reward_id.startswith("033"):
                    self.assertEqual(tuple(config["signals"][-3:]), SUPPORT_TRANSFER_SIGNALS)
                inputs = torch.tensor([[case.get(name, 0.0) for name in config["signals"]] for case in cases.values()])
                evaluate = load_snapshot(round_dir, config)
                values = compute_terms(evaluate, config["terms"], inputs, config["parameters"], config["signals"])
                results.append(dict(zip(cases, values, strict=True)))
        before, after = results
        transfer = config["terms"].index("seated_support_transfer")
        forward = config["terms"].index("forward_tracking")
        self.assertEqual(before["bearing"][transfer], 0)
        self.assertGreater(after["bearing"][transfer], 0)
        self.assertLess(after["descending"][transfer], 0)
        for case in ("light_load", "unplanted", "stationary"):
            self.assertEqual(after[case][transfer], 0)
        torch.testing.assert_close(after["capped"][transfer], after["more_load_and_speed"][transfer])
        self.assertGreater(before["before_recovery"][forward], 0)
        self.assertEqual(after["before_recovery"][forward], 0)
        for case in ("after_recovery", "stepping", "walking", "crouch", "middle", "standing"):
            torch.testing.assert_close(before[case], after[case], rtol=0, atol=0)

    def test_post_support_scores_reward_forward_heading_recovery_and_charge_drift(self):
        source = REWARD_ROOT / "batch_029" / "phase_scored_startup.py"
        selection = select_reward(source, 0.02, startup_forward_m_s=0.25)
        cfg = selection.configuration
        terms, cols = cfg["terms"], cfg["signals"]
        with TemporaryDirectory() as directory:
            run = Path(directory)
            selection.snapshot(run)
            evaluate = load_snapshot(run, cfg)
            inputs = torch.zeros((5, len(cols)))
            inputs[:, cols.index("startup_phase")] = torch.tensor([0, 1, 1, 2, 2])
            inputs[:, cols.index("height_m")] = 0.115
            inputs[:, cols.index("start_forward_m_s")] = torch.tensor([0.12, 0.12, 0.0, 0.12, 0.12])
            inputs[:, cols.index("command_forward_m_s")] = 0.25
            inputs[:, cols.index("start_heading_error_rad")] = torch.tensor([0.2, 0.2, 0.2, 0.3, 0.2])
            inputs[:, cols.index("previous_start_heading_error_rad")] = torch.tensor([0.3, 0.3, 0.3, 0.2, 0.3])
            inputs[4, cols.index("start_lateral_m_s")] = 0.16
            scored = dict(
                zip(
                    terms,
                    compute_terms(
                        evaluate,
                        terms,
                        inputs,
                        {
                            "rise_actions": [[0.0] * 14],
                            "crouch_actions": [[0.0] * 14],
                        },
                        cols,
                    ).T,
                    strict=True,
                )
            )
        torch.testing.assert_close(scored["stepping_heading_recovery"], torch.tensor([0.0, 0.75, 0.0, 0.0, 0.0]))
        torch.testing.assert_close(scored["walking_heading_recovery"], torch.tensor([0.0, 0.0, 0.0, -0.45, 0.45]))
        self.assertGreater(scored["stepping_forward"][1], 0)
        self.assertEqual(scored["stepping_forward"][2], 0)
        self.assertGreater(scored["walking_forward"][3], scored["walking_forward"][4])

    def test_body_action_signals_follow_joint_names_and_phase(self):
        reverse_names = tuple(reversed([name for region in BODY_ACTION_REGIONS.values() for name in region]))
        self.assertEqual(body_action_channels(reverse_names), ((13, 12, 11, 10, 9), (8, 7, 6, 5, 4), (3, 2, 1, 0)))
        with self.assertRaisesRegex(ValueError, "XL330 policy joints"):
            body_action_channels(reverse_names[:-1] + (reverse_names[0],))

        source = REWARD_ROOT / "batch_020" / "regional_action_control.py"
        selected = select_reward(source, 0.02, startup_forward_m_s=0.25)
        columns = selected.configuration["signals"]
        terms = selected.configuration["terms"]
        self.assertEqual(tuple(columns[-3:]), BODY_ACTION_DELTA_SIGNALS)
        inputs = torch.zeros(4, len(columns))
        inputs[:, columns.index("start_height_m")] = torch.tensor([0.06, 0.06, 0.06, 0.11])
        inputs[1:3, columns.index("regained_support")] = 1
        inputs[1, columns.index("left_sole")] = inputs[2, columns.index("right_sole")] = 1
        inputs[:, -3:] = torch.tensor([0.04, 0.04, 0.02])
        with TemporaryDirectory() as directory:
            run = Path(directory)
            selected.snapshot(run)
            evaluate = load_snapshot(run, selected.configuration)
            result = compute_terms(
                evaluate,
                terms,
                inputs,
                {
                    "rise_actions": [[0.0] * 14],
                    "crouch_actions": [[0.0] * 14],
                },
                columns,
            )
        controls = result[:, terms.index("left_leg_action_control") : terms.index("head_neck_action_control") + 1]
        torch.testing.assert_close(
            controls,
            torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [-0.0108, 0.0, -0.01071],
                    [0.0, -0.0108, -0.01071],
                    [0.0, 0.0, 0.0],
                ]
            ),
        )

    def test_launch_guide_uses_traced_actions_only_for_the_first_five_low_seat_steps(self):
        source = REWARD_ROOT / "batch_012" / "teacher_launch.py"
        selected = select_reward(source, 0.02, startup_forward_m_s=0.25)
        columns = selected.configuration["signals"]
        self.assertEqual(tuple(columns[-len(LAUNCH_ACTION_SIGNALS) :]), LAUNCH_ACTION_SIGNALS)
        with TemporaryDirectory() as directory:
            run = Path(directory)
            selected.snapshot(run)
            evaluate = load_snapshot(run, selected.configuration)
            inputs = torch.zeros(3, len(columns))
            inputs[:, columns.index("start_height_m")] = torch.tensor([0.06, 0.06, 0.1])
            inputs[:, columns.index("episode_step")] = torch.tensor([1, 6, 1])
            inputs[:, columns.index("launch_action_0")] = 1
            terms = selected.configuration["terms"]
            result = compute_terms(evaluate, terms, inputs, {"launch_guide": [[0.0] * 14] * 5}, columns)
            torch.testing.assert_close(result[:, terms.index("early_action_guide")], torch.tensor([-3 / 14, 0, 0]))

    def test_candidate_can_opt_into_recorded_forward_direction(self):
        source = REWARD_ROOT / "batch_012" / "launch_heading.py"
        selected = select_reward(source, 0.02, startup_forward_m_s=0.25)
        columns = selected.configuration["signals"]
        self.assertEqual(tuple(columns[-2:]), START_HEADING_SIGNALS)
        with TemporaryDirectory() as directory:
            run = Path(directory)
            selected.snapshot(run)
            evaluate = load_snapshot(run, selected.configuration)
            inputs = torch.zeros(2, len(columns))
            inputs[:, columns.index("start_height_m")] = 0.06
            inputs[:, columns.index("heading_alignment")] = torch.tensor([1.0, -1.0])
            terms = selected.configuration["terms"]
            result = compute_terms(evaluate, terms, inputs, {}, columns)
            self.assertEqual(result[:, terms.index("start_heading")].tolist(), [0.0, -2.0])
        half = 2**-0.5
        headings = root_heading(torch.tensor([[1.0, 0, 0, 0], [half, 0, 0, half]], dtype=torch.float64))
        torch.testing.assert_close(headings, torch.tensor([0.0, torch.pi / 2], dtype=torch.float64))

    def test_python_candidate_is_reproduced_from_the_round_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            module = root / "candidate.py"
            source = CANDIDATE.read_bytes()
            module.write_bytes(source)
            request = root / "request.json"
            request.write_text(
                json.dumps({"module": module.name, "parameters": {"foot_support": 1.0}}), encoding="utf-8"
            )
            run = root / "round"
            selected = select_reward(request, 0.02, startup_forward_m_s=0.25)
            selected.snapshot(run)
            self.assertEqual(select_reward(module, 0.02, startup_forward_m_s=0.25).configuration["parameters"], {})
            module.write_bytes(source + b"\n# Different source after describe.\n")
            with self.assertRaisesRegex(ValueError, "changed between describe and run"):
                select_reward(request, 0.02, startup_forward_m_s=0.25).snapshot(run)

            config = selected.configuration
            header = {
                "version": 3,
                "reward_sha256": config["sha256"],
                "reward_columns": config["terms"],
                "input_columns": config["signals"],
            }
            signals = {"action_delta_squared": 0.5, "command_forward_m_s": 0.25, "walking_complete": 1}
            inputs = [signals.get(field, 0) for field in config["signals"]]
            raw = [0.0] * len(config["terms"])
            action_change = config["terms"].index("action_change")
            completion = config["terms"].index("complete_walk")
            raw[action_change] = -0.01
            raw[completion] = 80.0
            total = (torch.tensor(raw, dtype=torch.float32) * 0.02).sum().item()
            row = {
                "step": 1,
                "env": 0,
                "start": "test",
                "inputs": inputs,
                "raw": raw,
                "contribution": [value * 0.02 for value in raw],
                "total": total,
            }
            trace = run / "reward-steps.jsonl"
            trace.write_text("\n".join(map(json.dumps, (header, row))), encoding="utf-8")
            self.assertIsNone(audit_rewards(run)["first_mismatch"])
            row["raw"][action_change] = 0.25
            trace.write_text("\n".join(map(json.dumps, (header, row))), encoding="utf-8")
            self.assertEqual(audit_rewards(run)["first_mismatch"]["signal"], "raw")
            row["raw"][action_change] = -0.01
            row["contribution"][action_change] += 1e-8
            trace.write_text("\n".join(map(json.dumps, (header, row))), encoding="utf-8")
            self.assertEqual(audit_rewards(run)["first_mismatch"]["signal"], "contribution")
            row["contribution"][action_change] = raw[action_change] * 0.02
            row["total"] += 1e-8
            trace.write_text("\n".join(map(json.dumps, (header, row))), encoding="utf-8")
            self.assertEqual(audit_rewards(run)["first_mismatch"]["signal"], "total")
            (run / SOURCE_FILE).write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                audit_rewards(run)

    def test_each_term_must_return_one_finite_value_per_environment(self):
        inputs = torch.zeros((2, len(SIGNALS)))
        with self.assertRaisesRegex(ValueError, "one tensor value per environment"):
            compute_terms(lambda _signals, _params: {"x": torch.zeros(1)}, ["x"], inputs, {})
        with self.assertRaisesRegex(ValueError, "non-finite"):
            compute_terms(lambda _signals, _params: {"x": torch.full((2,), torch.inf)}, ["x"], inputs, {})

    def test_replay_totals_accumulate_completion_bonus_in_float32(self):
        recorded = [
            0.011914968490600586,
            0.44273126125335693,
            1.182260513305664,
            0.0,
            0.0,
            -9.46759755606763e-05,
            80.0,
            -0.0006265573319979012,
            0.0,
        ]
        rates = recorded.copy()
        rates[2] = 1.182260274887085
        terms = [str(i) for i in range(len(rates))]
        config = {"step_dt_s": 0.02, "terms": terms, "parameters": {}, "signals": SIGNALS}

        def evaluate(signals, parameters):
            return {name: torch.full_like(signals["height_m"], rate) for name, rate in zip(terms, rates, strict=True)}

        contributions = [rate * config["step_dt_s"] for rate in recorded]
        row = {
            "inputs": [0] * len(SIGNALS),
            "raw": recorded,
            "contribution": contributions,
            "total": 1.6327236890792847,
        }
        _, recomputed, total, checks = program_reward_sample(row, config, evaluate)
        self.assertNotEqual(recomputed, contributions)
        self.assertEqual(total, 1.6327235698699951)
        self.assertEqual(
            checks,
            (("contribution", contributions, contributions, 0.0), ("total", [row["total"]], [row["total"]], 0.0)),
        )
