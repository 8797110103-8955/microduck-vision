import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from eureka.validation.round_gate import (
    freeze,
    load_for_attempt,
    ratio,
    save,
    summarize,
    verify_attempt_cases,
)
from eureka.validation.standup_review import POSES, read

CRITERIA = {
    "minimum_pass_fraction": 0.9,
    "forward_m_s": 0.25,
    "ramp_steps": 1,
    "groups": {"low-b": {"max_abs_final_heading_deg": 90, "max_last_nonfoot_contact_step": 41}},
}


def fixtures(root):
    starts = root / "starts"
    starts.mkdir()
    cases = {group: [f"{group}-{i}" for i in range(10)] for group in POSES}
    records = [case for group in POSES for case in cases[group]]
    for index, case in enumerate(records):
        save(starts / f"{case}.json", {"recordingId": "test", "mcapSha256": "a" * 64, "segment": 0, "tick": index})
    path = root / "cases.json"
    save(path, cases)
    save(root / "data-source.json", {"previewStarts": [{"id": case} for case in records]})
    return path


def replay_rows(plan):
    return [
        {
            **source,
            "group": group,
            "start_id": case,
            "pass": True,
            "failed_checks": [],
            "command_m_s": 0.25,
            "ramp_steps": 1,
            "final_heading_change_deg": -45.0,
            "last_nonfoot_contact_step": 35,
            "mean_forward_m_s": 0.14,
            "support_switches": 8,
        }
        for group, cases in plan["cases"].items()
        for case, source in cases.items()
    ]


class EurekaRoundGateTests(unittest.TestCase):
    def test_failed_attempt_allows_retry_but_does_not_open_next_round(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ledger, cases = root / "ledger", fixtures(root)
            path = freeze(ledger, 4, CRITERIA, cases, root)
            snapshot = load_for_attempt(path, 0.25)
            self.assertEqual(snapshot["plan"]["round"], 4)
            verify_attempt_cases(root, snapshot["plan"])
            with self.assertRaisesRegex(ValueError, "command differs"):
                load_for_attempt(path, 0.15)
            with self.assertRaisesRegex(ValueError, "already frozen"):
                freeze(ledger, 4, {**CRITERIA, "minimum_pass_fraction": 0.8}, cases, root)

            plan = snapshot["plan"]
            rows = replay_rows(plan)
            for row in rows:
                if row["group"] == "low-b":
                    row["final_heading_change_deg"] = 124.0
            failure = summarize(rows, plan)
            self.assertEqual(failure["walking"], ratio(40, 40))
            self.assertEqual(failure["expectations_met"], ratio(30, 40))
            self.assertEqual(failure["groups"]["low-b"]["median_abs_final_heading_deg"], 124.0)
            self.assertEqual(failure["outcome"], "failed")
            save(path.parent / "attempts/run-a.json", {**failure, "round": 4, "plan_sha256": plan["sha256"]})
            with self.assertRaisesRegex(ValueError, "retry that round"):
                freeze(ledger, 5, CRITERIA, cases, root)
            self.assertEqual(load_for_attempt(path, 0.25), snapshot)

            retry = replay_rows(plan)
            retry[-1]["pass"] = False
            retry[-1]["failed_checks"] = ["insufficient_forward_speed"]
            success = summarize(retry, plan)
            self.assertEqual(success["groups"]["standing"]["expectations_met"], ratio(9, 10))
            self.assertEqual(success["outcome"], "passed")
            save(path.parent / "attempts/run-b.json", {**success, "round": 4, "plan_sha256": plan["sha256"]})
            with self.assertRaisesRegex(ValueError, "registered passing acceptance"):
                freeze(ledger, 5, CRITERIA, cases, root)
            save(
                path.parent / "attempts/run-c-acceptance.json",
                {
                    **success,
                    "round": 4,
                    "plan_sha256": plan["sha256"],
                    "stage": "acceptance",
                    "status": "complete",
                },
            )
            self.assertTrue(freeze(ledger, 5, CRITERIA, cases, root).is_file())

    def test_missing_cases_count_in_denominator_and_overall_cannot_hide_group_failure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = read(freeze(root / "ledger", 1, CRITERIA, fixtures(root), root))
            rows = [row for row in replay_rows(plan) if row["start_id"] not in {"low-b-0", "low-b-1"}]
            result = summarize(rows, plan)
            self.assertEqual(result["expectations_met"], ratio(38, 40))
            self.assertEqual(result["groups"]["low-b"]["expectations_met"], ratio(8, 10))
            self.assertEqual(result["groups"]["low-b"]["failed_cases"]["low-b-0"], ["missing_replay"])
            self.assertEqual(result["outcome"], "failed")
            rows[0]["tick"] += 1
            with self.assertRaisesRegex(ValueError, "frozen round plan"):
                summarize(rows, plan)
