"""Summarize crouch heading for checkpoint selection and regression review."""

from statistics import median


def crouch_heading(report):
    cases = [row for row in report["replays"] if row["group"] == "low-a"]
    expected = report["groups"]["low-a"]["expectations_met"]["total"]
    if not expected or len(cases) != expected or len({row["start_id"] for row in cases}) != expected:
        raise ValueError("crouch heading review needs every registered case exactly once")
    end_heading = [abs(row["final_heading_change_deg"]) for row in cases]
    return {
        "worst_abs_final_heading_deg": max(end_heading),
        "median_abs_final_heading_deg": median(end_heading),
    }
