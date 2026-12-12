import math
import unittest

from eureka.validation.startup_review import walking_metrics


def trajectory():
    return [
        {
            "step": step,
            "trunkPosition": [-0.002 * step, 0, 0.115],
            "yaw": math.pi,
            "tiltDeg": 3,
            "contactFlags": [step // 10 % 2 == 0, step // 10 % 2 == 1, False],
        }
        for step in range(101)
    ]


class StartupReviewTests(unittest.TestCase):
    def test_walk_after_turning_is_visible_in_both_coordinate_frames(self):
        result = walking_metrics(trajectory(), 0)
        self.assertTrue(result["pass"])
        self.assertAlmostEqual(result["mean_forward_m_s"], 0.1)
        self.assertAlmostEqual(result["start_frame_displacement_m"][0], -0.2)
        self.assertAlmostEqual(result["final_heading_change_deg"], 180)

    def test_sliding_and_transient_contacts_do_not_count_as_walking(self):
        rows = trajectory()
        for row in rows:
            row["contactFlags"] = [row["step"] % 2 == 0, row["step"] % 2 == 1, False]
        self.assertEqual(walking_metrics(rows, 0)["failed_checks"], ["insufficient_alternating_support"])

    def test_contact_or_stopped_stepping_at_the_end_fails(self):
        rows = trajectory()
        for row in rows[65:]:
            row["contactFlags"] = [True, True, row["step"] == 98]
        result = walking_metrics(rows, 0)
        self.assertEqual(result["first_bad_posture_step"], 98)
        self.assertEqual(result["failed_checks"], ["posture_or_body_contact", "stopped_stepping"])
