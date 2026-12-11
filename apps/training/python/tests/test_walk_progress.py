import unittest

import torch

from eureka.walk_progress import WalkProgress
from eureka.startup_phase import FirstSupportTransfer, RISING, STEPPING, WALKING, StartupPhase


class WalkProgressTests(unittest.TestCase):
    def test_first_support_transfer_tracks_either_foot_and_resets_per_episode(self):
        transfer = FirstSupportTransfer(torch.zeros(2))
        for step, left, right, expected in (
            ([1, 1], [0.5, 0.5], [0.5, 0.5], [False, False]),
            ([2, 2], [0.8, 0.0], [0.0, 0.8], [True, True]),
            ([3, 3], [0.2, 0.0], [0.0, 0.0], [True, True]),
            ([4, 4], [0.4, 0.2], [0.2, 0.4], [False, False]),
            ([1, 5], [0.8, 0.8], [0.0, 0.0], [True, False]),
        ):
            result = transfer.observe(torch.tensor(step), torch.tensor(left), torch.tensor(right))
            self.assertEqual(result.tolist(), expected)

    def test_startup_phase_requires_support_steps_and_forward_progress(self):
        phase = StartupPhase(torch.zeros(2), 0.02)
        for tick in range(1, 43):
            supported = torch.tensor([True, True])
            left = torch.tensor([tick // 6 % 2 == 0] * 2)
            state = phase.observe(torch.full((2,), tick), supported, left, ~left, torch.tensor([0.12, 0.0]))
            if tick == 4:
                self.assertEqual(state.tolist(), [RISING, RISING])
            if tick == 5:
                self.assertEqual(state.tolist(), [STEPPING, STEPPING])
        self.assertEqual(state.tolist(), [WALKING, STEPPING])
        state = phase.observe(torch.tensor([1, 43]), supported, left, ~left, torch.tensor([0.12, 0.0]))
        self.assertEqual(state.tolist(), [RISING, STEPPING])
        for tick in range(44, 49):
            state = phase.observe(torch.tensor([1, tick]), torch.zeros(2, dtype=torch.bool), left, ~left,
                                  torch.zeros(2))
        self.assertEqual(state.tolist(), [RISING, RISING])

    def test_complete_walk_requires_healthy_tail_speed_and_foot_switches(self):
        height = torch.full((4,), 0.115)
        tilt = torch.zeros_like(height)
        forward = torch.tensor([0.12, 0.12, 0.12, 0.03])
        progress = WalkProgress(height, 0.02)

        for step in range(1, 251):
            left = torch.tensor([step // 10 % 2 == 0] * 4)
            right = ~left
            left[2] = True
            right[2] = True
            other = torch.tensor([False, step == 151, False, False])
            _, _, complete = progress.observe(torch.full((4,), step), 250, height, tilt, left, right, other, forward)
            if step < 250:
                self.assertFalse(bool(complete.any()))

        self.assertEqual(complete.tolist(), [True, False, False, False])
        _, regained, _ = progress.observe(torch.tensor([1, 250, 250, 250]), 250,
                                          torch.full((4,), 0.06), tilt, left, right, ~other, forward)
        self.assertEqual(regained.tolist(), [False, True, True, True])

    def test_one_tick_contacts_do_not_count_as_alternating_support(self):
        height = torch.tensor([0.115])
        tilt = torch.zeros_like(height)
        forward = torch.tensor([0.12])
        progress = WalkProgress(height, 0.02)
        for step in range(1, 251):
            left = torch.tensor([step % 2 == 0])
            switch, _, complete = progress.observe(torch.tensor([step]), 250, height, tilt, left, ~left,
                                                   torch.tensor([False]), forward)
            self.assertFalse(bool(switch[0]))
        self.assertFalse(bool(complete[0]))
