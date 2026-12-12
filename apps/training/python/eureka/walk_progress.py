"""Track startup gait events from the training environment before reset."""

import math

WALK_SIGNALS = ("alternating_support", "regained_support", "walking_complete")
TAIL_SECONDS = 2
MIN_HEIGHT_M = 0.095
MAX_TILT_RAD = math.radians(25)
MIN_FORWARD_M_S = 0.08


class WalkProgress:
    def __init__(self, template, dt):
        import torch

        self.foot = torch.zeros_like(template, dtype=torch.long)
        self.streak = torch.zeros_like(self.foot)
        self.last_foot = torch.zeros_like(self.foot)
        self.regained = torch.zeros_like(template, dtype=torch.bool)
        self.steps_healthy = torch.zeros_like(self.foot)
        self.tail_switches = torch.zeros_like(self.foot)
        self.last_tail_switch = torch.zeros_like(self.foot)
        self.tail_forward_sum = torch.zeros_like(template)
        self.tail_steps = round(TAIL_SECONDS / dt)
        self.max_steps_since_switch = round(0.5 / dt)

    def observe(self, step, horizon, height, tilt, left, right, other, forward):
        first = step == 1
        tail = step > horizon - self.tail_steps
        first_tail = step == horizon - self.tail_steps + 1
        reset_support = first | first_tail
        for field in (self.foot, self.streak, self.last_foot):
            field.masked_fill_(reset_support, 0)
        for field in (
            self.regained,
            self.steps_healthy,
            self.tail_switches,
            self.last_tail_switch,
            self.tail_forward_sum,
        ):
            field.masked_fill_(first, 0)

        sole = left.long() - right.long()
        self.streak.masked_fill_((sole != self.foot) | (sole == 0), 0)
        self.streak.add_(sole != 0)
        self.foot.copy_(sole)
        confirmed = self.streak == 2
        switched = confirmed & (self.last_foot != 0) & (self.last_foot != sole)
        self.last_foot.copy_(sole.where(confirmed, self.last_foot))

        healthy = (height >= MIN_HEIGHT_M) & (tilt <= MAX_TILT_RAD) & ~other
        self.regained.logical_or_(healthy & (left | right))
        self.steps_healthy.add_(tail & healthy)
        self.tail_switches.add_(tail & switched)
        self.last_tail_switch.copy_(step.where(tail & switched, self.last_tail_switch))
        self.tail_forward_sum.add_(forward.where(tail, 0.0))
        complete = (
            (step >= horizon)
            & (self.steps_healthy == self.tail_steps)
            & (self.tail_switches >= 3)
            & (step - self.last_tail_switch <= self.max_steps_since_switch)
            & (self.tail_forward_sum >= self.tail_steps * MIN_FORWARD_M_S)
        )
        return switched, self.regained, complete
