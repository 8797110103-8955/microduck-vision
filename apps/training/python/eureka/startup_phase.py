"""Recognize supported first steps and steady walking from physical observations."""

from eureka.walk_progress import MIN_FORWARD_M_S

RISING, STEPPING, WALKING = range(3)


class FirstSupportTransfer:
    """Track the first single-support interval until the other foot takes load."""

    def __init__(self, template):
        import torch

        self.support = torch.zeros_like(template, dtype=torch.long)

    def observe(self, step, left_load, right_load):
        self.support.masked_fill_(step == 1, 0)
        unloaded = 0.15
        waiting = self.support == 0
        self.support.masked_fill_(waiting & (left_load >= 0.50) & (right_load < unloaded), 1)
        self.support.masked_fill_(waiting & (right_load >= 0.50) & (left_load < unloaded), -1)
        transferred = ((self.support == 1) & (right_load >= unloaded)) | (
            (self.support == -1) & (left_load >= unloaded)
        )
        self.support.masked_fill_(transferred, 2)
        return (self.support == 1) | (self.support == -1)


class StartupPhase:
    def __init__(self, template, dt):
        import torch

        self.phase = torch.zeros_like(template, dtype=torch.long)
        self.support_steps = torch.zeros_like(self.phase)
        self.unsupported_steps = torch.zeros_like(self.phase)
        self.foot = torch.zeros_like(self.phase)
        self.foot_steps = torch.zeros_like(self.phase)
        self.confirmed_foot = torch.zeros_like(self.phase)
        self.switches = torch.zeros_like(self.phase)
        self.last_switch = torch.zeros_like(self.phase)
        self.slow_steps = torch.zeros_like(self.phase)
        self.speed_samples = torch.zeros_like(self.phase)
        self.stable_steps = max(1, round(0.10 / dt))
        self.switch_timeout = max(1, round(0.50 / dt))
        self.stop_steps = max(1, round(0.20 / dt))
        self.speed_window = max(1, round(0.16 / dt))
        self.speed_history = template.new_zeros((len(template), self.speed_window))

    def observe(self, step, supported, left, right, forward):
        first = step == 1
        for field in (self.phase, self.support_steps, self.unsupported_steps):
            field.masked_fill_(first, 0)
        self.support_steps.masked_fill_(~supported, 0)
        self.support_steps.add_(supported)
        self.unsupported_steps.masked_fill_(supported, 0)
        self.unsupported_steps.add_(~supported)
        self.phase.masked_fill_(self.unsupported_steps >= self.stable_steps, RISING)
        self.phase.masked_fill_((self.phase == RISING) & (self.support_steps >= self.stable_steps), STEPPING)

        rising = self.phase == RISING
        clear_history = rising | first
        for field in (
            self.foot,
            self.foot_steps,
            self.confirmed_foot,
            self.switches,
            self.last_switch,
            self.slow_steps,
            self.speed_samples,
        ):
            field.masked_fill_(clear_history, 0)
        self.speed_history.masked_fill_(clear_history[:, None], 0)
        speed_slot = ((step - 1) % self.speed_window)[:, None]
        self.speed_history.scatter_(1, speed_slot, forward.masked_fill(rising, 0)[:, None])
        self.speed_samples.add_(~rising).clamp_max_(self.speed_window)
        average_speed = self.speed_history.mean(dim=1)
        full_window = self.speed_samples == self.speed_window

        foot = (left.long() - right.long()).masked_fill(~supported | rising, 0)
        self.foot_steps.masked_fill_((foot != self.foot) | (foot == 0), 0)
        self.foot_steps.add_(foot != 0)
        self.foot.copy_(foot)
        confirmed = self.foot_steps == 2
        switched = confirmed & (self.confirmed_foot != 0) & (self.confirmed_foot != foot)
        self.confirmed_foot.copy_(foot.where(confirmed, self.confirmed_foot))
        self.switches.masked_fill_(step - self.last_switch > self.switch_timeout, 0).add_(switched)
        self.last_switch.copy_(step.where(switched, self.last_switch))

        slow = full_window & (average_speed < MIN_FORWARD_M_S / 2)
        self.slow_steps.masked_fill_(~slow, 0).add_(slow)
        stopped = (step - self.last_switch > self.switch_timeout) | (self.slow_steps >= self.stop_steps)
        dropped = (self.phase == WALKING) & stopped
        self.phase.masked_fill_(dropped, STEPPING)
        self.switches.masked_fill_(dropped, 0)
        steady = full_window & (average_speed >= MIN_FORWARD_M_S) & (self.switches >= 2)
        self.phase.masked_fill_((self.phase == STEPPING) & steady, WALKING)
        return self.phase
