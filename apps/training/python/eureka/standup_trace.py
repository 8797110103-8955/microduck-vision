"""Record the training state used by the reward before any automatic reset."""

import json
import math
import os
from abc import abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
from mjlab.managers.recorder_manager import RecorderTerm, RecorderTermCfg

from eureka.standup_reward import INPUT_COLUMNS, TERMS
from training.runtime import write_snapshot

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    class _TraceEnvironment(ManagerBasedRlEnv):
        _standup_reward_values: torch.Tensor
        _standup_reward_cases: torch.Tensor
        _standup_reward_ends: torch.Tensor
        _standup_reward_inputs: torch.Tensor
        _standup_reward_transition: tuple[torch.Tensor, ...]
        _eureka_reward_trace: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        _eureka_reward_inputs: torch.Tensor
        _eureka_reward_values: torch.Tensor


class StandupTrace(RecorderTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._run_dir = Path(cfg.params["run_dir"])
        self._config = cfg.params["config"]
        self._case_ids = [case["id"] for case in env.cfg.events["recorded_start"].params["starts"]]
        self._count = cfg.params["env_count"]
        self._suffix = "" if int(os.environ.get("WORLD_SIZE", "1")) == 1 else f"-{os.environ['RANK']}"
        self._file = None
        if self._count:
            env.scene["robot"].actuators[0].trace_applied_targets(self._count, env.cfg.decimation)
            self._file = (self._run_dir / f"reward-steps{self._suffix}.jsonl").open("w", encoding="utf-8")
            self._write({"type": "configuration", "reward_sha256": self._config["sha256"], **self.header()})

    @abstractmethod
    def header(self):
        """Return the column names and format version for this recorder."""

    @abstractmethod
    def samples(self):
        """Yield the rows for the last control step."""

    def _write(self, row):
        assert self._file is not None
        self._file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    def record_post_step(self):
        if self._file is None:
            return
        for row in self.samples():
            self._write(row)
        if self._env.common_step_counter % 24 == 0:
            self._file.flush()

    def close(self):
        if self._file is not None:
            self._file.close()
        reset_counts = getattr(self._env, "_standup_reset_counts", None)
        if reset_counts is not None:
            write_snapshot(
                self._run_dir / f"reset-counts{self._suffix}.json",
                dict(zip(self._case_ids, reset_counts.tolist(), strict=True)),
            )

    @staticmethod
    def _finite(values):
        return [
            StandupTrace._finite(value) if isinstance(value, list) else value if math.isfinite(value) else None
            for value in values
        ]


class StandupRewardTrace(StandupTrace):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._weights = torch.tensor(
            [self._config["parameters"][f"{name}_weight"] for name in TERMS], device=env.device
        )

    def header(self):
        return {"input_columns": INPUT_COLUMNS, "reward_columns": TERMS, "version": 2}

    def samples(self):
        env = cast("_TraceEnvironment", self._env)
        count = self._count
        raw_terms = env._standup_reward_values[:count]
        contributions = (raw_terms * self._weights * env.step_dt).nan_to_num(nan=0, posinf=0, neginf=0)
        values = torch.cat(
            (
                env._standup_reward_cases[:, None],
                env._standup_reward_ends[:, None],
                env._standup_reward_inputs,
                raw_terms,
                contributions,
                env.reward_buf[:count, None],
            ),
            dim=-1,
        ).tolist()
        transition, progress, action, previous_action, observation, actuator_history = (
            self._finite(signal.tolist()) for signal in env._standup_reward_transition
        )
        for index, (case, ended, *numbers) in enumerate(values):
            inputs = numbers[: len(INPUT_COLUMNS)]
            raw = numbers[len(INPUT_COLUMNS) :][: len(TERMS)]
            contribution = numbers[-1 - len(TERMS) : -1]
            yield {
                "type": "step",
                "step": env.common_step_counter,
                "env": index,
                "start": self._case_ids[int(case)],
                "ended": bool(ended),
                "transition": {
                    "start_height_m": transition[index][0],
                    "previous_height_m": transition[index][1],
                    "previous_progress": transition[index][2],
                    "progress": progress[index],
                    "action": action[index],
                    "previous_action": previous_action[index],
                },
                "observation": observation[index],
                "contactFlags": inputs[2:5],
                "actuatorHistory": actuator_history[index],
                "inputs": [value if math.isfinite(value) else None for value in inputs],
                "raw": [value if math.isfinite(value) else None for value in raw],
                "contribution": contribution,
                "total": numbers[-1],
            }


class ProgramRewardTrace(StandupTrace):
    def header(self):
        return {"input_columns": self._config["signals"], "reward_columns": self._config["terms"], "version": 3}

    def samples(self):
        env = cast("_TraceEnvironment", self._env)
        count = self._count
        cases, ended, observation, action, applied = env._eureka_reward_trace
        values = torch.cat(
            (
                cases[:, None],
                ended[:, None],
                env._eureka_reward_inputs[:count],
                env._eureka_reward_values[:count],
                env.reward_buf[:count, None],
            ),
            dim=1,
        ).tolist()
        observations, actions, history = (self._finite(value.tolist()) for value in (observation, action, applied))
        columns = len(self._config["signals"])
        feet = [self._config["signals"].index(name) for name in ("left_sole", "right_sole", "other_ground_contact")]
        for index, (case, ended, *numbers) in enumerate(values):
            inputs, raw, total = numbers[:columns], numbers[columns:-1], numbers[-1]
            yield {
                "type": "step",
                "step": env.common_step_counter,
                "env": index,
                "start": self._case_ids[int(case)],
                "ended": bool(ended),
                "inputs": self._finite(inputs),
                "raw": raw,
                "contribution": [part * self._config["step_dt_s"] for part in raw],
                "total": total,
                "observation": observations[index],
                "action": actions[index],
                "actuatorHistory": history[index],
                "contactFlags": [bool(inputs[i]) for i in feet],
            }


def install_trace(cfg, run_dir, config, count):
    trace = ProgramRewardTrace if config.get("kind") == "python" else StandupRewardTrace
    cfg.recorders["standup_reward_trace"] = RecorderTermCfg(
        func=trace,
        params={"run_dir": str(run_dir), "config": config, "env_count": count},
    )
