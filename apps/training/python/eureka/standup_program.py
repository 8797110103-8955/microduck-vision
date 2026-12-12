"""Load and snapshot single-file Eureka rewards with replayable inputs."""

import hashlib
import inspect
import json
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import ModuleType

from eureka.standup_reward import FIXED_REWARD, RewardRecipe, parse_recipe, reward_config
from eureka.startup_phase import FirstSupportTransfer, StartupPhase
from eureka.walk_progress import MAX_TILT_RAD, MIN_HEIGHT_M, WALK_SIGNALS, WalkProgress
from training.runtime import verify_snapshot, write_snapshot

SOURCE_FILE = "reward-program.py"
SIGNALS = (
    "height_m",
    "start_height_m",
    "previous_height_m",
    "tilt_rad",
    "left_sole",
    "right_sole",
    "other_ground_contact",
    "forward_m_s",
    "lateral_m_s",
    "vertical_m_s",
    "roll_rate_rad_s",
    "pitch_rate_rad_s",
    "yaw_rate_rad_s",
    "command_forward_m_s",
    "command_lateral_m_s",
    "command_yaw_rate_rad_s",
    "action_delta_squared",
)
START_HEADING_SIGNALS = ("heading_alignment", "start_forward_m_s")
LAUNCH_ACTION_SIGNALS = ("episode_step", *(f"launch_action_{index}" for index in range(14)))
BODY_ACTION_REGIONS = {
    "left_leg": ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle"),
    "right_leg": ("right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"),
    "head_neck": ("neck_pitch", "head_pitch", "head_yaw", "head_roll"),
}
BODY_ACTION_DELTA_SIGNALS = tuple(f"{region}_action_delta_squared" for region in BODY_ACTION_REGIONS)
STARTUP_PHASE_SIGNALS = (
    "startup_phase",
    "start_lateral_m_s",
    "start_heading_error_rad",
    "previous_start_heading_error_rad",
)
SUPPORT_TRANSFER_SIGNALS = ("left_sole_load_ratio", "right_sole_load_ratio", "first_support_transfer")


def body_action_channels(target_names):
    indices = {name: index for index, name in enumerate(target_names)}
    expected = {name for region in BODY_ACTION_REGIONS.values() for name in region}
    if len(target_names) != len(expected) or indices.keys() != expected:
        raise ValueError("Eureka body action signals require the XL330 policy joints")
    return tuple(tuple(indices[name] for name in region) for region in BODY_ACTION_REGIONS.values())


def root_heading(quaternion):
    w, x, y, z = quaternion.unbind(-1)
    return (2 * (w * z + x * y)).atan2(1 - 2 * (y.square() + z.square()))


def digest(source):
    return hashlib.sha256(source).hexdigest()


@lru_cache(maxsize=16)
def load_program(path, source):
    name = f"_eureka_reward_{digest(source)}"
    module = ModuleType(name)
    module.__file__ = str(path)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)  # noqa: S102 - the selected reward is Python code
        terms = getattr(module, "REWARD_TERMS", ())
        if (
            not isinstance(terms, tuple)
            or not terms
            or any(not isinstance(term, str) or not term.isidentifier() for term in terms)
            or len(set(terms)) != len(terms)
        ):
            raise ValueError("REWARD_TERMS must be a nonempty tuple of unique Python identifiers")
        evaluate = getattr(module, "evaluate", None)
        if not callable(evaluate):
            raise TypeError("reward module must define evaluate(signals, parameters)")
        inspect.signature(evaluate).bind({}, {})
        extra_signals = []
        for flag, columns in (
            ("USE_START_HEADING", START_HEADING_SIGNALS),
            ("USE_LAUNCH_ACTIONS", LAUNCH_ACTION_SIGNALS),
            ("USE_BODY_ACTION_DELTAS", BODY_ACTION_DELTA_SIGNALS),
            ("USE_STARTUP_PHASE", STARTUP_PHASE_SIGNALS),
            ("USE_SUPPORT_TRANSFER", SUPPORT_TRANSFER_SIGNALS),
        ):
            enabled = getattr(module, flag, False)
            if type(enabled) is not bool:
                raise ValueError(f"{flag} must be a bool")
            if enabled:
                extra_signals.extend(columns)
    except Exception as error:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise ValueError(f"invalid Eureka reward module {path}: {error}") from error
    return terms, evaluate, tuple(extra_signals)


def signal_columns(startup, extra_signals):
    if STARTUP_PHASE_SIGNALS[0] in extra_signals and not (startup and START_HEADING_SIGNALS[0] in extra_signals):
        raise ValueError("Eureka startup phase signals require a forward startup command and start heading signals")
    if SUPPORT_TRANSFER_SIGNALS[0] in extra_signals and STARTUP_PHASE_SIGNALS[0] not in extra_signals:
        raise ValueError("Eureka support-transfer signals require startup phase signals")
    return SIGNALS + (WALK_SIGNALS if startup else ()) + extra_signals


@dataclass(frozen=True)
class RewardSelection:
    configuration: dict
    recipe: RewardRecipe | None = None
    source: bytes | None = None

    def snapshot(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        configuration = directory / "reward-config.json"
        script = directory / SOURCE_FILE
        if configuration.exists():
            verify_snapshot(configuration, self.configuration)
            if self.source is not None and script.read_bytes() != self.source:
                raise ValueError("Eureka reward source changed between describe and run")
            return
        if self.source is not None:
            script.write_bytes(self.source)
        write_snapshot(configuration, self.configuration)


def select_reward(path, step_dt, *, startup_forward_m_s=None):
    if path is None:
        if startup_forward_m_s is not None:
            raise ValueError("startup training requires a Python reward program")
        return RewardSelection(reward_config(FIXED_REWARD, step_dt), FIXED_REWARD)
    if path.suffix.lower() == ".py":
        module, parameters = path, {}
    else:
        document = json.loads(path.read_bytes())
        if not isinstance(document, dict) or "module" not in document:
            if startup_forward_m_s is not None:
                raise ValueError("startup training requires a Python reward program")
            recipe = parse_recipe(document)
            return RewardSelection(reward_config(recipe, step_dt), recipe)
        if (
            not document.keys() <= {"module", "parameters"}
            or not isinstance(document["module"], str)
            or not document["module"]
            or not isinstance(document.get("parameters", {}), dict)
        ):
            raise ValueError("Eureka Python rewards require a module path and optional parameters object")
        module = path.parent / document["module"]
        parameters = document.get("parameters", {})
    return select_program(module, parameters, step_dt, startup_forward_m_s=startup_forward_m_s)


def select_program(module, parameters, step_dt, *, startup_forward_m_s, reward_id=None):
    if module.suffix.lower() != ".py":
        raise ValueError("Eureka reward module must be a .py file")
    module = module.resolve()
    source = module.read_bytes()
    terms, _, extra_signals = load_program(module, source)
    config = {
        "version": 1,
        "kind": "python",
        "module": SOURCE_FILE,
        "module_sha256": digest(source),
        "parameters": parameters,
        "terms": list(terms),
        "signals": list(signal_columns(startup_forward_m_s is not None, extra_signals)),
        "scale_by_dt": True,
        "step_dt_s": step_dt,
    }
    if startup_forward_m_s is not None:
        config["startup_forward_m_s"] = startup_forward_m_s
    if reward_id is not None:
        config["reward"] = reward_id
    config["sha256"] = digest(json.dumps(config, sort_keys=True, allow_nan=False).encode())
    return RewardSelection(config, source=source)


def load_snapshot(directory, config):
    if (
        config["version"] != 1
        or config["module"] != SOURCE_FILE
        or config["scale_by_dt"] is not True
        or not math.isfinite(config["step_dt_s"])
        or config["step_dt_s"] <= 0
    ):
        raise ValueError("unsupported Eureka reward module snapshot")
    path = Path(directory) / SOURCE_FILE
    source = path.read_bytes()
    if digest(source) != config["module_sha256"]:
        raise ValueError("Eureka reward module digest mismatch")
    terms, evaluate, extra_signals = load_program(path, source)
    if terms != tuple(config["terms"]):
        raise ValueError("Eureka reward terms changed after snapshot")
    if tuple(config["signals"]) != signal_columns("startup_forward_m_s" in config, extra_signals):
        raise ValueError("Eureka reward signals changed after snapshot")
    return evaluate


def round_reward(directory):
    config = json.loads((directory / "reward-config.json").read_bytes())
    fingerprint = {key: value for key, value in config.items() if key != "sha256"}
    if digest(json.dumps(fingerprint, sort_keys=True, allow_nan=False).encode()) != config["sha256"]:
        raise ValueError("reward-config.json digest mismatch")
    if config.get("kind") == "python":
        source = (directory / SOURCE_FILE).read_bytes()
        if digest(source) != config["module_sha256"]:
            raise ValueError("Eureka reward module digest mismatch")
        return RewardSelection(config, source=source)
    return RewardSelection(config, parse_recipe({"overrides": config["parameters"]}))


def compute_terms(evaluate, terms, inputs, parameters, columns=SIGNALS):
    import torch

    signals = dict(zip(columns, inputs.unbind(-1), strict=True))
    result = evaluate(signals, parameters)
    if not isinstance(result, dict) or result.keys() != set(terms):
        raise ValueError("Eureka evaluate must return exactly the declared reward terms")
    for name, values in result.items():
        if (
            not isinstance(values, torch.Tensor)
            or values.shape != inputs.shape[:-1]
            or values.device != inputs.device
            or values.dtype != inputs.dtype
        ):
            raise ValueError(f"Eureka reward term {name!r} must return one tensor value per environment")
    output = torch.stack([result[name] for name in terms], dim=-1)
    if not torch.isfinite(output).all():
        raise ValueError("Eureka reward module returned a non-finite value")
    return output


def reward_terms(directory, config):
    from mjlab.managers import RewardTermCfg

    return {
        name: RewardTermCfg(
            func=reward_rate,
            weight=1.0,
            params={
                "directory": str(directory),
                "configuration": config,
                "component": i,
            },
        )
        for i, name in enumerate(config["terms"])
    }


def reward_rate(env, directory, configuration, component):
    import torch

    if getattr(env, "_eureka_reward_step", None) != env.common_step_counter:
        if not hasattr(env, "_eureka_reward_evaluate"):
            env._eureka_reward_evaluate = load_snapshot(directory, configuration)
        env.sim.forward()
        env.sim.sense()
        robot = env.scene["robot"].data
        height = robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        tilt = (-robot.projected_gravity_b[:, 2]).clamp(-1, 1).acos()
        feet = env.scene["feet_ground_contact"].data
        left, right = (feet.found > 0).unbind(dim=1)
        other = (env.scene["other_ground_contact"].data.found > 0).any(-1)
        actions = env.action_manager
        delta_squared = (actions.action - actions.prev_action).square()
        rate = delta_squared.mean(-1)
        velocity = robot.root_link_lin_vel_b
        inputs = torch.cat(
            (
                torch.stack(
                    (height, env._standup_initial_z, env._standup_previous_height, tilt, left, right, other), dim=1
                ),
                velocity,
                robot.root_link_ang_vel_b,
                env.command_manager.get_command("twist"),
                rate[:, None],
            ),
            dim=1,
        )
        if "startup_forward_m_s" in configuration:
            if not hasattr(env, "_eureka_walk_progress"):
                env._eureka_walk_progress = WalkProgress(height, env.step_dt)
            gait = env._eureka_walk_progress.observe(
                env.episode_length_buf, env.max_episode_length, height, tilt, left, right, other, velocity[:, 0]
            )
            inputs = torch.cat((inputs, torch.stack(gait, dim=1)), dim=1)
        if START_HEADING_SIGNALS[0] in configuration["signals"]:
            initial = env._standup_initial_heading
            heading_offset = root_heading(robot.root_link_quat_w) - initial
            alignment = heading_offset.cos()
            world_velocity = robot.root_link_lin_vel_w
            advance = world_velocity[:, 0] * initial.cos() + world_velocity[:, 1] * initial.sin()
            inputs = torch.cat((inputs, torch.stack((alignment, advance), dim=1)), dim=1)
        if LAUNCH_ACTION_SIGNALS[0] in configuration["signals"]:
            inputs = torch.cat((inputs, env.episode_length_buf[:, None], actions.action), dim=1)
        if BODY_ACTION_DELTA_SIGNALS[0] in configuration["signals"]:
            if not hasattr(env, "_eureka_body_action_channels"):
                names = actions.get_term("joint_pos").target_names
                env._eureka_body_action_channels = tuple(
                    torch.tensor(indices, device=delta_squared.device) for indices in body_action_channels(names)
                )
            regional_rates = [
                delta_squared.index_select(-1, indices).mean(-1) for indices in env._eureka_body_action_channels
            ]
            inputs = torch.cat((inputs, torch.stack(regional_rates, dim=1)), dim=1)
        if STARTUP_PHASE_SIGNALS[0] in configuration["signals"]:
            step = env.episode_length_buf
            supported = (height >= MIN_HEIGHT_M) & (tilt <= MAX_TILT_RAD) & ~other & (left | right)
            heading_error = ((heading_offset + math.pi).remainder(math.tau) - math.pi).abs()
            if not hasattr(env, "_eureka_startup_phase"):
                env._eureka_startup_phase = StartupPhase(height, env.step_dt)
                env._eureka_heading_error = heading_error.clone()
            phase = env._eureka_startup_phase.observe(step, supported, left, right, velocity[:, 0])
            lateral = -world_velocity[:, 0] * initial.sin() + world_velocity[:, 1] * initial.cos()
            previous_error = heading_error.where(step <= 1, env._eureka_heading_error)
            inputs = torch.cat((inputs, torch.stack((phase, lateral, heading_error, previous_error), dim=1)), dim=1)
            env._eureka_heading_error.copy_(heading_error)
        if SUPPORT_TRANSFER_SIGNALS[0] in configuration["signals"]:
            if not hasattr(env, "_eureka_support_transfer"):
                model = env.sim.mj_model
                env._eureka_weight_n = -model.opt.gravity[2] * model.body_subtreemass[robot.indexing.root_body_id]
                if env._eureka_weight_n <= 0 or feet.force_history is None:
                    raise ValueError("Eureka support transfer requires gravity and sole-force history")
                env._eureka_support_transfer = FirstSupportTransfer(height)
            load = feet.force_history[..., 2].abs().mean(dim=-1) / env._eureka_weight_n
            left_load, right_load = load.unbind(dim=1)
            transfer = env._eureka_support_transfer.observe(env.episode_length_buf, left_load, right_load)
            inputs = torch.cat((inputs, load, transfer[:, None]), dim=1)
        env._eureka_reward_values = compute_terms(
            env._eureka_reward_evaluate,
            configuration["terms"],
            inputs,
            configuration["parameters"],
            configuration["signals"],
        )
        env._eureka_reward_inputs = inputs
        trace = env.cfg.recorders.get("standup_reward_trace")
        count = trace.params["env_count"] if trace is not None else 0
        if count:
            env._eureka_reward_trace = (
                env._standup_active_cases[:count].clone(),
                env.reset_buf[:count].clone(),
                env.obs_buf["actor"][:count].clone(),
                actions.action[:count].clone(),
                env.scene["robot"].actuators[0].recent_applied_targets().flatten(1).clone(),
            )
        env._standup_previous_height.copy_(height)
        env._eureka_reward_step = env.common_step_counter
    return env._eureka_reward_values[:, component]
