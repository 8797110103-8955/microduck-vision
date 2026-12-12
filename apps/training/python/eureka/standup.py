"""Eureka recorded starts and per-environment reset histories."""

import hashlib
import json
import math
from dataclasses import dataclass, fields, replace
from functools import partial
from typing import cast

from eureka.standup_reward import name_ground_geoms, reward_terms


def joint_limits(spec, names):
    return {name: tuple(spec.joint(name).range) for name in names if name is not None}


def project_start(state, names, *, backlash, limits):
    result = dict(state)
    passive = result.get("backlash")
    if backlash:
        if passive is None:
            result["backlash"] = {key: [0.0] * len(names) for key in ("positions", "velocities")}
        return result
    if passive is not None:
        for key, field in (("positions", "jointPositions"), ("velocities", "jointVelocities")):
            result[field] = [a + b for a, b in zip(result[field], passive[key], strict=True)]
        del result["backlash"]
    positions, velocities = [], []
    for name, angle, velocity in zip(names, result["jointPositions"], result["jointVelocities"], strict=True):
        if not math.isfinite(angle) or not math.isfinite(velocity):
            raise ValueError(f"Nonfinite initial joint state for {name}")
        lo, hi = limits.get(name, (-math.inf, math.inf))
        positions.append(min(max(angle, lo), hi))
        velocities.append(0.0 if (angle <= lo and velocity < 0) or (angle >= hi and velocity > 0) else velocity)
    return {**result, "jointPositions": positions, "jointVelocities": velocities}


def read_starts(data):
    document = json.loads(data)
    if not isinstance(document, dict) or set(document) != {"groups"} or not isinstance(document["groups"], list):
        raise ValueError("Eureka requires an explicit training-start groups manifest")
    ids, groups, starts, weights = set(), set(), [], []
    for group in document["groups"]:
        name, weight, cases = group["id"], group["weight"], group["starts"]
        if (
            not isinstance(name, str)
            or not name
            or name in groups
            or type(weight) not in (int, float)
            or not math.isfinite(weight)
            or not 0 < weight <= 1
            or not isinstance(cases, list)
            or not cases
        ):
            raise ValueError("invalid Eureka training-start group")
        groups.add(name)
        for case in cases:
            case_id, names = case["id"], case["jointNames"]
            if not isinstance(case_id, str) or not case_id or case_id in ids:
                raise ValueError("Eureka requires unique training-start IDs")
            if (
                not isinstance(names, list)
                or not names
                or not all(isinstance(name, str) for name in names)
                or len(set(names)) != len(names)
                or (starts and names != starts[0]["jointNames"])
            ):
                raise ValueError(f"invalid joint layout for Eureka start {case_id}")
            vectors = [
                (case.get("rootPose"), 7),
                (case.get("rootVelocity"), 6),
                (case.get("jointPositions"), len(names)),
                (case.get("jointVelocities"), len(names)),
            ]
            if "backlash" in case:
                backlash = case["backlash"]
                if not isinstance(backlash, dict) or set(backlash) != {"positions", "velocities"}:
                    raise ValueError(f"invalid backlash state for Eureka start {case_id}")
                vectors.extend((values, len(names)) for values in backlash.values())
            for values, size in vectors:
                if (
                    not isinstance(values, list)
                    or len(values) != size
                    or not all(type(x) in (int, float) and math.isfinite(x) for x in values)
                ):
                    raise ValueError(f"invalid state vector for Eureka start {case_id}")
            if not math.isclose(math.hypot(*case["rootPose"][3:]), 1, abs_tol=1e-6):
                raise ValueError(f"invalid root quaternion for Eureka start {case_id}")
            ids.add(case_id)
            starts.append(case)
            weights.append(weight / len(cases))
    if not starts or not math.isclose(sum(weights), 1, abs_tol=1e-8):
        raise ValueError("Eureka training-start group weights must sum to one")
    return starts, weights


def install_starts(cfg, path, run_dir, reward, trace_envs=1):
    import torch
    from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
    from mjlab.managers.recorder_manager import RecorderTerm, RecorderTermCfg
    from mjlab_microduck.actuator import BacklashEncoderBamActuatorCfg

    from training.body import TargetHistoryActuator, history_actuator

    data = path.read_bytes()
    starts, weights = read_starts(data)
    robot = cfg.env.scene.entities["robot"]
    actuator = robot.articulation.actuators[0]
    backlash = isinstance(actuator, BacklashEncoderBamActuatorCfg)
    names = starts[0]["jointNames"]
    spec = robot.spec_fn()
    limits = joint_limits(spec, [name for name in names if spec.joint(name) is not None]) if not backlash else {}
    starts = [project_start(case, names, backlash=backlash, limits=limits) for case in starts]
    event = cfg.env.events["recorded_start"]
    event.params.update(starts=starts, weights=weights)
    cfg.env.events.pop("reset_scene_to_default")
    history = history_actuator(actuator)
    cfg.env.scene.entities["robot"] = replace(
        robot,
        articulation=replace(robot.articulation, actuators=(history,)),
        spec_fn=partial(name_ground_geoms, robot.spec_fn),
    )

    reward.snapshot(run_dir)
    effective = reward.configuration
    cfg.env.scale_rewards_by_dt = True
    if reward.source is None:
        cfg.env.rewards = reward_terms(reward.recipe)
    else:
        from eureka.standup_program import START_HEADING_SIGNALS, SUPPORT_TRANSFER_SIGNALS
        from eureka.standup_program import reward_terms as program_terms

        cfg.env.rewards = program_terms(run_dir, effective)
        if START_HEADING_SIGNALS[0] in effective["signals"]:
            event.params["track_heading"] = True
        if SUPPORT_TRANSFER_SIGNALS[0] in effective["signals"]:
            cfg.env.scene.sensors = tuple(
                replace(sensor, history_length=cfg.env.decimation) if sensor.name == "feet_ground_contact" else sensor
                for sensor in cfg.env.scene.sensors
            )

    class RecordedPositionAction(JointPositionAction):
        def apply_actions(self):
            super().apply_actions()
            actuator = cast(TargetHistoryActuator, self._entity.actuators[0])
            actuator.physics_pending = True

    @dataclass(kw_only=True)
    class RecordedPositionActionCfg(JointPositionActionCfg):
        def build(self, env):
            return RecordedPositionAction(self, env)

    action = cfg.env.actions["joint_pos"]
    cfg.env.actions["joint_pos"] = RecordedPositionActionCfg(
        **{field.name: getattr(action, field.name) for field in fields(action) if field.init}
    )

    class ResetHistory(RecorderTerm):
        def record_post_reset(self, env_ids):
            from training.runtime import observation_slice

            env = self._env
            term = cast(RecordedPositionAction, env.action_manager.get_term("joint_pos"))
            robot = env.scene["robot"]
            pos = output_positions(robot, env_ids, term.target_ids, term.target_names)
            default_offset = cast(torch.Tensor, term.offset)
            offset = default_offset if default_offset.ndim == 1 else default_offset[env_ids]
            action = (pos - offset) / term.scale
            for buffer in (
                env.action_manager.action,
                env.action_manager.prev_action,
                env.action_manager.prev_prev_action,
            ):
                buffer[env_ids] = action
            term.raw_action[env_ids] = action
            (actuator,) = robot.actuators
            targets = output_positions(robot, env_ids, actuator.target_ids, actuator.history_target_names)
            actuator.seed_targets(env_ids, targets[:, None].expand(-1, actuator.cfg.delay_max_lag, -1))
            # Both observation groups concatenate their terms into tensors.
            observations = cast("dict[str, torch.Tensor]", env.obs_buf)
            for group in ("actor", "critic"):
                columns = observation_slice(env.observation_manager, group, "actions")
                observations[group][env_ids, columns] = action
            delayed_velocity = observation_slice(env.observation_manager, "actor", "joint_vel")
            observations["actor"][env_ids, delayed_velocity] = 0

    cfg.env.recorders["recorded_start_history"] = RecorderTermCfg(func=ResetHistory)

    from eureka.standup_trace import install_trace

    install_trace(cfg.env, run_dir, effective, trace_envs)
    return {"starts_sha256": hashlib.sha256(data).hexdigest(), "reward_sha256": effective["sha256"]}


def output_positions(robot, env_ids, motor_ids, names):
    positions = robot.data.joint_pos[env_ids]
    return positions[:, motor_ids] + passive_positions(robot, positions, names)


def passive_positions(robot, positions, names):
    passive = [f"passive_{name}_backlash" for name in names]
    if passive and passive[0] in robot.joint_names:
        return positions[:, [robot.joint_names.index(name) for name in passive]]
    return 0.0


def restore_start(env, env_ids, starts, weights, track_heading=False):
    if not starts:
        return
    import torch
    from mjlab.utils.lab_api.math import quat_apply

    robot = env.scene["robot"]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if not hasattr(env, "_standup_starts"):
        names = starts[0]["jointNames"]
        state_names = names
        if "backlash" in starts[0]:
            state_names = names + [f"passive_{name}_backlash" for name in names]
        indices = [state_names.index(name) for name in robot.joint_names]
        device = env.device
        root = torch.tensor([case["rootPose"] + case["rootVelocity"] for case in starts], device=device)
        root[:, 10:13] = quat_apply(root[:, 3:7], root[:, 10:13])
        q = torch.tensor(
            [case["jointPositions"] + case.get("backlash", {}).get("positions", []) for case in starts], device=device
        )[:, indices]
        dq = torch.tensor(
            [case["jointVelocities"] + case.get("backlash", {}).get("velocities", []) for case in starts], device=device
        )[:, indices]
        env._standup_starts = root, q, dq
        env._standup_rng = torch.Generator(device=device).manual_seed(int(env.cfg.seed or 0) + 1)
        env._standup_weights = torch.tensor(weights, dtype=torch.float32, device=device)
        env._standup_reset_counts = torch.zeros(len(starts), device=device, dtype=torch.long)
        env._standup_active_cases = torch.zeros(env.num_envs, device=device, dtype=torch.long)
        env._standup_initial_z = torch.zeros(env.num_envs, device=device)
        env._standup_previous_progress = torch.zeros_like(env._standup_initial_z)
        env._standup_previous_height = torch.zeros_like(env._standup_initial_z)
        if track_heading:
            env._standup_initial_heading = torch.zeros_like(env._standup_initial_z)
    root, q, dq = env._standup_starts
    cases = torch.multinomial(env._standup_weights, len(env_ids), replacement=True, generator=env._standup_rng)
    env._standup_active_cases[env_ids] = cases
    env._standup_reset_counts.scatter_add_(0, cases, torch.ones_like(cases))
    state = root[cases].clone()
    env._standup_initial_z[env_ids] = state[:, 2]
    env._standup_previous_progress[env_ids] = 0
    env._standup_previous_height[env_ids] = state[:, 2]
    if track_heading:
        from eureka.standup_program import root_heading

        env._standup_initial_heading[env_ids] = root_heading(state[:, 3:7])
    state[:, :3] += env.scene.env_origins[env_ids]
    robot.write_root_state_to_sim(state, env_ids=env_ids)
    robot.write_joint_state_to_sim(q[cases], dq[cases], env_ids=env_ids)
