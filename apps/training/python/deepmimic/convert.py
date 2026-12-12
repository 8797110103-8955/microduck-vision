"""Adapt a saved recording clip into a verified DeepMimic motion bundle."""

import base64
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from .motion import CYCLIC_THRESHOLDS, cyclic_alignment, rotation
from .schema import SCHEMA_VERSION, array_shapes, valid_bundle_path, valid_id, validate_array_layout, validate_manifest

FK_TOLERANCES = {"root_position_m": 3e-5, "root_quaternion_rad": 3e-4, "foot_position_m": 3e-5}
PROCESSING = {
    "velocity_method": "central-difference-one-sided-endpoints",
    "angular_velocity_method": "quaternion-log-world",
    "state_timebase": "simulation.time",
    "teacher_semantics": "pre-step-policy-for-transition-to-state",
    "teacher_command_encoding": "constant",
    "tolerances": FK_TOLERANCES,
    "cyclic_thresholds": CYCLIC_THRESHOLDS,
}


def derivatives(position, time):
    return np.gradient(position, time, axis=0, edge_order=1)


def angular_velocity(quaternions, time):
    poses = rotation(quaternions)
    result = np.empty((len(time), 3), dtype=np.float64)
    result[0] = (poses[1] * poses[0].inv()).as_rotvec() / (time[1] - time[0])
    result[-1] = (poses[-1] * poses[-2].inv()).as_rotvec() / (time[-1] - time[-2])
    result[1:-1] = (poses[2:] * poses[:-2].inv()).as_rotvec() / (time[2:] - time[:-2])[:, None]
    return result


def progress(stage, frames):
    print(json.dumps({"stage": stage, "processed_frames": frames}), flush=True)


def source_model(context):
    export = context["simulation_export"]
    profile = export["profile"]
    expected = {asset["path"]: asset["sha256"] for asset in profile["simulation"]["source_assets"]}
    assets = {}
    for asset in export["assets"]:
        name = asset["path"]
        if not valid_bundle_path(name) or name in assets:
            raise ValueError(f"Invalid or duplicate source resource {name}")
        data = base64.b64decode(asset["base64"], validate=True)
        if hashlib.sha256(data).hexdigest() != expected.get(name):
            raise ValueError(f"Source resource hash mismatch {name}")
        assets[name] = data
    if assets.keys() != expected.keys():
        raise ValueError("Incomplete source model resources")
    scene = profile["simulation"]["scenario"]["scene_xml"]
    return mujoco.MjModel.from_xml_string(assets[scene].decode(), assets=assets)


def extract(context, frames):
    profile = context["simulation_export"]["profile"]
    order = profile["joint_order"]
    if order != context["metadata"]["runtime"]["joint_order"]:
        raise ValueError("DeepMimic recording joint order differs from its simulation profile")
    slots = [i for i, name in enumerate(order) if name != "mouth"]
    names = [order[i] for i in slots]
    if len(order) != 15 or len(names) != 14 or len(set(names)) != 14 or len(frames) < 3:
        raise ValueError("DeepMimic requires at least three frames and 14 driven joints")
    snapshots = []
    for index, frame in enumerate(frames):
        status = frame["status"]
        if status["runtimeState"] != "running" or status["sensorFailures"] != 0 or status["activeBody"] is None:
            raise ValueError(f"DeepMimic requires a healthy runtime at frame {index}")
        snapshot = status["simulation"]
        if (
            snapshot is None
            or any(len(snapshot[key]) != len(order) for key in ("motorPositions", "passivePositions"))
            or not np.isfinite(np.asarray(snapshot["baseVelocity"], dtype=np.float64)).all()
        ):
            raise ValueError(f"DeepMimic requires valid joint state and base velocity at frame {index}")
        snapshots.append(snapshot)
        policy = frame["policy"]
        if (
            policy is None
            or len(policy["observation"]) != 61
            or len(policy["action"]) != 14
            or len(policy["valid"]) != len(order)
            or not all(policy["valid"][i] for i in slots)
        ):
            raise ValueError(f"DeepMimic requires valid 61D teacher observations and 14D actions at frame {index}")
    time = np.array([snapshot["time"] for snapshot in snapshots], dtype=np.float64)
    if not np.isfinite(time).all() or time[0] < 0 or not np.allclose(np.diff(time), 0.02, atol=1e-8, rtol=0):
        raise ValueError("Discontinuous source simulation time")
    time -= time[0]
    arrays = {"time_s": time}
    for target, field in (("motor_qpos", "motorPositions"), ("passive_qpos", "passivePositions")):
        arrays[target] = np.array([snapshot[field] for snapshot in snapshots], dtype=np.float64)[:, slots]
    arrays["output_qpos"] = arrays["motor_qpos"] + arrays["passive_qpos"]
    for kind in ("motor", "passive", "output"):
        arrays[f"{kind}_qvel"] = derivatives(arrays[f"{kind}_qpos"], time)
    arrays["root_pos"] = np.array([snapshot["trunkPosition"] for snapshot in snapshots], dtype=np.float64)
    quat = np.array([snapshot["trunkQuaternion"] for snapshot in snapshots], dtype=np.float64)
    if not np.isfinite(quat).all() or not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("Invalid root quaternion")
    for index in range(1, len(quat)):
        if quat[index] @ quat[index - 1] < 0:
            quat[index] *= -1
    arrays["root_quat_wxyz"] = quat
    arrays["root_lin_vel_world"] = derivatives(arrays["root_pos"], time)
    arrays["root_ang_vel_world"] = angular_velocity(quat, time)
    for target, field in (("teacher_observation", "observation"), ("teacher_action", "action")):
        arrays[target] = np.array([frame["policy"][field] for frame in frames], dtype=np.float64)
    arrays["teacher_command"] = arrays["teacher_observation"][:, 48:].copy()
    available = all(frame["policy"]["appliedTargets"] is not None for frame in frames)
    if available:
        arrays["teacher_applied_targets"] = np.array(
            [frame["policy"]["appliedTargets"] for frame in frames], dtype=np.float64
        )[:, slots]
    for name, array in arrays.items():
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite source array {name}")
    return names, arrays, available


def verify_kinematics(context, frames, names, arrays):
    model = source_model(context)
    data = mujoco.MjData(model)
    root = model.joint("trunk_base_freejoint")
    root_qpos = root.qposadr[0]
    joints = [model.joint(name).qposadr[0] for name in names]
    joint_ids = {model.joint(i).name for i in range(model.njnt)}
    passive = [
        (i, model.joint(f"passive_{name}_backlash").qposadr[0])
        for i, name in enumerate(names)
        if f"passive_{name}_backlash" in joint_ids
    ]
    sites = [model.site(name) for name in ("left_foot", "right_foot")]
    feet = [
        {"site": site.name, "body": model.body(site.bodyid[0]).name, "local_position": site.pos.tolist()}
        for site in sites
    ]
    body_ids = [context["body_names"].index(foot["body"]) for foot in feet]
    foot_positions = []
    maximum = {"root_position_m": 0.0, "root_quaternion_rad": 0.0, "foot_position_m": 0.0}
    for index, frame in enumerate(frames):
        data.qpos[:] = model.qpos0
        data.qpos[root_qpos : root_qpos + 3] = arrays["root_pos"][index]
        data.qpos[root_qpos + 3 : root_qpos + 7] = arrays["root_quat_wxyz"][index]
        data.qpos[joints] = arrays["motor_qpos"][index]
        for slot, qpos in passive:
            data.qpos[qpos] = arrays["passive_qpos"][index, slot]
        mujoco.mj_forward(model, data)
        root_body = model.body("trunk_base").id
        maximum["root_position_m"] = max(
            maximum["root_position_m"], float(np.linalg.norm(data.xpos[root_body] - arrays["root_pos"][index]))
        )
        angle = (rotation(data.xquat[root_body]) * rotation(arrays["root_quat_wxyz"][index]).inv()).magnitude()
        maximum["root_quaternion_rad"] = max(maximum["root_quaternion_rad"], float(angle))
        positions = []
        body_poses = frame["status"]["simulation"]["frame"]["bodies"]
        for foot, body_index, site in zip(feet, body_ids, sites, strict=True):
            pose = body_poses[body_index]
            if len(pose) != 7 or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:]) - 1) > 1e-6:
                raise ValueError(f"Invalid recorded body pose at frame {index}")
            point = rotation(pose[3:]).apply(foot["local_position"]) + pose[:3]
            maximum["foot_position_m"] = max(
                maximum["foot_position_m"], float(np.linalg.norm(data.site_xpos[site.id] - point))
            )
            positions.append(point)
        foot_positions.append(positions)
    for key, value in maximum.items():
        if value > FK_TOLERANCES[key]:
            raise ValueError(f"Source FK validation failed for {key}: {value}")
    arrays["foot_pos_world"] = np.asarray(foot_positions, dtype=np.float64)
    return feet, maximum


def prepare_clip_reference(source, run_dir, playback):
    run_dir = run_dir.resolve()
    output = run_dir / "deepmimic-reference"
    progress("reading", 0)
    context_bytes = (source / "source-context.json").read_bytes()
    context = json.loads(context_bytes)
    clip = context["clip"]
    if (
        context["format_version"] != 1
        or not valid_id(clip["id"])
        or clip["id"] != source.resolve().name
        or clip["recording_id"] != context["recording_id"]
        or clip["frames"] != context["frames"]
    ):
        raise ValueError("Invalid recording clip identity or format")
    frame_bytes = (source / "source-frames.jsonl").read_bytes()
    model_bytes = (source / "simulation-profile.json").read_bytes()
    for content, field in ((frame_bytes, "frames"), (model_bytes, "simulation")):
        if hashlib.sha256(content).hexdigest() != context[f"{field}_sha256"]:
            raise ValueError(f"Recording clip {field} digest does not match its archive")
    inputs = {"context_sha256": hashlib.sha256(context_bytes).hexdigest(), "playback": playback}
    if output.is_dir():
        if json.loads((output / "source.json").read_bytes()) != inputs:
            raise ValueError("Recording clip or playback changed after DeepMimic reference preparation")
        return output
    context["simulation_export"] = json.loads(model_bytes)
    profile = context["simulation_export"]["profile"]
    periods = profile["periods"]
    if (periods["control_s"], periods["physics_s"], periods["physics_substeps"]) != (0.02, 0.005, 4):
        raise ValueError("DeepMimic reference requires 20 ms control and 5 ms physics")
    frames = [json.loads(line) for line in frame_bytes.splitlines()]
    run_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run_dir) as pending:
        prepared = Path(pending) / output.name
        convert(context, frames, playback, prepared)
        (prepared / "source.json").write_text(json.dumps(inputs), encoding="utf-8")
        prepared.rename(output)
    return output


def prepare_recording_reference(context, recording_id, playback):
    root = context.run_dir / "recording-input"
    if root.is_dir():
        source = next(root.iterdir())
        metadata = json.loads((source / "source-context.json").read_bytes())
        if metadata["recording_id"] != recording_id:
            raise ValueError("DeepMimic recording changed after the round was described")
        return prepare_clip_reference(source, context.run_dir, playback)
    report = context.recording_intervals(recording_id)
    if report["read_failure"]:
        raise ValueError(report["read_failure"]["reason"])
    intervals = [item for item in report["intervals"] if item["frames"] >= 3]
    if not intervals:
        raise ValueError("No continuous recording interval with at least three frames")
    context.run_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for interval in sorted(intervals, key=lambda item: item["frames"], reverse=True):
        with TemporaryDirectory(dir=context.run_dir) as temporary:
            pending = Path(temporary) / root.name
            pending.mkdir()
            source = pending / f"clip-{interval['id']}"
            try:
                context.export_interval(recording_id, interval["id"], source)
                reference = prepare_clip_reference(source, context.run_dir, playback)
            except (ValueError, KeyError, TypeError, OSError) as error:
                errors.append(f"{interval['id']}: {error}")
                continue
            pending.rename(root)
            return reference
    raise ValueError("No usable DeepMimic reference interval: " + "; ".join(errors))


def convert(context, frames, playback, output):
    if len(frames) != context["frames"]:
        raise ValueError("Source frame count differs from context")
    progress("validating", len(frames))
    names, arrays, targets_available = extract(context, frames)
    feet, fk_errors = verify_kinematics(context, frames, names, arrays)
    progress("converting", len(frames))
    if playback not in ("finite", "cyclic"):
        raise ValueError("Unsupported playback mode")
    seam = cyclic_alignment(arrays) if playback == "cyclic" else {}
    profile = context["simulation_export"]["profile"]
    runtime = context["metadata"]["runtime"]
    warnings = []
    if not targets_available:
        warnings.append("Applied target history unavailable; reference warmup requires a different interval")
    quality = {
        "excluded_frames": sum(context["excluded_reasons"].values()),
        "target_range_exceeded_frames": sum(
            "body_range_exceeded" in frame["policy"]["saturationReasons"] for frame in frames
        ),
        "contact_available": False,
        "applied_targets_available": targets_available,
        "fk_max_error": fk_errors,
        "seam_errors": seam,
        "warnings": warnings,
    }
    processing = {
        **PROCESSING,
        "teacher_command_encoding": runtime["policy_contract"]["command_encoding"] or "constant",
    }
    robot_xml = profile["simulation"]["scenario"]["robot_xml"]
    robot_hash = next(asset["sha256"] for asset in profile["simulation"]["source_assets"] if asset["path"] == robot_xml)
    output.mkdir(parents=True, exist_ok=True)
    (output / "clips").mkdir(exist_ok=True)
    clip = output / "clips/clip-000.npz"
    np.savez_compressed(clip, **arrays)
    manifest = {
        "training_method": "deepmimic",
        "schema_version": SCHEMA_VERSION,
        "bundle_id": context["clip"]["id"],
        "name": context["clip"]["name"],
        "created_at": datetime.fromtimestamp(context["created_at_ms"] / 1000, UTC).isoformat(),
        "converter_version": "1",
        "source": {
            key: context[key]
            for key in (
                "recording_id",
                "first_frame",
                "last_frame",
                "first_simulation_s",
                "last_simulation_s",
                "mcap_sha256",
            )
        },
        "body": {
            **profile["body"],
            "model_kind": profile["model_kind"],
            "robot_xml": robot_xml,
            "robot_sha256": robot_hash,
        },
        "timing": {
            "control_s": 0.02,
            "physics_s": 0.005,
            "units": {"angle": "rad", "length": "m", "time": "s"},
            "world_basis": "right-handed-z-up",
            "quaternion_order": "wxyz",
        },
        "joint_names": names,
        "feet": feet,
        "clip": {
            "file": "clips/clip-000.npz",
            "sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
            "frames": len(frames),
            "duration_s": float(arrays["time_s"][-1]),
            "playback": playback,
            "arrays": {
                name: {"dtype": "float64", "shape": list(shape)}
                for name, shape in array_shapes(len(frames), targets_available).items()
            },
        },
        "processing": processing,
        "quality": quality,
    }
    manifest["source"].update(
        segment_id=context["interval"]["segment_id"],
        interval_id=context["interval"]["id"],
        onnx_sha256=runtime["policy_sha256"],
        execution_profile=profile,
    )
    validate_manifest(manifest)
    validate_array_layout(manifest, arrays)
    progress("saving", len(frames))
    for name, value in (
        ("manifest.json", manifest),
        ("quality-report.json", {**quality, "raw_contacts": [f["status"]["simulation"]["contacts"] for f in frames]}),
    ):
        (output / name).write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")
