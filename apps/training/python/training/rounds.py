"""Checkpoint inheritance, run logs, and independently publishable save points."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from typing import cast


def digest(path):
    with Path(path).open("rb") as checkpoint:
        return hashlib.file_digest(checkpoint, "sha256").hexdigest()


def save_result(run_dir, result):
    pending = run_dir / "run-result.json.tmp"
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(run_dir / "run-result.json")


@contextmanager
def record_execution(run_dir, task_id, requested):
    result = {
        "task_id": task_id,
        "status": "running",
        "stage": "configure",
        "requested": requested,
        "effective": {},
        "initialization": None,
        "completed_updates": 0,
    }
    save_result(run_dir, result)
    try:
        yield result
    except BaseException as error:
        result.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    else:
        stopped = (run_dir / "reviews" / "stopped.json").is_file()
        result.update(status="stopped" if stopped else "finished")
    finally:
        result["request_differences"] = {
            key: {"requested": requested, "effective": result["effective"][key]}
            for key, requested in result["requested"].items()
            if requested is not None and key in result["effective"] and requested != result["effective"][key]
        }
        result["checkpoints"] = [
            path.relative_to(run_dir).as_posix() for path in sorted(run_dir.glob("checkpoints/*/checkpoint.json"))
        ]
        save_result(run_dir, result)


def signature(task_id, cfg, profile, run_dir=None, reference=None):
    from training.runtime import describe_value

    agent = describe_value(cfg.agent)
    for key in ("max_iterations", "save_interval", "logger", "upload_model", "run_name", "experiment_name"):
        agent.pop(key, None)
    result = {
        "task_id": task_id,
        "layout": profile.task["policy_layout"],
        "joint_order": profile.execution["joint_order"],
        "control_s": profile.execution["periods"]["control_s"],
        "execution_fingerprint": profile.execution["execution_fingerprint"],
        "environment": describe_value(cfg.env),
        "agent": agent,
        "reference": reference,
    }

    def normalize(value):
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, str) and run_dir is not None:
            return value.replace(str(Path(run_dir).resolve()), "$ROUND")
        return value

    return normalize(result)


def changed_input_fields(current, previous, prefix=""):
    fields = []
    for key in sorted(current.keys() | previous.keys()):
        name = f"{prefix}{key}"
        if key not in current or key not in previous:
            fields.append(name)
        elif isinstance(current[key], dict) and isinstance(previous[key], dict):
            fields.extend(changed_input_fields(current[key], previous[key], f"{name}."))
        elif current[key] != previous[key]:
            fields.append(name)
    return fields


def initialization_log(current, parent):
    record = {
        key: parent.get(key)
        for key in (
            "mode",
            "parent_run_id",
            "checkpoint_id",
            "checkpoint_path",
            "parent_directory",
            "reset_normalization",
        )
    }
    record.update(
        expected_checkpoint_sha256=parent.get("checkpoint_sha256"), checkpoint_sha256=None, changed_input_fields=None
    )
    try:
        record["checkpoint_sha256"] = digest(parent["checkpoint_path"])
    except OSError as error:
        record["checkpoint_digest_error"] = str(error)
    if record["checkpoint_sha256"] is not None and record["expected_checkpoint_sha256"] is not None:
        record["checkpoint_hash_matches"] = record["checkpoint_sha256"] == record["expected_checkpoint_sha256"]
    if record["parent_directory"] is not None:
        try:
            previous = json.loads((Path(record["parent_directory"]) / "round-input.json").read_bytes())
            if not isinstance(previous, dict):
                raise ValueError("parent round input must be a JSON object")  # noqa: TRY004 - logged below
            record["changed_input_fields"] = changed_input_fields(current, previous)
        except (OSError, ValueError) as error:
            record["parent_input_error"] = str(error)
    return record


def parent_actor_normalization(parent_directory):
    if parent_directory is None:
        return None
    directory = Path(parent_directory)
    result = directory / "run-result.json"
    if result.is_file():
        initialization = json.loads(result.read_bytes()).get("initialization")
        if initialization is not None:
            components = initialization.get("components", {})
            return components.get("actor_normalization")
    transfer = directory / "startup-actor-transfer.json"
    if transfer.is_file():
        return json.loads(transfer.read_bytes()).get("actor_normalization")
    return None


def load_parent(runner, parent):
    import torch

    if parent["mode"] == "resume":
        if parent.get("reset_normalization"):
            raise ValueError("normalization reset requires adaptation")
        runner.load(parent["checkpoint_path"])
        normalization = {}
        for name in ("actor", "critic"):
            model = getattr(runner.alg, name, None)
            present = model is not None and any(key.startswith("obs_normalizer.") for key in model.state_dict())
            normalization[f"{name}_normalization"] = "loaded" if present else "absent"
        if (
            normalization["actor_normalization"] == "loaded"
            and parent_actor_normalization(parent.get("parent_directory")) == "frozen"
        ):
            # The checkpoint stores the moments, but PyTorch does not save the update limit.
            runner.alg.actor.obs_normalizer.until = 0
            normalization["actor_normalization"] = "frozen"
        return {"actor": "loaded", "critic": "loaded", "optimizer": "loaded", **normalization}
    if parent["mode"] == "adapt":
        state = torch.load(parent["checkpoint_path"], map_location=runner.device, weights_only=False)
        if parent.get("reset_normalization"):
            for key, value in runner.alg.actor.state_dict().items():
                if key.startswith("obs_normalizer."):
                    state["actor_state_dict"][key] = value
        runner.alg.load(state, {"actor": True}, strict=True)
        normalization = any(key.startswith("obs_normalizer.") for key in state["actor_state_dict"])
        return {
            "actor": "loaded",
            "critic": "fresh",
            "optimizer": "fresh",
            "critic_normalization": "fresh",
            "actor_normalization": ("fresh" if parent.get("reset_normalization") else "loaded")
            if normalization
            else "absent",
        }
    raise ValueError("unknown initialization mode")


@contextmanager
def install(
    task_id,
    cfg,
    profile,
    run_dir,
    initialization,
    *,
    domain_randomization,
    reference=None,
    learn_hook=None,
    result=None,
    checkpoint_updates=None,
    onnx_metadata=None,
):
    import os

    from mjlab.rl.runner import MjlabOnPolicyRunner
    from mjlab.tasks.registry import load_runner_cls

    run_dir = Path(run_dir)
    if learn_hook is not None or initialization is not None:
        os.environ.pop("MICRODUCK_INIT_CHECKPOINT", None)
        os.environ.pop("MICRODUCK_WARM_START", None)
    current = signature(task_id, cfg, profile, run_dir, reference)
    parent = json.loads(Path(initialization).read_bytes()) if initialization is not None else None
    (run_dir / "round-input.json").write_text(json.dumps(current, indent=2, allow_nan=False), encoding="utf-8")
    runner_cls = cast("type[MjlabOnPolicyRunner]", load_runner_cls(task_id) or MjlabOnPolicyRunner)
    original_learn, original_save = runner_cls.learn, runner_cls.save
    env_steps_per_update = None

    def learn(self, *args, **kwargs):
        nonlocal env_steps_per_update
        inherited = initialization_log(current, parent) if parent is not None else None
        if result is not None:
            result["stage"] = "initialize"
            workers = int(os.environ.get("WORLD_SIZE", "1"))
            result["actual_envs"] = self.env.num_envs * workers
            result["workers"] = workers
            env_steps_per_update = result["actual_envs"] * result["effective"]["steps_per_env"]
            result["environment_steps"] = 0
            result["initialization"] = inherited
            save_result(run_dir, result)
        if inherited is not None:
            print("[round] initialization " + json.dumps(inherited, ensure_ascii=False), flush=True)
            loaded = load_parent(self, parent)
            inherited["components"] = loaded

        start = self.current_learning_iteration
        log = self.logger.log

        def log_update(*log_args, **stats):
            if result is not None:
                result["completed_updates"] = stats["it"] - start + 1
                result["environment_steps"] = result["completed_updates"] * env_steps_per_update
                save_result(run_dir, result)
            return log(*log_args, **stats)

        def train():
            return original_learn(self, *args, **kwargs)

        self.logger.log = log_update
        if result is not None:
            result["stage"] = "learn"
            env = getattr(self.env, "unwrapped", self.env)
            result["rollout_step_offset"] = getattr(env, "common_step_counter", 0)
            save_result(run_dir, result)
        try:
            if learn_hook is None:
                return train()
            return learn_hook(self, train, run_dir, from_parent=parent is not None)
        finally:
            self.logger.log = log

    def save(self, path, infos=None):
        original_save(self, path, infos)
        round_updates = (infos or {}).get("round_updates")
        if checkpoint_updates is not None and round_updates not in (0, *checkpoint_updates):
            return
        from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata

        from training.artifacts import write_artifact

        checkpoint = Path(path).resolve()
        snapshot = run_dir / "checkpoints" / checkpoint.stem
        snapshot.mkdir(parents=True, exist_ok=True)
        self.export_policy_to_onnx(str(snapshot), "policy.onnx")
        attach_metadata_to_onnx(str(snapshot / "policy.onnx"), get_base_metadata(self.env.unwrapped, "local"))
        write_artifact(
            run_dir,
            profile,
            domain_randomization=domain_randomization,
            model_path=snapshot / "policy.onnx",
            destination=snapshot,
            onnx_metadata=onnx_metadata,
        )
        updates = self.current_learning_iteration if round_updates is None else round_updates
        description = {
            "id": checkpoint.stem,
            "file": checkpoint.relative_to(run_dir).as_posix(),
            "sha256": digest(checkpoint),
            "iteration": updates,
            "onnx_sha256": digest(snapshot / "policy.onnx"),
        }
        if env_steps_per_update is not None and round_updates is not None:
            description["environment_steps"] = round_updates * env_steps_per_update
        temporary = snapshot / "checkpoint.json.tmp"
        temporary.write_text(json.dumps(description, indent=2), encoding="utf-8")
        temporary.replace(snapshot / "checkpoint.json")

    replaced = {}
    for name, method in (("learn", learn), ("save", save)):
        replaced[name] = vars(runner_cls).get(name)
        setattr(runner_cls, name, method)
    try:
        yield
    finally:
        for name, method in replaced.items():
            if method is None:
                delattr(runner_cls, name)
            else:
                setattr(runner_cls, name, method)
