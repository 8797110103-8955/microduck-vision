"""List the tasks registered by the pinned project and the application."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from importlib import import_module

_PROVIDERS = {
    "Microduck-DeepMimic-Velstand-Flat-v1": ("deepmimic", "register_tasks"),
    "Microduck-Eureka-StandUp-Flat-v1": ("eureka", "register"),
}


def application_package(task_id):
    selected = _PROVIDERS.get(task_id)
    return selected[0] if selected else None


def training_method(task_id):
    package = application_package(task_id)
    return import_module(f"{package}.run") if package else None


def task_randomization(task_id):
    package = application_package(task_id)
    return import_module(f"{package}.task").RANDOMIZATION if package else ()


def register_application_tasks(task_id=None):
    from mjlab.tasks.registry import list_tasks

    import_module("mjlab_microduck.tasks")  # Register the pinned tasks when discovery did not.

    selected = _PROVIDERS.get(task_id)
    providers = _PROVIDERS.items() if task_id is None else ()
    if selected is not None:
        providers = ((task_id, selected),)
    for key, (package, register) in providers:
        provider = import_module(f"{package}.task")
        if provider.TASK_ID != key:
            raise ValueError(f"Application provider {package} does not register {key}")
        getattr(provider, register)()
    if task_id is not None and task_id not in list_tasks():
        raise KeyError(f"Unknown MJLab task: {task_id}")


def registered_tasks():
    register_application_tasks()
    from mjlab.tasks.registry import list_tasks

    return sorted(list_tasks())


def desktop_tasks():
    registered = set(registered_tasks())
    tasks = []
    for task_id, (package, _) in _PROVIDERS.items():
        if task_id not in registered:
            continue
        presentation = getattr(import_module(f"{package}.task"), "DESKTOP", None)
        if presentation is not None:
            tasks.append({"taskId": task_id, **presentation})
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    query = parser.add_mutually_exclusive_group()
    query.add_argument("--task")
    query.add_argument("--desktop", action="store_true")
    args = parser.parse_args()
    # Imports may log to stdout; reserve stdout for the Rust JSON protocol.
    with redirect_stdout(sys.stderr):
        try:
            if args.desktop:
                result = desktop_tasks()
            else:
                result = task_configuration(args.task) if args.task else registered_tasks()
        except KeyError as error:
            parser.error(error.args[0])
    print(json.dumps(result, allow_nan=False))


def task_configuration(task_id):
    register_application_tasks(task_id)
    from mjlab.tasks.registry import load_env_cfg, load_runner_cls

    from training.parameters import registered_options
    from training.runtime import describe_value, task_config

    def environment(cfg):
        return {
            "numEnvs": cfg.scene.num_envs,
            "controlHz": 1.0 / (cfg.sim.mujoco.timestep * cfg.decimation),
            "episodeLengthS": cfg.episode_length_s,
            "terrain": cfg.scene.terrain.terrain_type if cfg.scene.terrain else None,
            "json": json.dumps(describe_value(cfg), indent=2, allow_nan=False),
        }

    cfg = task_config(task_id, [])
    agent = cfg.agent
    runner = load_runner_cls(task_id)
    package = application_package(task_id)
    method = import_module(f"{package}.task") if package else None
    return {
        "taskId": task_id,
        "runner": f"{runner.__module__}.{runner.__qualname__}" if runner else "mjlab.rl.MjlabOnPolicyRunner",
        "algorithm": agent.algorithm.class_name,
        "maxIterations": agent.max_iterations,
        "training": environment(cfg.env),
        "play": environment(load_env_cfg(task_id, play=True)),
        "rlJson": json.dumps(describe_value(agent), indent=2, allow_nan=False),
        "parameters": registered_options(cfg, method),
        "randomization": task_randomization(task_id),
    }


if __name__ == "__main__":
    main()
