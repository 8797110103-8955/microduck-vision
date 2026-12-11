"""List the tasks registered by the pinned project and the application."""

import json
import sys
import argparse
from contextlib import redirect_stdout
from importlib import import_module


_PROVIDERS = {
    "Microduck-DeepMimic-Velstand-Flat-v1": ("deepmimic", "register_tasks"),
}


def application_package(task_id):
    selected = _PROVIDERS.get(task_id)
    return selected[0] if selected else None


def training_method(task_id):
    package = application_package(task_id)
    return import_module(f"{package}.run") if package else None


def register_application_tasks(task_id=None):
    import mjlab  # Initialize MJLab before explicitly loading the pinned extension.
    import mjlab_microduck.tasks  # Registers the locked vendor tasks if discovery did not.
    from mjlab.tasks.registry import list_tasks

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task")
    args = parser.parse_args()
    # Imports may log to stdout; reserve stdout for the Rust JSON protocol.
    with redirect_stdout(sys.stderr):
        try:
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
    }


if __name__ == "__main__":
    main()
