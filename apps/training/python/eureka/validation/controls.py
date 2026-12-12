"""Apply a short, supplied action sequence in MJLab from a registered XL330 pose."""

import argparse
import json
import math
from pathlib import Path

from eureka.run import configure_startup
from eureka.standup_program import round_reward
from eureka.task import TASK_ID, source_spec_factory


def run(round_dir, start_id, actions_path, output):
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from training.tasks import register_application_tasks

    register_application_tasks(TASK_ID)
    from eureka.standup import install_starts
    from training.body import load_profile
    from training.runtime import install_profile, task_config, write_snapshot
    from training.scene import without_env_origin_sites

    def read(name):
        return json.loads((round_dir / name).read_bytes())

    source = read("data-source.json")
    if (
        source["modelKind"] != "xl330"
        or Path(start_id).name != start_id
        or start_id not in {item["id"] for item in source["previewStarts"]}
    ):
        raise ValueError("control diagnosis requires a registered XL330 preview start")
    actions = json.loads(actions_path.read_bytes())
    if (
        not isinstance(actions, list)
        or not 1 <= len(actions) <= 1500
        or any(
            not isinstance(row, list)
            or len(row) != 14
            or not all(type(value) in (int, float) and math.isfinite(value) for value in row)
            for row in actions
        )
    ):
        raise ValueError("expected 1 to 1500 finite 14-channel actions")

    profile = load_profile(round_dir / "simulation-profile.json")
    recorded = read(f"starts/{start_id}.json")
    if profile.task != recorded["taskDescription"] or profile.model_kind != "xl330":
        raise ValueError("control diagnosis start does not match the XL330 training profile")
    contract = read("round-input.json")
    cfg = task_config(TASK_ID, [], num_envs=profile.task["assembly"]["num_envs"], seed=contract["environment"]["seed"])
    output.mkdir(parents=True, exist_ok=False)
    install_profile(
        TASK_ID, cfg, profile, output, domain_randomization=False, source_spec_factory=source_spec_factory()
    )
    cfg.env.scene.num_envs = 1
    cfg.env.auto_reset = False
    starts = output / "recorded-starts.json"
    write_snapshot(
        starts,
        {
            "groups": [
                {
                    "id": "diagnostic",
                    "weight": 1,
                    "starts": [
                        {
                            **recorded["initialState"],
                            "jointNames": profile.task["joint_order"],
                            "id": start_id,
                        }
                    ],
                }
            ]
        },
    )
    reward = round_reward(round_dir)
    if "startup_forward_m_s" in reward.configuration:
        configure_startup(cfg.env, reward.configuration["startup_forward_m_s"])
    install_starts(cfg, starts, output, reward, trace_envs=1)
    write_snapshot(output / "scripted-actions.json", actions)
    with without_env_origin_sites():
        env = ManagerBasedRlEnv(cfg=cfg.env, device="cpu", render_mode=None)
    step, reason = 0, "horizon"
    try:
        env.reset()
        for step, action in enumerate(actions, 1):
            _, _, terminated, time_out, _ = env.step(torch.tensor([action], device="cpu"))
            if bool(terminated[0] or time_out[0]):
                reason = "time_out" if bool(time_out[0]) else "terminated"
                break
    finally:
        env.close()
    write_snapshot(
        output / "control-report.json",
        {
            "start_id": start_id,
            "executed_steps": step,
            "end_reason": reason,
            "samples": "reward-steps.jsonl",
            "execution_fingerprint": profile.execution["execution_fingerprint"],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("round", "actions", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--start-id", required=True)
    args = parser.parse_args()
    run(args.round.resolve(), args.start_id, args.actions.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
