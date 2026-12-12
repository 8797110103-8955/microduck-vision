"""Apply the application's MJLab scene defaults during simulation setup."""

import os
from pathlib import Path
from unittest.mock import patch

from mjlab.managers import EventTermCfg
from mjlab.scripts import train
from mjlab.terrains.terrain_entity import TerrainEntity

from training.runtime import write_snapshot

_mjlab_run_train = train.run_train


def without_env_origin_sites():
    # Each visual site is replicated in every simulation world. Skip creating the
    # sites on the terrain entity so its origins and compiled site indices stay valid.
    return patch.object(TerrainEntity, "_add_env_origin_sites", lambda _terrain: None)


def _run_train(task_id, cfg, log_dir):
    with without_env_origin_sites():
        _mjlab_run_train(task_id, cfg, log_dir)


def launch_training(task_id, cfg):
    # MJLab sends this entry point to each worker when training on multiple GPUs.
    with patch.object(train, "run_train", _run_train):
        train.launch_training(task_id, cfg)


def install_origin_report(cfg, run_dir):
    cfg.events["report_env_origins"] = EventTermCfg(
        func=_report_origins, mode="startup", params={"run_dir": str(run_dir)}
    )


def _report_origins(env, _env_ids, run_dir):
    rank = int(os.environ.get("RANK", "0"))
    filename = "environment-origins.json" if rank == 0 else f"environment-origins-rank-{rank}.json"
    origins = env.scene.env_origins.cpu().tolist()
    write_snapshot(Path(run_dir) / filename, {"rank": rank, "unit": "m", "origins": origins})
    print(f"Saved {len(origins)} environment origins to {filename}", flush=True)
