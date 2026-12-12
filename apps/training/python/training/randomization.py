"""Sample a fixed physical variation for each training environment."""

import json
from hashlib import blake2b
from pathlib import Path
from struct import pack

ALGORITHM = "blake2b-v1"

# Use the pinned XL330 voltage ranges and the stand-up task's friction ranges.
GROUND_CONTACT_PARAMETERS = (
    {"key": "vin", "label": "BAM 供电电压", "minimum": 6.5, "maximum": 8.2, "unit": "V"},
    {"key": "vin_drop_gain", "label": "BAM 负载压降系数", "minimum": 0.0, "maximum": 0.2, "unit": "V/(N·m)"},
    {"key": "bam_friction_scale", "label": "BAM 静态与负载摩擦倍率", "minimum": 0.9, "maximum": 1.1, "unit": "×"},
    {"key": "foot_friction", "label": "足底滑动摩擦系数", "minimum": 0.7, "maximum": 1.3, "unit": ""},
)


def samples(seed, num_envs, parameters):
    # Each value is keyed by the run seed, batch size, parameter and environment.
    # CPU sampling is independent of Torch, device and the order of resets/events.
    if seed == 0:
        return {}
    result = {}
    for field in parameters:
        key, minimum, maximum = field["key"], field["minimum"], field["maximum"]
        source = blake2b(pack(">II", seed, num_envs) + key.encode("ascii"), digest_size=8, person=b"microduck-dr-v1")
        values = []
        for index in range(num_envs):
            entry = source.copy()
            entry.update(pack(">I", index))
            fraction = (int.from_bytes(entry.digest(), "big") >> 11) * 2**-53
            values.append(minimum + (maximum - minimum) * fraction)
        result[key] = values
    return result


def install(cfg, run_dir, seed, parameters):
    from mjlab.managers import EventTermCfg, SceneEntityCfg
    from mjlab.managers.event_manager import requires_model_fields

    num_envs = cfg.scene.num_envs
    archive = run_dir / "domain-randomization.json"
    archive.write_text(
        json.dumps(
            {
                "algorithm": ALGORITHM,
                "enabled": seed > 0,
                "seed": seed,
                "num_envs": num_envs,
                "parameters": parameters,
                "samples": samples(seed, num_envs, parameters),
            },
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    if seed == 0:
        return
    cfg.events["domain_randomization"] = EventTermCfg(
        func=requires_model_fields("geom_friction")(apply_samples),
        mode="startup",
        params={
            "archive": str(archive),
            "feet": SceneEntityCfg(
                "robot",
                geom_names=("left_foot_collision", "right_foot_collision"),
            ),
        },
    )


def apply_samples(env, env_ids, archive, feet):
    import torch

    plan = json.loads(Path(archive).read_bytes())
    if env_ids is not None or env.num_envs != plan["num_envs"]:
        raise ValueError("Domain randomization must be applied to the configured training batch at startup")
    values = {
        key: torch.tensor(rows, device=env.device, dtype=torch.float32).unsqueeze(1)
        for key, rows in plan["samples"].items()
    }
    robot = env.scene[feet.name]
    (motor,) = robot.actuators
    motor.vin_tensor.copy_(values["vin"])
    motor.vin_drop_gain.copy_(values["vin_drop_gain"])
    motor.friction_scale.copy_(values["bam_friction_scale"])
    motor.default_friction_scale.copy_(motor.friction_scale)
    geom_ids = robot.indexing.geom_ids[feet.geom_ids]
    env.sim.model.geom_friction[:, geom_ids, 0] = values["foot_friction"]
