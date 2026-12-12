"""Describe the training settings shared by the native clients and Python runner."""

from pathlib import Path

SEED_MAX = 2**31 - 1
COUNT_MAX = 2**32 - 1
DEFAULT_TASK_ITERATIONS = 30
DEFAULT_TASK_SEED = 42


def option(
    parser,
    flag,
    kind,
    *,
    default=None,
    value=None,
    source="request",
    minimum=None,
    maximum=None,
    choices=(),
    choice_labels=None,
    help=None,
    label=None,
):
    name = flag.removeprefix("--").replace("-", "_")
    if choice_labels:
        choices = tuple(choice_labels)
    if parser is not None:
        if kind == "boolean":
            parser.add_argument(flag, action="store_true", help=help)
        else:
            arg_type = {"integer": int, "number": float, "path": Path, "text": str}[kind]
            parser.add_argument(flag, type=arg_type, default=default, choices=choices or None, help=help)
    return {
        "key": name,
        "kind": kind,
        "flag": flag,
        "defaultValue": default if value is None else value,
        "defaultSource": source,
        "minimum": minimum,
        "maximum": maximum,
        "choices": list(choices),
        "help": help,
        "label": label,
        "choiceLabels": choice_labels or {},
    }


def common_options(parser=None, *, values=None, domain_choices=("on", "off")):
    values = values or {}
    return [
        option(
            parser,
            "--num-envs",
            "integer",
            value=values.get("num_envs"),
            source="application",
            minimum=1,
            maximum=COUNT_MAX,
            label="并行环境数",
        ),
        option(
            parser,
            "--iterations",
            "integer",
            value=values.get("iterations"),
            source="task",
            minimum=1,
            maximum=COUNT_MAX,
            label="迭代数",
        ),
        option(
            parser,
            "--seed",
            "integer",
            value=values.get("seed"),
            source="task",
            minimum=0,
            maximum=SEED_MAX,
            label="随机种子",
        ),
        option(
            parser,
            "--terrain",
            "text",
            value=values.get("terrain"),
            source="task",
            choices=(values["terrain"],) if values.get("terrain") is not None else (),
        ),
        option(
            parser,
            "--domain-randomization",
            "text",
            value=values.get("domain_randomization"),
            source="task",
            choices=domain_choices,
        ),
        option(
            parser,
            "--report-env-origins",
            "text",
            default="off",
            source="application",
            choices=("off", "on"),
            help="Save the initial XYZ origin of each environment in meters",
        ),
        option(
            parser,
            "--live-preview",
            "text",
            default="off",
            source="application",
            choices=("off", "on"),
            help="Output pose frames from the first training environment",
        ),
        option(parser, "--initialization", "path", help="explicit parent checkpoint request"),
    ]


def ppo_values(agent):
    algorithm = agent.algorithm
    return {
        "algorithm": algorithm.class_name,
        "steps_per_env": agent.num_steps_per_env,
        "learning_rate": algorithm.learning_rate,
        "schedule": algorithm.schedule,
        "num_learning_epochs": algorithm.num_learning_epochs,
        "num_mini_batches": algorithm.num_mini_batches,
        "save_interval": agent.save_interval,
    }


def requested_values(args, supplied_flags, method_options=()):
    values = {}
    for field in [*common_options(), *method_options]:
        key = field["key"]
        if field["flag"] not in supplied_flags:
            values[key] = None
            continue
        value = getattr(args, key, None)
        if isinstance(value, Path):
            value = str(value)
        if key in {"domain_randomization", "report_env_origins", "live_preview"} and value is not None:
            value = value == "on"
        values[key] = value
    return values


def effective_values(cfg, domain_randomization):
    terrain = cfg.env.scene.terrain
    return {
        "num_envs": cfg.env.scene.num_envs,
        "iterations": cfg.agent.max_iterations,
        "seed": cfg.agent.seed,
        "environment_seed": cfg.env.seed,
        "terrain": terrain.terrain_type if terrain is not None else None,
        "domain_randomization": domain_randomization,
        **ppo_values(cfg.agent),
    }


def registered_options(cfg, method):
    enabled = method is None or cfg.agent.seed > 0
    values = effective_values(cfg, enabled)
    values["domain_randomization"] = "on" if enabled else "off"
    fields = common_options(values=values)
    for key, value in ppo_values(cfg.agent).items():
        kind = "number" if isinstance(value, float) else "integer" if isinstance(value, int) else "text"
        fields.append(
            {
                "key": key,
                "kind": kind,
                "flag": None,
                "defaultValue": value,
                "defaultSource": "task",
                "minimum": None,
                "maximum": None,
                "choices": [],
                "choiceLabels": {},
                "help": None,
                "label": None,
            }
        )
    if method is not None:
        fields.extend(method.add_options())
    return fields
