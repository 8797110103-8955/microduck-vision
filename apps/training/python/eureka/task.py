"""Register the stand-up environment and PPO defaults."""

from copy import deepcopy
from functools import cache, partial
import math

from training.parameters import option
from training.runtime import DEFAULT_NUM_ENVS
from eureka.source import DEFAULT_SOURCE
from eureka.standup import restore_start
from eureka.standup_reward import FIXED_REWARD, STAND_HEIGHT_M, contact_sensors, name_ground_geoms, reward_terms

TASK_ID = "Microduck-Eureka-StandUp-Flat-v1"
BASE_TASK = "Mjlab-StandUp-Flat-Backlash-MicroDuck"
PLAIN_TASK = "Mjlab-StandUp-Flat-MicroDuck"
DESKTOP = {
    "label": "Eureka · 起立",
    "source": {
        "kind": "script", "label": "数据源脚本", "parameterKey": "eureka_source",
        "placeholder": f"自定义的数据源提供脚本，默认 {DEFAULT_SOURCE}",
        "storageKey": "microduck.training.eureka-source",
    },
    "recipe": "eureka",
    "experimentPrefix": "eureka-velstand",
    "baseline": None,
    "recordedPreview": True,
}


def base_task(target_model):
    return BASE_TASK if target_model == "xl330" else PLAIN_TASK


def source_spec_factory(target_model="xl330"):
    from mjlab.tasks.registry import load_env_cfg

    return load_env_cfg(base_task(target_model)).scene.entities["robot"].spec_fn


def environment(target_model="xl330"):
    from mjlab.envs import mdp
    from mjlab.managers import EventTermCfg, TerminationTermCfg
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(base_task(target_model))
    cfg.scene.entities["robot"] = deepcopy(cfg.scene.entities["robot"])
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = partial(name_ground_geoms, robot.spec_fn)
    # The native scene uses the XML collisions, including the unnamed legs and head.
    robot.collisions = ()
    contact_sensors(cfg)
    cfg.scene.entities["robot"].init_state.pos = (0.0, 0.0, STAND_HEIGHT_M)
    cfg.events = {name: cfg.events[name] for name in ("expand_bam_friction_fields", "reset_action_history")}
    cfg.events["reset_scene_to_default"] = EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")
    cfg.curriculum = {}
    cfg.episode_length_s = 5.0
    cfg.terminations = {name: cfg.terminations[name] for name in ("time_out", "nan_state")}
    cfg.terminations["fallen"] = TerminationTermCfg(func=mdp.bad_orientation,
                                                     params={"limit_angle": math.radians(65)})
    twist = cfg.commands["twist"]
    for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
        setattr(twist.ranges, name, (0.0, 0.0))
    for name in ("rel_standing_envs", "rel_heading_envs", "rel_turn_in_place_envs",
                 "rel_world_envs", "rel_forward_envs", "init_velocity_prob"):
        setattr(twist, name, 0.0)
    for name in ("head_pose", "body_pose"):
        cfg.commands[name].ranges = tuple((0.0, 0.0) for _ in cfg.commands[name].ranges)
    for group in cfg.observations.values():
        group.enable_corruption = False
        for name, term in group.terms.items():
            if term is not None:
                term.delay_min_lag = term.delay_max_lag = int(
                    group is cfg.observations["actor"] and name == "joint_vel"
                )
        group.terms["base_ang_vel"].func = mdp.base_ang_vel
        group.terms["base_ang_vel"].params = {}
        group.terms["projected_gravity"].func = mdp.projected_gravity
        group.terms["projected_gravity"].params = {}
        if "biased" in group.terms["joint_pos"].params:
            group.terms["joint_pos"].params["biased"] = False
    cfg.events["recorded_start"] = EventTermCfg(func=restore_start, mode="reset", params={"starts": (), "weights": ()})
    cfg.scale_rewards_by_dt = True
    cfg.rewards = reward_terms(FIXED_REWARD)
    return cfg


@cache
def _runner():
    from mjlab.rl.runner import MjlabOnPolicyRunner

    class StandUpRunner(MjlabOnPolicyRunner):
        def learn(self, num_learning_iterations, init_at_random_ep_len=False):
            return super().learn(num_learning_iterations, init_at_random_ep_len=False)

    return StandUpRunner


def register():
    from mjlab.tasks.registry import list_tasks, load_rl_cfg, load_runner_cls, register_mjlab_task

    if TASK_ID in list_tasks() and load_runner_cls(TASK_ID) is _runner():
        return
    agent = load_rl_cfg(BASE_TASK)
    agent.experiment_name = "eureka-standup"
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.num_steps_per_env = 24
    agent.max_iterations = 30
    training = environment()
    training.scene.num_envs = DEFAULT_NUM_ENVS
    register_mjlab_task(TASK_ID, training, environment(), agent, _runner())


def add_options(parser=None):
    source = parser.add_mutually_exclusive_group() if parser is not None else None
    return [
        option(source, "--eureka-source", "path", value=DEFAULT_SOURCE, source="method",
               help=f"data provider Python script (defaults to {DEFAULT_SOURCE})"),
        option(source, "--recorded-starts", "path", help="preprojected XL330 starting states"),
        option(parser, "--standup-reward", "path", help="reward Python module or JSON configuration"),
        option(parser, "--standup-trace-envs", "integer", default=1, source="method", minimum=0,
               help="number of environments to trace, up to the environment count"),
        option(parser, "--startup-forward-m-s", "number", help="positive forward command from the first step"),
        option(parser, "--gait-clock-period-steps", "integer", minimum=2,
               help="period of the startup policy's gait clock in control steps"),
        option(parser, "--startup-warm-start", "path", help="JSON configuration for a deployed walking actor"),
        option(parser, "--startup-initialization-only", "boolean", default=False,
               help="export the imported actor without doing any PPO updates"),
        option(parser, "--round-gate", "path", help="frozen startup acceptance plan for this attempt"),
    ]
