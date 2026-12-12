"""Product task provider for recorded groundcontact motion."""

from copy import deepcopy
from functools import cache
from typing import cast

from training.parameters import option
from training.randomization import GROUND_CONTACT_PARAMETERS

from .recipe import default_recipe

TASK_ID = "Microduck-DeepMimic-Velstand-Flat-v1"
RANDOMIZATION = GROUND_CONTACT_PARAMETERS
RECORDING_FLAG = "--deepmimic-recording"
CLIP_FLAG = "--deepmimic-clip-id"
DESKTOP = {
    "label": "DeepMimic · 行走模仿",
    "source": {
        "kind": "recording",
        "label": "奖励来源",
        "nameSuffix": "-deepmimic",
        "recordingFlag": RECORDING_FLAG,
        "clipFlag": CLIP_FLAG,
    },
    "recipe": "deepmimic",
    "experimentPrefix": "deepmimic",
    "recordedPreview": False,
}


def make_env_cfg(target_model="xl330"):
    from mjlab.envs import mdp
    from mjlab.managers import EventTermCfg, TerminationTermCfg
    from mjlab_microduck.robot.microduck_constants import MICRODUCK_BACKLASH_ROBOT_CFG, MICRODUCK_STANDUP_ROBOT_CFG
    from mjlab_microduck.tasks import mdp as duck_mdp
    from mjlab_microduck.tasks.backlash import make_backlash_variant
    from mjlab_microduck.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg

    recipe = default_recipe()
    cfg = deepcopy(make_microduck_velocity_env_cfg())
    # The ground-contact robot has a smaller collision model than full-collision
    # VelStand. Its 200-contact budget exhausts GPU memory at the default batch size.
    cfg.sim.nconmax = 64
    cfg.rewards = {name: deepcopy(cfg.rewards[name]) for name in recipe["task_rewards"]}
    for name, weight in recipe["task_rewards"].items():
        cfg.rewards[name].weight = weight
    cfg.curriculum = {}
    cfg.events = {
        "reset_scene_to_default": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset"),
        "expand_bam_friction_fields": EventTermCfg(func=duck_mdp.expand_bam_friction_fields, mode="startup"),
        "reset_action_history": EventTermCfg(func=duck_mdp.reset_action_history, mode="reset"),
    }
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "fallen": TerminationTermCfg(
            func=fallen,
            params={
                "minimum_height": recipe["termination"]["minimum_root_height_m"],
                "maximum_tilt": recipe["termination"]["maximum_tilt_rad"],
            },
        ),
        "nan_state": TerminationTermCfg(
            func=duck_mdp.robot_state_is_nan, params={"sensor_names": ("feet_ground_contact",)}
        ),
    }
    if target_model == "xl330":
        cfg = make_backlash_variant(cfg, deepcopy(MICRODUCK_BACKLASH_ROBOT_CFG))
    else:
        cfg.scene.entities["robot"] = deepcopy(MICRODUCK_STANDUP_ROBOT_CFG)
    # The pinned robot's InitialStateCfg leaves root z at zero; its normal
    # walking reset_base event supplies the standing height. We replaced that
    # event, so the ordinary reset must supply an explicit above-ground pose.
    cfg.scene.entities["robot"].init_state.pos = (0.0, 0.0, recipe["reset"]["nominal_root_height_m"])
    twist = cast(duck_mdp.VelocityCommandCommandOnlyCfg, cfg.commands["twist"])
    twist.ranges.lin_vel_x = (0.15, 0.15)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    twist.rel_standing_envs = 0.0
    twist.rel_heading_envs = 0.0
    twist.rel_turn_in_place_envs = 0.0
    twist.rel_world_envs = 0.0
    twist.rel_forward_envs = 0.0
    twist.init_velocity_prob = 0.0
    twist.heading_command = False
    twist.ranges.heading = None
    for name in ("head_pose", "body_pose"):
        command = cast(duck_mdp.UniformPoseCommandCfg, cfg.commands[name])
        command.ranges = tuple((0.0, 0.0) for _ in command.ranges)
    for group in cfg.observations.values():
        group.enable_corruption = False
        for name, term in group.terms.items():
            if term is None:
                continue
            # Keep the deployed velocity observation lag, but remove IMU DR/delay.
            term.delay_min_lag = term.delay_max_lag = int(group is cfg.observations["actor"] and name == "joint_vel")
            term.delay_update_period = 0
            if name == "base_ang_vel":
                term.func, term.params = mdp.base_ang_vel, {}
            if name == "projected_gravity":
                term.func, term.params = mdp.projected_gravity, {}
            if name == "joint_pos":
                term.params["biased"] = False
    cfg.scene.num_envs = recipe["num_envs"]
    cfg.sim.mujoco.timestep = recipe["physics_s"]
    cfg.decimation = 4
    cfg.episode_length_s = recipe["termination"]["maximum_episode_s"]
    cfg.seed = recipe["seed"]
    return cfg


def fallen(env, minimum_height, maximum_tilt):
    from mjlab.envs import mdp

    if getattr(env, "_training_forward_step", -1) != env.common_step_counter:
        env.sim.forward()
    return mdp.root_height_below_minimum(env, minimum_height + env.scene.env_origins[:, 2]) | mdp.bad_orientation(
        env,
        limit_angle=maximum_tilt,
    )


def make_rl_cfg():
    from mjlab.rl import RslRlPpoAlgorithmCfg
    from mjlab_microduck.tasks.microduck_velstand_env_cfg import MicroduckVelStandRlCfg

    recipe = default_recipe()
    cfg = deepcopy(MicroduckVelStandRlCfg)
    # A plain PPO config contains no frozen experts, BC optimizer or checkpoint BC.
    cfg.algorithm = RslRlPpoAlgorithmCfg(entropy_coef=0.01)
    cfg.resume = False
    cfg.seed = recipe["seed"]
    cfg.max_iterations = recipe["iterations"]
    cfg.save_interval = recipe["iterations"]
    cfg.experiment_name = "deepmimic-velstand"
    cfg.run_name = "recorded-reference"
    cfg.logger = "tensorboard"
    cfg.upload_model = False
    return cfg


@cache
def _runner():
    from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

    class ReferenceRunner(VelocityOnPolicyRunner):
        def learn(self, num_learning_iterations, init_at_random_ep_len=False):
            return super().learn(num_learning_iterations, init_at_random_ep_len=False)

    return ReferenceRunner


def register_tasks():
    from mjlab.tasks.registry import list_tasks, load_runner_cls, register_mjlab_task

    if TASK_ID in list_tasks() and load_runner_cls(TASK_ID) is _runner():
        return
    play = make_env_cfg()
    play.scene.num_envs = 64
    register_mjlab_task(TASK_ID, make_env_cfg(), play, make_rl_cfg(), _runner())


def add_options(parser=None):
    reference = parser.add_mutually_exclusive_group() if parser is not None else None
    plan = parser.add_mutually_exclusive_group() if parser is not None else None
    return [
        option(reference, "--deepmimic-clip", "path", help="saved recording clip directory"),
        option(reference, CLIP_FLAG, "text", help="saved desktop recording clip ID"),
        option(reference, RECORDING_FLAG, "text", help="complete desktop recording ID"),
        option(reference, "--deepmimic-bundle", "path", help="prepared reference motion bundle"),
        option(
            parser,
            "--deepmimic-playback",
            "text",
            choices=("finite", "cyclic"),
            help="playback for a recording clip (defaults to finite)",
        ),
        option(parser, "--deepmimic-manifest-sha256", "text", help="hash of the selected reference manifest"),
        option(plan, "--deepmimic-plan", "path", help="walking plan for the imitation run"),
        option(plan, "--deepmimic-inline-plan", "text", help="walking plan JSON with an absolute teacher ONNX path"),
    ]
