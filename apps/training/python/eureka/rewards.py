"""Register Eureka reward sources and the inputs for each preset."""

from dataclasses import dataclass, field
from pathlib import Path

from .standup_program import select_program

REWARD_ROOT = Path(__file__).parent / "validation"


@dataclass(frozen=True)
class RewardPreset:
    id: str
    label: str
    module: str
    parameters: dict = field(default_factory=dict)
    references: tuple[str, ...] = ()


RISE = ("rise_actions",)
RISE_AND_CROUCH = ("rise_actions", "crouch_actions")

# Keep presets in batch order. New rounds use the last registered preset by default.
PRESETS = (
    RewardPreset("012-controlled-rise", "012 · 支撑过渡与起身控转", "batch_012/controlled_rise.py"),
    RewardPreset(
        "012-launch-heading",
        "012 · 起步朝向、倾斜与腾空",
        "batch_012/launch_heading.py",
        {"heading": 0.9, "tilt": 2.2, "flight": 0.6},
    ),
    RewardPreset(
        "012-launch-transfer", "012 · 低位起身足底支撑", "batch_012/launch_transfer.py", {"foot_support": 1.0}
    ),
    RewardPreset(
        "012-launch-shear",
        "012 · 低位起身侧滑抑制",
        "batch_012/launch_transfer.py",
        {"uncapped_spin": True, "shear": 0.5},
    ),
    RewardPreset("012-terminal-heading", "012 · 行走完成方向校验", "batch_012/terminal_heading.py", {"tilt": 0.8}),
    RewardPreset(
        "012-teacher-launch", "012 · 前五步动作引导", "batch_012/teacher_launch.py", references=("launch_guide",)
    ),
    RewardPreset("013-seated-launch", "013 · 坐姿承重转换与起步稳定", "batch_013/seated_launch.py"),
    RewardPreset("013-guided-rise", "013 · 坐姿起身动作参考", "batch_013/guided_seated_launch.py", references=RISE),
    RewardPreset("014-straight-crouch", "014 · 蹲姿起步朝向保持", "batch_014/straight_crouch.py", references=RISE),
    RewardPreset(
        "015-reference-crouch",
        "015 · 坐姿与蹲姿双动作参考",
        "batch_015/reference_crouch.py",
        references=RISE_AND_CROUCH,
    ),
    RewardPreset(
        "016-seated-walk-heading",
        "016 · 坐姿转行走朝向保持",
        "batch_016/seated_walk_heading.py",
        references=RISE_AND_CROUCH,
    ),
    RewardPreset(
        "017-crouch-launch-heading",
        "017 · 蹲姿启动朝向纠偏",
        "batch_017/crouch_launch_heading.py",
        references=RISE_AND_CROUCH,
    ),
    RewardPreset(
        "020-regional-action",
        "020 · 双腿与头颈分区动作约束",
        "batch_020/regional_action_control.py",
        references=RISE_AND_CROUCH,
    ),
    RewardPreset(
        "029-startup-phase",
        "029 · 起身、迈步与行走分阶段评分",
        "batch_029/phase_scored_startup.py",
        references=RISE_AND_CROUCH,
    ),
    RewardPreset("030-rise-corrections", "030 · 起身转向、侧翻与中位踝关节修正", "batch_030/reward.py"),
    RewardPreset(
        "032-middle-ankle",
        "032 · 中位起身踝关节短程引导",
        "batch_032/reward.py",
        {"reference_weight": 4.0, "crouch_reference_weight": 8.0},
        (*RISE_AND_CROUCH, "middle_ankle_guide"),
    ),
    RewardPreset(
        "033-seated-load-transfer",
        "033 · 坐姿足底承重与起身衔接",
        "batch_033/reward.py",
        {"reference_weight": 4.0, "crouch_reference_weight": 8.0},
        (*RISE_AND_CROUCH, "middle_ankle_guide"),
    ),
)
DEFAULT_REWARD = PRESETS[-1].id
REWARDS = {preset.id: preset for preset in PRESETS}


def select_registered_reward(reward_id, step_dt, *, startup_forward_m_s):
    preset = REWARDS[reward_id]
    parameters = dict(preset.parameters)
    if preset.references:
        from .validation.batch_030.reward import CROUCH_LAUNCH_ACTIONS, MIDDLE_ANKLE_GUIDE, SEATED_RISE_ACTIONS

        references = {
            "rise_actions": SEATED_RISE_ACTIONS,
            "crouch_actions": CROUCH_LAUNCH_ACTIONS,
            "launch_guide": SEATED_RISE_ACTIONS[:5],
            "middle_ankle_guide": MIDDLE_ANKLE_GUIDE,
        }
        parameters.update((key, [list(row) for row in references[key]]) for key in preset.references)
    forward = 0.25 if startup_forward_m_s is None else startup_forward_m_s
    return select_program(
        REWARD_ROOT / preset.module, parameters, step_dt, startup_forward_m_s=forward, reward_id=reward_id
    )
