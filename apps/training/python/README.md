# MicroDuck Python 训练

提供 MicroDuck 的本地 MJLab 训练入口。桌面训练页和 CLI 共用任务注册、参数查询与启动接口。并行环境数、PPO 更新预算和 `seed` 由训练入口统一解析，各方法负责自己的训练输入。

## 训练任务

- **官方 MJLab** 沿用锁定版本的任务、环境和 PPO 配置，可通过同一入口查询和运行。
- **DeepMimic** 从完整录制或截取片段生成训练参考，支持模仿训练、baseline 对照和 walking。Python 从录制的连续区间选择可用动作，并校验身体、关节顺序、周期和教师策略数据。
- **Eureka** 从录制姿势投影训练初态，支持用独立 Python 奖励训练从启动到行走的策略，也可从已有行走 actor 初始化。训练保存奖励源码、参数和分项记录，供后续回放与分析。 [Eureka 训练说明](../../../docs/trains-eureka.md)

## 从查询到回放

任务查询返回注册的默认配置。`describe` 加载任务配置、解析参数并准备方法输入。桌面启动器从 `microduck-body-runtime` 取得仿真身体配置，再把配置和摘要交给 `run` 核对并启动训练。训练完成后由方法的 scorer 用保存点和原生回放写入 `scores.json`，也可用 `score <task> --run-dir <轮次目录>` 重跑评分。

实际生效的配置、日志、checkpoint 和可回放的 ONNX 保存在应用数据目录 `training/runs/<experimentId>/round-<编号>/`。桌面应用负责选择录制、管理轮次、原生回放和发布策略。

训练目标由所选模拟机决定。方法将录制转换为目标机型的关节状态或动作参考。`training/runs/<experimentId>/training-sources.json` 保存这份训练历史最近归档的录制机型和训练目标。桌面在选择任务时读取来源，对照当前所选模拟机显示一条转换提示。

桌面训练页与桌面 CLI 共用录制存档。DeepMimic 用 `--recording <录制 ID>` 或 `--clip <片段 ID>` 选择来源，Python 将参考动作保存在本轮的 `deepmimic-reference/`。已有参考包可在 Python 层通过 `--deepmimic-bundle` 使用。Walking 方案也由 Python 校验，内联方案在 `run` 绑定输入时归档。

Eureka 从 `--eureka-source <脚本>` 读取本机数据源，默认基于桌面启动时的工作目录解析 `./training/eureka.py`。脚本实现 `provide(context)`，返回 `training_groups` 和 `preview_starts` 两个列表。训练组包含 `id`、`weight`、`starts`，每个初态包含自己的 `id`、`recording_id`、`mcap_sha256`、`segment` 和 `tick`。预览初态另有 `label` 和用于评分的可选 `group`。上下文提供 `root`、`run_dir`、`task`、`target_model`、`resolve(path)`、`recording_intervals(recording_id)` 和 `project_start(recording_id, mcap_sha256, segment, tick)`。训练入口把脚本选出的帧投影到目标机型，并保存本轮脚本及来源。

已有投影的初态可以显式提供 `initial_state`，其结构与轮次 `starts/<id>.json` 的 `initialState` 相同。脚本可用 `source_model_kind` 标注冻结初态的录制机型。轮次保留这些初态的来源坐标和校验摘要，回放从冻结快照恢复。

Eureka 用 `foundation checkpoint` 保存各保存点的原生任务分和训练奖励分项。用 `ppo_report compare` 对比同批奖励并给出下一批所需的源码、参数与训练反馈，用 `ppo_report summarize` 汇总最终复验的峰值任务分。 [Eureka 评分与复验](../../../docs/trains-eureka.md#比较候选)
