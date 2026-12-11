# MicroDuck Python 训练

提供 MicroDuck 的本地 MJLab 训练入口。桌面训练页和 CLI 共用任务注册、参数查询与启动接口。并行环境数、PPO 更新预算和 `seed` 由训练入口统一解析，各方法负责自己的训练输入。

## 训练任务

- **官方 MJLab** 沿用锁定版本的任务、环境和 PPO 配置，可通过同一入口查询和运行。
- **DeepMimic** 从完整录制或截取片段生成训练参考，支持模仿训练、baseline 对照和 walking。Python 从录制的连续区间选择可用动作，并校验身体、关节顺序、周期和教师策略数据。

## 从查询到回放

任务查询返回注册的默认配置。`describe` 加载任务配置、解析参数并准备方法输入。桌面启动器从 `microduck-body-runtime` 取得仿真身体配置，再把配置和摘要交给 `run` 核对并启动训练。训练完成后由方法的 scorer 用保存点和原生回放写入 `scores.json`，也可用 `score <task> --run-dir <轮次目录>` 重跑评分。

实际生效的配置、日志、checkpoint 和可回放的 ONNX 保存在应用数据目录 `trainings/runs/<experimentId>/round-<编号>/`。桌面应用负责选择录制、管理轮次、原生回放和发布策略。

桌面训练页与桌面 CLI 共用录制存档。DeepMimic 用 `--recording <录制 ID>` 或 `--clip <片段 ID>` 选择来源，Python 将参考动作保存在本轮的 `deepmimic-reference/`。已有参考包可在 Python 层通过 `--deepmimic-bundle` 使用。Walking 方案也由 Python 校验，内联方案在 `run` 绑定输入时归档。
