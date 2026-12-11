# MicroDuck 启动到行走训练

## 最终目标

**在平地 XL330 Backlash 上，从深蹲 A、坐低 B、中位或站姿恢复真实录制初态，在同一仿真会话内响应前向指令并进入持续行走。** 策略可以直接迈步，也可以先完成一段过渡再交给步行策略。过渡是否经过完整站姿、采取哪条动作轨迹、何时接管，均可作为候选方案比较。坐低 B 开局的腿部接地属于合法支撑。

每条启动回放共 5 s，按末 2 s 的机身前向速度、左右脚交替支撑、姿态和触地判定是否持续行走。正式验收使用留出初态，四类各至少 90% 通过。另记录启动期最后一次非足底触地、方向偏差和漂移。零命令起立、站稳时长和站姿保持用于定位问题和比较起立基线。 [启动验收口径](#从启动进入持续行走)

当前进度为**训练基础轮 001，完整 ONNX 验收待完成**。关闭本轮前，须对同一候选核对 PyTorch 与导出 ONNX 的动作，使用冻结的 checkpoint 在桌面原生回放四类独立留出初态，各组至少 20 条且各自达到 90%，并完成预定的方向、触地和多 seed 对照。 [比较候选](#比较候选)

当前注册任务 `Microduck-Eureka-StandUp-Flat-v1` 默认提供零命令起立对照，沿用官方平地起立的身体、观测顺序和 PPO 配置。`--startup-forward-m-s` 在同一任务中启用单策略启动训练，从第一拍施加前向指令，由同一个策略控制全回合。桌面原生回放也支持冻结步行策略接管。未来若训练这种组合，接管前后的回报应属于同一回合，让启动阶段的动作获得后续行走的反馈。 [训练入口](../apps/training/python/train.py) · [Eureka 轮次绑定](../apps/training/python/eureka/run.py) · [原生接管回放](../apps/desktop/src-tauri/src/training/preview.rs)

## 1. 选片并冻结训练输入

使用仓库固定的 `vendor/microduck_rl` 与 [训练项目依赖](../apps/training/pyproject.toml)。本机训练使用 Python 3.12、CUDA 版 PyTorch 与兼容的 NVIDIA 驱动。运行前记录代码版本、训练依赖版本和目标模拟机 ID。

在 Windows 上从 `%APPDATA%/microduck-vision/recordings/<录制 ID>/runtime.mcap` 读取原始录制。以下片段均来自 XL330 groundcontact/backlash 仿真。区间包含首末 tick，录制里的接地用原模型 geom 表解释。

| 用途 | 录制 ID | Tick | 仿真时间 | 形态 |
| --- | --- | --- | --- | --- |
| `low-a` 初态 | `crouch-1795452546188-10300-1795452612955-3` | 96–100 | 1.92–2.00 s | 约 47 mm，双脚接地 |
| `low-b` 初态 | `sitstand-1795452546188-10300-1795452644713-6` | 122–126 | 2.44–2.52 s | 约 59 mm，双脚与两侧腿部接地 |
| `stand-start` 初态 | `alpha-stand-1795452546188-10300-1795452580578-1` | 217–222 | 4.34–4.44 s | 约 116 mm，双脚接地 |
| `stand-goal` 目标 | 同一条 `alpha-stand` | 223–228 | 4.46–4.56 s | 用该段高度和腿部关节角的中位数 |
| `stand-eval` 评估 | `sitstand-1795452546188-10300-1795452637397-5` | 125–130 | 2.50–2.60 s | 独立录制的站姿保持 |
| `middle` 训练初态 | `ground_pick-1795452546188-10300-1795452628871-4` | 99–101 | 1.98–2.02 s | 约 87 mm，保留录制速度 |
| `mid-rise` 诊断锚点 | 同一条 `ground_pick` | 104–108 | 2.08–2.16 s | 约 87 mm，双脚接地，保留录制速度 |

为每个片段保存录制 ID、MCAP SHA-256、segment、episode、运行与执行代次、用途、首末 tick 和仿真时间。验证帧连续、采样间隔约 20 ms，并从连续原始帧取速度差分所需的邻帧。用现有 `scan` 找到连续区间，再用 `export_source` 导出 `source-context.json` 和 `source-frames.jsonl`。该导出器要求录制包含有效的 61D/14D 策略跟踪。新录制按同样字段建清单。筛选和正式复验分别锁定低位初态，优先使用独立录制。同一条录制拆分时，也要检查训练和评估用到的差分邻帧是否重叠。 [录制读取与导出](../apps/desktop/src-tauri/src/runtime/recordings/deepmimic.rs)

校验上表的输入文件时使用以下 SHA-256。

| 录制 | `runtime.mcap` SHA-256 |
| --- | --- |
| `crouch` | `c08e112e52d4ef420fabebb113197bd7d468498bd9cce4dd238e724853a731ba` |
| `sitstand` #6 | `50c14436dcf4ee09da241b983eb3558524450074d6348b4301248662825fdf13` |
| `alpha-stand` | `39a519d34274956005494ea8ae8f06364b40772cb282963df0a6d38cb14d0469` |
| `sitstand` #5 | `5d0825b96949964f75cc0e87d35fcf50af1909de4b0c6519295198c15c683dd0` |
| `ground_pick` | `7997b679c6cfa01a11ac81af4a120eafbdb0b944fc47ce673207ff2fa18cabbe` |

## 2. 在 XL330 Backlash 模型上恢复状态

使用应用解析后的官方 XL330 身体与 BAM 参数。选用 `robot_groundcontact_backlash.xml` 及 `scene_backlash.xml`，物理步长 5 ms，每次控制执行 4 个子步，控制频率 50 Hz。通过 `describe` 取得关节、动作、观测和周期，交给 Rust 解析出 `simulation-profile.json` 与 `bam-fit.json`。训练和回放核对模型哈希、执行 fingerprint、关节顺序、动作零点和尺度。对照阶段关闭域随机化、观测噪声及课程，同时核对官方配置里继承的摩擦、质心扰动、命令采样和观测延迟。保留已解析的确定性执行器延迟，关节速度观测延迟固定为一个控制步。 [身体解析与启动](../apps/desktop/src-tauri/src/training/process.rs) · [训练配置解析](../apps/training/python/training/runtime.py)

| 数据 | 恢复方式 |
| --- | --- |
| Root 位姿 | 用 `trunkPosition` 与 `trunkQuaternion`，单位 m，四元数顺序 `wxyz`。平移 XY 到环境原点，保留地面相对高度和倾角。调整 yaw 时同步旋转世界系速度。 |
| Root 速度 | `baseVelocity` 前三项为世界系线速度，后三项为机身局部角速度。写 MJLab root 时将角速度转到世界系。写 MuJoCo freejoint 时按其局部角速度约定处理。 |
| 关节位置与速度 | 按名称分别恢复 XL330 的 `motorPositions` 和 `passivePositions`，同一连续段内分别做中心差分求速度，段端点用单边差分。策略使用 14 个输出侧编码器通道。历史 HD1910 保存点仍使用其原先合成的输出侧关节状态。 |
| 站姿目标 | 默认目标高度 115 mm，髋、膝、踝目标来自解析后的任务 home。`stand-goal` 的录制中位数约 115.80 mm，用于核对。 |

在 MJLab 和桌面 MuJoCo 分别恢复同一帧，在第一步控制前比对 root、两个关节坐标、脚端及接触，并记录数值容差。低位 B 允许初始腿部接地，在回放中观察它如何转为脚底支撑。历史低位 A 有多处超出 HD1910 限位，记录在历史轮次中。 [原始录制投影](../apps/desktop/src-tauri/src/runtime/recordings/deepmimic.rs) · [Eureka 状态恢复](../apps/training/python/eureka/standup.py)

每次 reset 只写入对应环境。把恢复后的输出侧关节角用作保持目标，用 `(hold_target - home) / action_scale` 初始化上一拍动作，将执行器延迟队列填成同一保持目标，同时重置奖励进展缓存。策略从第一个控制步接管。先分别跑固定恢复角与固定录制 `policy.appliedTargets` 两个物理对照，前者核对姿态能否静态保持，后者测录制目标接管时的回弹与支撑变化。 [桌面动作历史](../apps/desktop/src-tauri/src/runtime/policy/inference/core.rs)

## 3. 建立零命令起立基线

当前起立基线的 Actor 按顺序读陀螺仪 `0..3`、投影重力 `3..6`、相对 home 的关节位置 `6..20`、关节速度 `20..34`、上一拍原始动作 `34..48` 和命令 `48..61`，区间右端不含。速度、头部、身体命令全部为零。14 维动作按 `home + scale × action` 解码，动作顺序、限位与过滤沿用解析后的部署合同。训练回合最多 250 步，倾角超过 65° 或非有限状态时提前结束。低位和站稳后都继续采样。零命令诊断按完整 250 步独立评分。

### 固定奖励

MJLab 注册任务的固定对照采用 `hold = 1.0`、`progress = 0.2`、`action_rate = -0.02`。一次短训和 ONNX 回放可验证链路。归档固定对照时，保存四类初态的零命令得分、首次失败阶段和实际生效的奖励。

控制步先应用动作并推进物理，刷新派生状态，再读 reset 前的状态计算奖励。用 MJLab `RewardManager` 的 `scale_by_dt=True` 乘一次 0.02。进展缓存在每个环境独立更新，每步写一次，reset 后从该回合开局开始计算。

给分取决于当前接触和姿态、相邻步的高度变化、相邻动作差。验算时把同一个物理转移和相同历史放在回合的不同步号，分项和总奖须一致。参考录制提供初态和计算样本。每版冻结有效公式、权重、尺度、单位和触发条件，保存逐项原值与加权贡献。通过快照验算后，用同一批初态的配对训练和原生回放确认奖励改动是否带来行为改善。

```text
pose(s) = exp(-((z - z_goal)/0.035)^2
              -(tilt/0.26)^2
              -mean(((q - q_goal)/0.35)^2))

stable(s) = (feet/2) * exp(-(norm(omega)/0.5)^2 - slip/0.08^2)
hold      = pose(s_next) * stable(s_next) * no_other_contact(s_next)

u(s)      = clamp((z - z_start)/(z_goal - z_start), 0, 1)
delta_u   = u(s_next) - u(s_prev)
support   = 1 if feet(s_next) >= 1 and no_other_contact(s_next) and tilt(s_next) <= radians(25) else 0
progress  = support * max(delta_u, 0) + min(delta_u, 0)
# 目标比开局高不超过 5 mm 时，progress 为 0。

action_rate = mean((a_t - a_prev)^2)
reward_step = 0.02 * (1.0 * hold + 0.2 * progress - 0.02 * action_rate)
```

`z` 以 m 计。倾角为机身上轴与世界上轴夹角，角度和关节角以 rad 计，`omega` 以 rad/s 计。脚数 `feet` 为本步接触地面的足底数，其他机器人碰撞体触地时 `no_other_contact` 为 0。训练与桌面回放都使用 groundcontact XML 的碰撞集合。`slip` 为接地脚的平均水平速度平方，无脚接地时取 0。双脚稳站在目标位且动作恒定时，本步得分 0.02。高度差 60 mm 的开局上升 2 mm，若满足支撑和倾角门槛，进展项贡献约 +0.000133。下降 2 mm 的对应贡献约 −0.000133。腾空或腿部还接地时正进展归零。另核对 reset 时上一回合的进展对新回合无贡献。

### 运行顺序

1. **单环境预检。** 从 `low-b` 选第 124 帧跑满 250 步，验证冷启动、接触、各项奖励、终止与记录。低位 A 通过投影及支撑检查后，再按同样流程接入。
2. **训练链路预检。** 用 seed 0、16 环境、每环境 24 步 rollout、2 次 PPO 更新验证参数更新、checkpoint 和 ONNX。比对导出前后相同 61D 输入的 14D 动作，核对初始 actor/critic 哈希和 ONNX 哈希。训练的收益由后续回放判定。
3. **联合训练。** 固定对照按 A、B、中位、站姿 30%、30%、20%、20% 抽形态，组内等概率选合法初态。经过首 10 步物理核对的途中快照可另建组，从 B 和中位各自划出 25% 配额。用独立 reset RNG，保存实际开局计数。固定奖励与奖励候选共用初态、PPO 超参数和预算。同 seed 用 `update-000` 核对 actor 与 critic 初值。采样对照冻结奖励，只改变初态配额。
4. **记录起立基线。** 从同一组筛选初态回放固定目标和固定奖励策略。记录每种形态的成功数、首次站稳时间、失败阶段和分项奖励走势，归档配方、checkpoint 和回放。涉及启动能力的实验用同一批初态另跑直接起步和候选启动方案。

筛选未通过时，按第一处物理失败调整下一组实验。若 `update-000` 的 A 或站姿已失败，先确认初始化与桌面观测合同，再用能恢复 A 和站姿的父模型起跑。父模型过关后，用同一初始化做配对。B 迟迟没有脚底独立支撑时，先核对腿部接触，再比较合法原始开局和已经通过开环复现的支撑前快照。中位抬升后失稳时，按同一回放窗口核对脚滑、角速度与 `hold` 的实际贡献，一次只变更一个尺度或门槛。

PPO 从固定版本的官方起立配置取 512/256/128 ELU 网络和观测归一化，ONNX 随模型导出归一化参数。`round-input.json` 保存有效 PPO 和环境配置。使用桌面训练页，或使用同一二进制执行 `--training-run <config目录> <request.json>`。请求按下例填写，替换模拟机和数据源脚本路径。Eureka 在 `update-000` 记录初始策略。默认 30 次 PPO 更新。当预算是 10 的正倍数时，后续导出十个等间隔评分点。其他预算只导出最终点，可用于预检。 [任务注册入口](../apps/training/python/training/tasks.py) · [训练轮次与导出](../apps/training/python/training/rounds.py)

训练页的「数据源脚本」默认相对于运行目录使用 `./training/eureka.py`，自定义路径保存在浏览器。脚本返回训练分组和预览初态，训练入口负责投影和归档。CLI 也可用 `train --machine <ID> --eureka-source <脚本路径>` 启动。评分阶段从预览初态回放保存点，将逐项结果写入 `scores.json`。 [数据源脚本接口](../apps/training/python/README.md)

桌面训练页与 CLI 使用同一套 Python 注册和启动接口。CLI 用 `tasks` 列出任务，用 `tasks --task Microduck-Eureka-StandUp-Flat-v1` 查询注册默认配置。实际轮次保存 `request.json` 和 `run-result.json`，后者给出请求与生效参数的差值、完成的更新数和实际继承的检查点组件。

```json
{
  "program": "uv",
  "args": ["run", "train", "Microduck-Eureka-StandUp-Flat-v1", "--eureka-source", "D:/microduck-vision/target/training/eureka.py", "--num-envs", "16", "--seed", "0", "--iterations", "2", "--standup-trace-envs", "16"],
  "virtualMachineId": "XL330 模拟机 ID",
  "experimentId": "eureka-preflight",
  "recipe": "eureka",
  "teacherMotionProvenance": "python-source:D:/microduck-vision/target/training/eureka.py"
}
```

## 4. 用原生回放评分

训练过程中每次导出可预览的 ONNX，都随轮次保存。在桌面端打开「训练 → 策略发布」，选择「Eureka · 起立」、训练轮次、对应机型的模拟机、保存点和起始姿势。点「预览」在 3D 场景从第 0 步播放。点「临时添加到 ONNX」可在本次启动的 ONNX 页选用同一模型，开启控制环或开始采集时按登记的姿势初始化。点「刷新训练结果」可读取新导出的保存点。

训练产物位于数据目录 `training/runs/<experimentId>/round-<四位轮次>/`。数据源的 `round.json` 使用 `taskId: "Microduck-Eureka-StandUp-Flat-v1"`。`data-source.json` 使用 `version: 1`，包含 `id`、`name`、新轮次的 `modelKind: "xl330"`、`recordings`（`role`、`recordingId`、`mcapSha256`），以及两个初态清单。`trainingGroups` 的每组是 `{"id":"low-b","weight":0.3,"starts":["low-b-124"]}`，各组权重之和为 1。`previewStarts` 登记用于诊断与验收的 `id` 和 `label`。所有初态投影保存在 `starts/<id>.json`，XL330 初态包含独立的 `backlash.positions` 与 `backlash.velocities`。启动时会核对录制哈希和帧，拒绝同源训练与预览初态间距 ≤ 2 tick，覆盖中心差分邻帧。正式样本须另行冻结并核对来源。每个保存点在 `checkpoints/<id>/` 保存 ONNX、`artifact.json` 和 `checkpoint.json`。训练页用保存点清单读取权重路径、哈希和更新次数。

### 零命令起立诊断

起立基准使用桌面可执行文件的 `preview` CLI 批量回放。给出 `--machine`、`--run-id`、`--checkpoint` 和 `--start-id` 选择与训练页相同的保存点与初态。CLI 与训练页共用应用的 ONNX 推理和 MuJoCo，按轮次合同加载对应机型场景，校验源录制并恢复初态，执行零命令。 [桌面 CLI](../apps/desktop/src-tauri/src/cli.rs) · [原生回放入口](../apps/desktop/src-tauri/src/training/preview.rs) · [产物加载器](../apps/desktop/src-tauri/src/training/policy_artifacts.rs)

每个 case 先落盘第 0 步、实际输入和执行合同，再记录 50 Hz 原始样本直到结束。独立评分器读取落盘数据，核对初态、模型、ONNX、步号、间隔和零命令，再从四元数、速度与碰撞恢复评分指标。保存每条回放的样本哈希和独立评分。桌面生成的摘要用于交叉核对，训练环境回放用于诊断和初筛。

从 `apps/training/python` 调用下面的命令。`cases.json` 使用 `low-a`、`low-b`、`middle`、`standing` 四个键，每项给出登记在 `previewStarts` 的初态 ID 数组，四组交错回放。起立基准的 `screen` 每组 5 条，四组最低分别为 5、4、4、5。中位初筛至少用两份独立 MCAP，每份最多 3 条。复验起立基准使用 `--gate acceptance`，每组至少 18/20。中位另须来自至少三份独立 MCAP，每份最多 10 条、各自通过率至少 80%，且本轮与所有父轮次的训练均未使用这些录制。中位初筛和复验均从录制初态开局，途中快照只进入诊断。证据缺失或回放异常时计失败并写入报告。

```powershell
python -m eureka.validation.standup_review audit-reward --round $round --output $rewardAudit
python -m eureka.validation.standup_review replay --desktop $exe --config $config --round $round --checkpoint update-050 --machine $machine --cases $cases --gate screen --output $scores
```

奖励验算读取 `reward-config.json`、`reward-steps.jsonl`，复算记录的原值、加权分项和总奖。默认跟踪首个训练环境，短训用 `--standup-trace-envs 16` 记录全部。`reset-counts.json` 记录所有环境的实际开局次数。回放的行为评分独立于训练给分。

`audit-reward` 可以通过 `--start-id`、`--env`、`--first-step` 和 `--last-step` 提取指定步区间。`replay --rules <JSON>` 接收指定阈值，初筛和正式验收只允许使用默认门槛或更严的门槛。诊断清单里的项可用带 `id` 和 `origin` 的对象，将原始开局 `recorded` 和过渡开局 `transition` 分开汇总。

对照同一动作序列时，准备一个包含 14 维动作数组的 JSON。MJLab 和桌面各从同一个初态执行，`compare-controls` 按初态 ID 和控制步导出两侧原值、差值和首个超容差位置。

```powershell
python -m eureka.validation.controls --round $round --start-id $start --actions $actions --output $mjlab
$native = (& $exe --config-dir $config preview --machine $machine --run-id $run --checkpoint $checkpoint --start-id $start --actions $actions | ConvertFrom-Json).logPath
python -m eureka.validation.standup_review compare-controls --left "$mjlab/reward-steps.jsonl" --right $native --env 0 --output $diff
```

每次切换姿势都在回合之间执行。关掉上一会话，恢复下一 case 的记录帧与固定扰动，重建观测、动作与延迟历史，核对第 0 步后从第一拍开始执行同一个策略。中位初筛与正式用例的第 0 步高度须在 75–100 mm。回合内靠策略从当前姿势过渡到站稳，再保持到第 250 步。将不同姿势交错回放，并复跑相同初态检查结果是否受前一条影响。

| 指标 | 验收规则 |
| --- | --- |
| 低位或中间高度起立 | 最晚在第 150 步完成首个连续 10 步的站稳窗口。窗口内高度 105–130 mm、倾角 ≤ 15°、机身角速度 ≤ 0.5 rad/s、竖直速度绝对值 ≤ 0.05 m/s，且仅双脚触地。首个窗口确认后保持到第 250 步，继续满足姿态、速度和无非足底触地条件。保持段至少 90% 的步数双脚接地，最后 50 步须连续满足完整站稳条件。 |
| 站姿保持 | 第 1–250 步保持高度 ≥ 95 mm、倾角 ≤ 20°、无非足底触地。全程双脚接地率至少 90%，最后 50 步连续满足完整站稳条件。 |
| 站稳时间 | 报告首个确认窗口的起点和完成步，以及最长连续站稳步数。 |
| Match | 四类各至少 18/20，并单独核对中位的录制覆盖和逐录制通过率。 |

报告按每类初态分别列出支撑转换、抬升、站稳、站稳后跌倒和通过数。同步记录首个达标步、最后一次非足底接地、水平漂移和脚滑。瞬间高度只用于定位运动阶段。

支撑转换取连续三帧仅双脚底触地的第一帧。之后首次仅双脚底触地且高度达到 105 mm 时记为有支撑抬升，同时记录当步倾角、角速度和竖直速度。从首次有支撑抬升之后找第一个连续站稳窗口，确认后的跌倒、非足底触地或姿态超限计失败。事件跨 PPO rollout 连续统计。

Match 按物理行为评分，允许策略走不同的起立轨迹。每个 case 仍需通过初态恢复与数据完整性校验。定义初态时固定关节构型、root 位姿、速度、接触、目标模型、来源和扰动。正式初态独立于训练和调参。逐步保存时间、躯干高度、倾角、角速度、左右脚与非足底接触、躯干 XY、实际动作及奖励分项。用构造轨迹验证第 150 步刚达标、双脚占比恰好 90%、提前终止、站稳后再跌及单组恰好 90% 等边界。

### 从启动进入持续行走

先冻结已能从站姿走起来的步行策略和指令。在低位 A、低位 B、中位与站姿上，从同一批初态配对回放直接起步（`afterStep = 0`）和候选接管时机。`afterStep` 是切换前由起立 ONNX 执行的步数。XL330 诊断使用 `velstand`、10 步斜坡和 `0.25 m/s`，250 步覆盖完整的 5 s。切换保留物理状态与执行器历史，步行策略以最近已施加目标初始化上一拍动作。 [原生回放入口](../apps/desktop/src-tauri/src/training/preview.rs)

单策略全回合回放时，方案 JSON 省略 `walkPolicy`，设 `afterStep=0` 和 `rampSteps=1`，`forwardMS` 取训练用的 `--startup-forward-m-s`。此时策略从第 1 步收到完整前向指令且全程使用同一 ONNX。与 VelStand 直接起步对照时，只在对照方案加上 `walkPolicy: "velstand"`，沿用相同的指令时序。 [单策略原生配对入口](../apps/training/python/eureka/validation/foundation.py)

```powershell
@{walkPolicy = 'velstand'; afterStep = 0; rampSteps = 10; forwardMS = 0.25} |
  ConvertTo-Json | Set-Content -Encoding utf8NoBOM $plan
$native = (& $exe --config-dir $config preview --machine $machine --run-id $run --checkpoint $checkpoint --start-id $start --steps 250 --startup-walk $plan | ConvertFrom-Json).logPath
python -m eureka.validation.startup_review $native
```

`$native` 取 CLI 输出的 `logPath`，指向应用日志目录中的 `preview-<ID>.jsonl`。末 2 s 高度始终 ≥ 95 mm、倾角 ≤ 25°、无非足底触地，机身前向均速 ≥ 0.08 m/s，且至少出现 3 次左右单脚支撑交替。每次单脚支撑须连续 2 步，最后一次交替距离结束最多 25 步。另报启动期最后一次非足底接地、相对初始朝向的位移和末态偏航，用于诊断步行接管与方向保持。正式批次在冻结方案后用每组至少 20 条留出初态，四组各至少 90%。中位沿用本节要求的独立录制覆盖。 [独立评分器](../apps/training/python/eureka/validation/startup_review.py)

回放与应用诊断共用 JSONL 日志字段 `timestamp_ms`、`app_session_id`、`category`、`level`、`event` 和 `context`。时间戳采用 Unix 毫秒，回放事件使用 `training.preview` 类别。各批次通过 `training.preview_log.read_scored_preview` 读取并校验采样摘要。 [共享日志读取](../apps/training/python/training/logs.py)

坐姿回归测静坐、坐稳后头部指令突变、坐稳后模拟后仰扰动。步行回归单独测直走的方向保持、左右转和走停。各场景分别达到 90%，并报告相对冻结父版本的退化。 [官方坐姿训练记录](../vendor/microduck_rl/docs/sitstand_policy.md) · [官方步行与起立训练记录](../vendor/microduck_rl/docs/velstand_policy.md)

## 5. 用 Eureka 迭代奖励

启动任务把[持续行走的成功条件](#从启动进入持续行走)作为 Eureka 的任务指标。给 Eureka 环境代码、任务描述、可用信号及单位、训练分项曲线与端到端回放结果。现有三项固定奖励用于起立对照，VelStand 直接起步用于启动对照。候选可以通过 Python 改公式或新增分项，也可以通过 JSON 覆盖既有参数。每个候选记录父版本、改动、关联的失败回放和预期改善指标。新公式先用同一批状态快照核对给分方向与量级，再用启动回放验证训练后的策略。

例如只调进展权重时，可以沿用固定公式。把候选 JSON 的绝对路径用 `--standup-reward` 传入 Python CLI 或桌面 `--training-run` 请求的 `args`。任务校验覆盖项，将生效参数写入运行目录。父候选、假设和目标指标记录在该轮实验台账。

```json
{
  "overrides": { "progress_weight": 0.4 }
}
```

### 加载 Python 奖励候选

轮次校验和候选 Python 源码放在 `apps/training/python/eureka/validation/`。训练入口按请求加载奖励，运行目录保留当时的源码快照和校验结果。

训练基础轮 001 的单策略奖励和校验统一在 `foundation.py`。历史三次尝试的编号用于定位原始运行。按历史口径复跑奖励时，使用原运行目录保存的 `reward-program.py`。

1. **Python 奖励短训。** 用 `python -m eureka.validation.foundation audit --round $round` 核对 PPO 更新、ONNX 导出与逐步奖励。审计读取该 run 保存的 Python 奖励源码。
2. **起立 actor 适配。** 传入 `--startup-forward-m-s 0.25` 与 `--standup-reward <foundation.py 绝对路径>`，从首拍开始执行单策略全回合。奖励读取交替单脚支撑、恢复后的再次触地和末两秒完整步态。原生评分器用实际位移核对步态。历史尝试的最终诊断为 0/20。
3. **VelStand actor 初始化。** 沿用相同奖励，用 `foundation preflight` 核对零更新和原 VelStand 对照。PPO 训练完成后，用 `foundation review --preflight-report <预检报告>` 比对训练前后的原生回放。历史尝试的零更新和 50 次更新后均为 20/20。坐低 B 末态偏航中位数约 124°，最后一次非足底触地延到第 45 拍，中位偏航也有退化。该保存点留作训练候选和配对对照。 [统一奖励与校验入口](../apps/training/python/eureka/validation/foundation.py)

`--startup-warm-start <JSON>` 接收 `onnx`（相对清单的路径或绝对路径）、`learningRate` 和 `explorationStd`。加载时核对关节、动作、观测合同和 CPU 推理，冻结导入的 actor 归一化，初始化新 critic 和优化器。先加 `--startup-initialization-only` 导出 `update-000` 做原生预检，再以同一配置去掉该参数运行 PPO。 [行走 actor 加载](../apps/training/python/eureka/startup_actor.py)

完整候选可用 `--standup-reward <绝对路径\candidate.py>` 直接加载。有可调参数时传下面的 JSON，`module` 相对于候选 JSON 所在目录解析。

```json
{
  "module": "candidate.py",
  "parameters": { "lift_weight": 3.0 }
}
```

候选在单个 Python 文件内声明分项名称，计算函数每项返回一个浮点张量，每个环境一项。分项内应用参数权重，MJLab 统一乘以控制步长。函数应逐环境计算，CPU 审计会逐条从保存的张量输入复算。可用信号包括高度及其前一拍、足底和其他部位触地、机身速度、命令和动作差，完整字段记录在 `reward-config.json`。 [候选接口](../apps/training/python/eureka/standup_program.py)

```python
REWARD_TERMS = ("supported_lift",)

def evaluate(signals, parameters):
    supported = (signals["left_sole"] + signals["right_sole"]) > 0
    lift = (signals["height_m"] - signals["previous_height_m"]).clamp_min(0)
    return {"supported_lift": parameters["lift_weight"] * supported * lift}
```

`describe` 通过标准输出返回输入摘要。桌面和 CLI 的启动器把摘要传给 `run`，如果候选源码或参数期间改变，训练进程会拒绝启动。`run` 在本次轮次目录保存 `reward-program.py` 和参数。`audit-reward` 核对存档源码的哈希，重算逐步分项与总奖励。启动能力用 `eureka.validation.startup_review` 从原生回放评分。 [独立奖励审计](../apps/training/python/eureka/validation/standup_review.py)

### 比较候选

阶段 30 的起身、接步与行走奖励集中在同一个 Python 文件，起身和踝关节参考也随文件保存。CLI 可直接将此文件传给 `--standup-reward`。桌面和 CLI 仍按应用数据目录中各轮保存的奖励源码与参数复现历史结果。 [阶段 30 奖励](../apps/training/python/eureka/validation/batch_030/reward.py)

启动奖励搜索可用仓库里的 `foundation_reward.json` 重建历史支撑与偏航奖励，包含原来的权重和物理尺度。Agent 记录共同训练起点，包括冻结的 XL330 初态与抽样、actor 初始化、PPO 参数、候选预算和整数 `seed`。正式复验另声明五个 seed，每个 seed 重建一次训练状态。 [XL330 初始奖励配置](../apps/training/python/eureka/validation/foundation_reward.json)

| 阶段 | Eureka 流程 |
| --- | --- |
| 候选评估 | 每个候选从共同起点独立训练一次 PPO。用同一诊断计划评十个等间隔保存点，以单次训练里的最高任务分比较候选。 |
| 奖励反馈 | 用本批最高分候选的源码、参数、分项和失分用例生成下一批。历史最佳单独记录，只有在同口径下严格超分才替换。并列时保留各候选及其反馈，由 agent 选择参考。 |
| 最终复验 | 选定的奖励和基线各做 5 次独立训练。每次从 10 个固定间隔保存点取最高任务分，再对这 5 个分数求均值。 |

每批开跑前固定 PPO 更新预算。同样的 24 个控制步采样会随并行数改变实际样本量，报告保存生效预算和采样量。候选独立训练。同一奖励执行 `resume` 的历史结果可查阅。 [Eureka 搜索算法](https://arxiv.org/html/2310.12931#S3) · [最终复验协议](https://arxiv.org/html/2310.12931#S4.SS2)

任务分 `F` 取原生回放的 `expectations_met.fraction`。每个初态的持续行走和已冻结的方向、触地、前向速度条件均满足时计一次成功。保留分子、分母、四组分数和单独的行走比例。训练奖励的原值、加权贡献和触发次数用于解释策略如何学到行为。发布验收继续按各组留出通过率判断。

用 `round_gate freeze` 冻结诊断计划。训练完成后，按实际保存点执行下面的命令。`$run` 指单次实际运行目录，`$diagnosticPlan` 是该批共同的冻结计划。预检的零更新点可单独评分。

各个保存点评分依次执行。原生回放默认按逻辑 CPU 数并行。日常执行显式传 `--replay-workers 1`，以控制风扇噪声。`--audit-threads` 单独限制奖励复算的 PyTorch CPU 线程，默认 1。两项均独立于训练的并行环境数。已有回放可以通过 `--replay-report` 直接复算，`ppo_report` 依次读取已保存的评分。

```powershell
$planned = (Get-Content (Join-Path $run 'run-result.json') -Raw | ConvertFrom-Json).checkpoint_updates
foreach ($update in $planned) {
    $checkpoint = 'update-{0:000}' -f $update
    & $py -B -m eureka.validation.foundation checkpoint --round $run --plan $diagnosticPlan --checkpoint $checkpoint --desktop $desktop --config $config --machine $machine --replay-workers 1 --audit-threads 1
}
& $py -B -m eureka.validation.ppo_report query --run $run --seed 0
```

逐点结果位于 `reviews/ppo/diagnostic/<计划哈希>/`，包含冻结用例、逐组成绩、原生样本位置、奖励审计窗口和失败原因。用 `query --checkpoint <保存点>` 或 `--reward-sha256 <哈希>` 缩小查询范围。已有原生回放索引可以用 `checkpoint --replay-report <报告>` 复算。

对本批每个候选完成逐点评分后，汇总候选曲线和奖励反馈。首次比较直接省略 `--incumbent`。更换预算、初态或初始化方式后，历史最佳奖励要在新条件下复跑才能比较分差。

```powershell
& $py -B -m eureka.validation.ppo_report compare --plan $diagnosticPlan --seed 0 --run $candidateA --run $candidateB --incumbent $historicalBest
```

报告保留并列最高分、与历史最佳的分差、未完成候选和逐点缺项。候选的 `reward_input` 含实际归档的源码位置和参数，可另存为下一次的 `--standup-reward` JSON。读取候选的 `points[].reward_audit`，按采样窗口核对分项并结合 `points[].groups` 定位失分。Agent 把本批参考奖励、历史最佳和下一批的修改依据写进轮次记录。

正式复验把五个 run 都传给 `ppo_report summarize`，每个目录前各写一个 `--run`，并用 `--seeds 1 2 3 4 5` 声明预定 seed。把标准输出保存到应用数据，作为复验报告。缺少 seed、缺少保存点评分或证据不匹配时，报告保留已有证据和缺项，暂不产生峰值均值。

Agent 从完成复验的候选中指定一个 checkpoint 及其 ONNX 哈希，再用同一 `checkpoint` 命令进行留出评分。此时 `--plan` 指独立留出计划，同时传入 `--acceptance --diagnostic-plan <诊断计划> --replication-report <五次复验报告> --expected-onnx-sha256 <哈希>`。需要登记通过时显式加 `--register-acceptance`。四组各至少 20 条、各至少 90%，中位沿用独立录制要求。

每组用应用数据中的独立 run 目录。保存实际训练命令、环境版本、身体 profile、初态清单及哈希、reset 计数、解析后的奖励与 PPO 配置、模型初始哈希、训练分项、checkpoint、ONNX、回放和评分结果。每次奖励更新关联父候选与证据所在的 run、seed 和保存点。用这些产物可从同一初态、同一权重和同一预算重建一次训练与评分。

从已有 checkpoint 继续时，`resume` 恢复完整训练状态，`adapt` 只继承 actor 并重新初始化 critic 和优化器。选中的 checkpoint 交由 PPO 加载。清单哈希、实际文件哈希以及父轮和本轮输入的差异字段写入 `run-result.json` 的 `initialization`，也可在训练日志里查看。

### 单策略实验的轮次门槛和标准日志

Agent 在 PPO 开始前冻结本轮预期、通过比例和回放初态，并把计划路径加到 Python 或桌面训练请求的 `args` 中作为 `--round-gate <计划绝对路径>`。以下示例用 90% 作为最低比例，坐低 B 的方向和触地阈值仅用于演示格式。实际阈值由 agent 根据本轮问题和配对对照填写。

```json
{
  "minimum_pass_fraction": 0.9,
  "forward_m_s": 0.25,
  "ramp_steps": 1,
  "groups": {
    "low-b": { "max_abs_final_heading_deg": 90, "max_last_nonfoot_contact_step": 41 }
  }
}
```

`groups` 可按 `low-a`、`low-b`、`middle`、`standing` 分别设置末态偏航绝对值上限、最后一次非足底触地的拍数上限或 `min_forward_m_s`。每条 case 要通过持续行走判定及该组额外指标。未复现、缺回放的 case 仍计入分母。总体和四组分别达到 `minimum_pass_fraction` 后，本轮才通过。正式留出样本量和独立录制覆盖仍按启动验收口径执行。

`$ledger` 是跨轮次共用的台账目录，`$criteria` 是本轮门槛 JSON，`$cases` 按四组列出初态 ID，`$source` 是已注册这些 XL330 初态的运行目录。`$number` 是实验轮号。每次尝试使用新的训练 run。

```powershell
$plan = python -m eureka.validation.round_gate freeze --ledger $ledger --round $number --expectations $criteria --cases $cases --source-round $source
# 开跑时传入 --round-gate $plan，使用与计划一致的 --startup-forward-m-s。
python -m eureka.validation.foundation review --desktop $exe --config $config --machine $machine --round $runDir --cases $cases --output $review --replay-workers 1
```

评分器从最终 checkpoint 的原生回放写入 `round-result.json`，同时向 stdout 输出一行 `eureka_round_result` JSON。`walking` 和 `expectations_met` 分别提供通过数、样本数和比例，`groups` 记录各组的偏航、触地拍数、前向速度、支撑切换中位数和失败项。`reward` 记录生效参数、源码哈希和逐项触发次数。拍数 0 表示全程没有非足底触地。台账保留每次尝试的结果。

未达标时旧版单策略报告输出 `failed` 并以状态码 1 退出。下一次使用同一轮号和计划，允许更换奖励候选。已有回放可用 `python -m eureka.validation.round_gate report --run $runDir --review $review --round $number` 补写历史标准日志。新的台账在收到已登记的正式留出通过证据后才开放下一轮。VelStand 初始化尝试的历史日志保留原编号 003 和 `unscored` 状态。 [验收与日志入口](../apps/training/python/eureka/validation/round_gate.py)
