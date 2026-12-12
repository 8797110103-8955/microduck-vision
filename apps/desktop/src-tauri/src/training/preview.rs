//! Replay an unpublished checkpoint in its own native simulator.

use std::cell::Cell;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use duck_control::obs::ACTION_LEN;
use duck_control::policy::Net;
use microduck_body_runtime::{
    BodyExecutionProfile,
    ModelKind::{Hd1910, Hd1910Compatible, Xl330},
    models::assets::OfficialAssets,
    simulation::mujoco::SimulationInitialState,
    training::{TaskBodyDescription, resolve_training_body},
};
use microduck_training::progress::training_runs_root;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::platform::logging::{OperationLog, log_directory};
use crate::runtime::session::execution::{PolicyCache, PolicyExecution, PreviewPolicySelection};
use crate::types::{
    PreviewInput, TrainingFrame, TrainingPreview, TrainingPreviewInput, TrainingPreviewReport,
    VirtualMachine,
};

pub(crate) const DEFAULT_STEPS: u32 = 500;
pub(crate) const MAX_STEPS: u32 = 1500;
const SAMPLE_STRIDE: u32 = 2;

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct StartupWalk {
    #[serde(skip_serializing_if = "Option::is_none")]
    walk_policy: Option<String>,
    after_step: u32,
    ramp_steps: u32,
    forward_m_s: f64,
}

#[derive(Clone, Copy)]
enum PreviewControl<'a> {
    Policy,
    Scripted(&'a [[f32; ACTION_LEN]]),
    WalkAfterStartup(&'a StartupWalk),
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct RecordedStart {
    pub(crate) recording_id: String,
    pub(crate) mcap_sha256: String,
    pub(crate) segment: u32,
    pub(crate) tick: u64,
    pub(crate) task_description: TaskBodyDescription,
    pub(crate) initial_state: SimulationInitialState,
    #[serde(skip)]
    pub(crate) frozen: bool,
}

struct ReplayEvidence<'a> {
    round: &'a Path,
    log: OperationLog,
    samples: Cell<u32>,
}

pub(crate) fn run(
    config: Option<&Path>,
    machine: &VirtualMachine,
    input: &TrainingPreviewInput,
) -> Result<TrainingPreview, String> {
    let round = super::rounds::directory(config, &input.run_id)?;
    let start = resolve_start(&round, machine, input.start_id.as_deref())?;
    run_with_start(config, machine, input, start.as_ref(), PreviewControl::Policy, &round, &log_directory(config))
}

pub(crate) fn resolve_start(
    round: &Path,
    machine: &VirtualMachine,
    start_id: Option<&str>,
) -> Result<Option<RecordedStart>, String> {
    let source = super::rounds::combined_source(round)?;
    match (source, start_id) {
        (Some(source), Some(id)) if source.model_kind == machine.model_kind => {
            if !source.preview_starts.iter().any(|start| start.id == id) {
                return Err("该初态未登记在所选训练轮次的数据源中".into());
            }
            saved_start(round, id).map(Some)
        }
        (Some(source), _) if source.model_kind != machine.model_kind => {
            Err("模拟机型号与联合数据源的目标模型不一致".into())
        }
        (Some(source), None) if !source.preview_starts.is_empty() => {
            Err("请选择联合数据源中的预览初态".into())
        }
        (None, Some(_)) => Err("所选训练轮次没有登记联合数据源".into()),
        _ => Ok(None),
    }
}

fn run_with_start(
    config: Option<&Path>,
    machine: &VirtualMachine,
    input: &TrainingPreviewInput,
    start: Option<&RecordedStart>,
    control: PreviewControl<'_>,
    round: &Path,
    logs: &Path,
) -> Result<TrainingPreview, String> {
    let steps = input.steps.unwrap_or_else(|| match control {
        PreviewControl::Scripted(actions) => actions.len() as u32,
        _ if start.is_some() => 250,
        _ => DEFAULT_STEPS,
    });
    if !(1..=MAX_STEPS).contains(&steps) {
        return Err(format!("预览步数须为 1 到 {MAX_STEPS}"));
    }
    let evidence = ReplayEvidence {
        round,
        log: OperationLog::create(logs, "preview", "training.preview")
            .map_err(|error| error.to_string())?,
        samples: Cell::new(0),
    };
    let log = &evidence.log;
    log.write("info", "request", input)?;
    if let Some(start) = start {
        log.write("info", "recorded-start", start)?;
    }
    let result = log.capture_diagnostics(|| {
        log_control(log, start, control, steps)?;
        rollout(config, machine, input, steps, &evidence, start, control)
    });
    if let Err(error) = result {
        let status = serde_json::json!({
            "error": error, "executedSteps": evidence.samples.get(), "endReason": "replay_error",
        });
        log.write("error", "error", &status).and_then(|()| log.flush()).map_err(|write_error| {
            format!("{error}。写入预览日志失败（{}）：{write_error}", log.path().display())
        })?;
        return Err(format!("{error}。预览日志：{}", log.path().display()));
    }
    log.flush()?;
    result
}

fn log_control(
    log: &OperationLog,
    start: Option<&RecordedStart>,
    control: PreviewControl<'_>,
    steps: u32,
) -> Result<(), String> {
    match control {
        PreviewControl::Policy => {}
        PreviewControl::Scripted(actions) => {
            if start.is_none() || actions.len() != steps as usize
                || !actions.iter().flatten().all(|action| action.is_finite())
            {
                return Err("动作序列回放需要录制初态及相同数量的有效控制步".into());
            }
            log.write("info", "scripted-actions", actions)?;
        }
        PreviewControl::WalkAfterStartup(plan) => {
            if start.is_none()
                || plan.after_step >= steps || plan.ramp_steps == 0
                || plan.ramp_steps > steps - plan.after_step
                || !plan.forward_m_s.is_finite() || plan.forward_m_s <= 0.0
                || (plan.walk_policy.is_none() && plan.after_step != 0)
            {
                return Err("起步接行走需要录制初态、有效切换步、斜坡步数和前进速度".into());
            }
            log.write("info", "startup-walk", plan)?;
        }
    }
    Ok(())
}

pub(super) fn saved_start(round: &Path, id: &str) -> Result<RecordedStart, String> {
    if !microduck_training::deepmimic::valid_id(id) {
        return Err("无效的训练初态 ID".into());
    }
    let path = round.join("starts").join(format!("{id}.json"));
    if !fs::symlink_metadata(&path)
        .map_err(|error| error.to_string())?
        .is_file()
    {
        return Err("训练初态文件无效".into());
    }
    let path = path.canonicalize().map_err(|error| error.to_string())?;
    if !path.starts_with(round) {
        return Err("训练初态路径超出轮次目录".into());
    }
    let bytes = fs::read(path).map_err(|error| error.to_string())?;
    let mut start: RecordedStart = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    let provider = round.join("source-provider.json");
    if provider.is_file() {
        let snapshot: serde_json::Value = serde_json::from_reader(
            File::open(provider).map_err(|error| error.to_string())?,
        ).map_err(|error| error.to_string())?;
        if let Some(expected) = snapshot["frozen_starts"][id].as_str() {
            if format!("{:x}", Sha256::digest(&bytes)) != expected {
                return Err("冻结初态与脚本准备的存档不一致".into());
            }
            start.frozen = true;
        }
    }
    Ok(start)
}

pub(crate) fn recorded_simulation(
    config: Option<&Path>,
    machine: &VirtualMachine,
    candidate: &PreviewPolicySelection,
    start: &RecordedStart,
) -> Result<(String, BodyExecutionProfile), String> {
    let body = crate::runtime::machines::machine_resolution::body_profile(&machine.body_id)?;
    let machine_selection =
        crate::runtime::machines::machine_resolution::simulation_selection(machine)?;
    if !start.frozen {
        crate::runtime::recordings::recorded_start::verify_recorded_start(
            config,
            &start.recording_id,
            &start.mcap_sha256,
            start.segment,
            start.tick,
            &start.initial_state,
            &start.task_description.joint_order,
        )?;
    }
    let assets = OfficialAssets::Embedded;
    let training_body = resolve_training_body(
        machine_selection,
        body,
        &assets,
        crate::runtime::adapters::simulation::tuning(&machine.simulation),
        start.task_description.clone(),
    )?;
    let fingerprint = training_body.profile.execution_fingerprint.clone();
    let supported = matches!(
        (
            machine_selection.model_kind,
            start.task_description.robot_xml.as_str(),
            start.initial_state.backlash.is_some(),
        ),
        (Hd1910 | Hd1910Compatible, "robot_groundcontact.xml", false)
            | (Xl330, "robot_groundcontact_backlash.xml", true)
    );
    if !supported
        || candidate.training.as_ref().is_none_or(|policy| {
            policy.source["execution_fingerprint"] != fingerprint
                || policy.source["robot_sha256"] != start.task_description.robot_sha256
                || policy.source["task"] != start.task_description.task_id
        })
    {
        return Err("起立初态、模拟机和训练策略的执行合同不一致".into());
    }
    Ok((
        fingerprint,
        training_body.with_native_ground_scene(&assets)?,
    ))
}

fn rollout(
    config: Option<&Path>,
    machine: &VirtualMachine,
    input: &TrainingPreviewInput,
    steps: u32,
    evidence: &ReplayEvidence<'_>,
    start: Option<&RecordedStart>,
    control: PreviewControl<'_>,
) -> Result<TrainingPreview, String> {
    let log = &evidence.log;
    let round = evidence.round;
    let (_, _, snapshot) = super::rounds::verified_checkpoint(round, &input.checkpoint_id)?;
    let body = crate::runtime::machines::machine_resolution::body_profile(&machine.body_id)?;
    let candidate = super::policy_artifacts::resolve(round, &snapshot, "preview-candidate".into(), body)?;
    if start.is_none()
        && candidate
            .training
            .as_ref()
            .is_some_and(|policy| policy.requires_recorded_start())
    {
        return Err("该起立策略需要录制初态".into());
    }
    let machine_selection =
        crate::runtime::machines::machine_resolution::simulation_selection(machine)?;
    let policy = candidate
        .training
        .as_ref()
        .ok_or("预览策略缺少训练合同")?;
    let policy_sha256 = policy.sha256.clone();
    if let Some(period) = policy.spec.metadata.get("microduck_gait_clock_steps") {
        let period = period
            .parse::<u32>()
            .map_err(|_| "预览策略的步态时钟周期无效")?;
        log.write("info", "gait-clock", &period)?;
    }
    let ground_task: Option<TaskBodyDescription> = if start.is_none() && policy.is_plain_ground_robot() {
        let profile: serde_json::Value = serde_json::from_slice(&fs::read(round.join("simulation-profile.json"))
            .map_err(|error| error.to_string())?).map_err(|error| error.to_string())?;
        Some(serde_json::from_value(profile["task"].clone()).map_err(|error| error.to_string())?)
    } else {
        None
    };
    let scene = if let Some(task) = start.map(|start| &start.task_description).or(ground_task.as_ref()) {
        let mut template = body.template().clone();
        template.assets.display_mjcf = task.robot_xml.clone().into();
        let model = duck_body::OfficialScene::from_body(&template, &OfficialAssets::Embedded)
            .map_err(|error| error.to_string())?;
        crate::runtime::scene::project_scene(&model, &task.home_pose_rad)?
    } else {
        crate::runtime::scene::scene_model()?
    };
    log.write(
        "info",
        "layout",
        &serde_json::json!({
            "jointNames": body.template().control.joint_order,
            "bodyNames": scene.model.bodies.iter().map(|body| body.name.as_str()).collect::<Vec<_>>(),
        }),
    )?;
    // Offline replay runs with an independent simulator and no cached app policies.
    let mut registry = loop_body::BackendRegistry::default();
    let cache = PolicyCache {
        config_dir: None,
        resolve: |_| Ok(None),
    };
    let resolved = if let Some(start) = start {
        Some(recorded_simulation(config, machine, &candidate, start)?)
    } else if let Some(task) = ground_task {
        let assets = OfficialAssets::Embedded;
        let resolved = resolve_training_body(machine_selection, body, &assets,
            crate::runtime::adapters::simulation::tuning(&machine.simulation), task)?;
        let fingerprint = resolved.profile.execution_fingerprint.clone();
        if policy.source["execution_fingerprint"] != fingerprint {
            return Err("预览模拟机的执行合同与训练目标不一致".into());
        }
        Some((fingerprint, resolved.with_native_ground_scene(&assets)?))
    } else {
        None
    };
    let mut execution = if let Some((training_fingerprint, resolved)) = resolved {
        log.write("info", "training-fingerprint", &training_fingerprint)?;
        log.write("info", "execution", &resolved)?;
        let mut template = body.template().clone();
        template
            .control
            .home_pose
            .clone_from(&resolved.home_pose_rad);
        PolicyExecution::open_simulation(
            resolved,
            start.map(|start| start.initial_state.clone()),
            cache,
            &machine.id,
            &machine.name,
            &mut registry,
            &template,
        )?
    } else {
        PolicyExecution::open(
            machine_selection,
            machine.simulation.clone(),
            cache,
            &machine.id,
            &machine.name,
            &mut registry,
            body.template(),
        )?
    };
    let mut startup = if let PreviewControl::WalkAfterStartup(plan) = control {
        let walking = if let Some(id) = &plan.walk_policy {
            let config = config.ok_or("起步接行走需要应用配置目录")?;
            let walking = crate::runtime::policy::catalog::cached_policy_selections(config)?
                .unwrap_or_default().into_iter()
                .find(|entry| entry.descriptor.id == *id && entry.config.net == Net::Walk
                    && !entry.episodic && entry.command.is_none())
                .ok_or("找不到已缓存且使用速度指令的行走策略")?;
            Some(execution.prepare_activation(walking)?)
        } else {
            None
        };
        Some((plan, walking))
    } else {
        None
    };
    let default_twist = candidate.command.as_ref().and_then(|command| command.default_twist);
    execution.select_training_policy(candidate)?;
    let command = PreviewInput {
        twist: match control {
            PreviewControl::Policy => default_twist
                .unwrap_or([if start.is_some() { 0.0 } else { 0.15 }, 0.0, 0.0]),
            _ => [0.0; 3],
        },
        head: [0.0; 4],
        body: [0.0; 3],
        target_distance_m: None,
    };
    execution.set_input(command);
    let initial_state = execution
        .status()
        .simulation
        .ok_or("预览模拟机没有初始姿态")?;
    let initial = initial_state.trunk_position;
    let contact_map = if start.is_some() {
        let (floor, feet) = execution
            .simulation_contact_map()
            .ok_or("起立场景缺少地面或足底碰撞体")?;
        log.write("info", "initial", &initial_state)?;
        log.write(
            "info",
            "contact-map",
            &serde_json::json!({ "floor": floor, "leftFoot": feet[0], "rightFoot": feet[1] }),
        )?;
        Some((floor, feet))
    } else {
        None
    };
    let fingerprint = execution
        .simulation_fingerprint()
        .ok_or("预览模拟机缺少执行标识")?
        .to_owned();
    let period = execution.control_period();
    let mut frames = Vec::new();
    if start.is_some() {
        if initial_state.frame.bodies.len() != scene.model.bodies.len() {
            return Err("预览初态和显示模型的刚体数量不一致".into());
        }
        frames.push(TrainingFrame {
            run_id: input.run_id.clone(),
            sequence: 0,
            environment_index: 0,
            model_kind: machine.model_kind,
            execution_fingerprint: fingerprint.clone(),
            positions: execution.status().positions.into_iter().map(Some).collect(),
            trunk_position: initial,
            trunk_quaternion: initial_state.trunk_quaternion,
            frame: initial_state.frame,
            preview_scene: None,
        });
    }
    let mut last = initial;
    let mut min_height = initial[2];
    let mut max_tilt: f64 = 0.0;
    let mut upright = 0;
    let mut policy_steps = 0;
    let mut step_command = command;
    let mut active_sha256 = policy_sha256.clone();
    for step in 1..=steps {
        if let Some((plan, prepared)) = &mut startup {
            if step == plan.after_step + 1 && let Some(walking) = prepared.take() {
                let before = execution.status().simulation.ok_or("行走切换前缺少物理状态")?;
                let applied = execution.simulation_applied_target_history();
                active_sha256 = walking.sha256.clone();
                execution.handoff_in_simulation(walking)?;
                let after = execution.status().simulation.ok_or("行走切换后缺少物理状态")?;
                if before.physics_step != after.physics_step || before.time != after.time
                    || before.trunk_position != after.trunk_position
                    || before.trunk_quaternion != after.trunk_quaternion
                    || before.motor_positions != after.motor_positions
                    || before.passive_positions != after.passive_positions
                    || before.base_velocity != after.base_velocity
                    || applied != execution.simulation_applied_target_history()
                {
                    return Err("切换行走时模拟状态或时钟不连续".into());
                }
                log.write("info", "walk-handoff", &serde_json::json!({
                    "firstWalkingStep": step,
                    "physicsStep": before.physics_step,
                    "simulationTime": before.time,
                    "walkingSha256": active_sha256,
                    "startupSha256": policy_sha256,
                }))?;
            }
            if step > plan.after_step && step - plan.after_step <= plan.ramp_steps {
                let ratio = f64::from(step - plan.after_step) / f64::from(plan.ramp_steps);
                step_command.twist[0] = plan.forward_m_s * ratio;
                execution.set_input(step_command);
            }
        }
        let state = match control {
            PreviewControl::Scripted(actions) => execution.tick_with_action(Some(actions[step as usize - 1]))?,
            _ => execution.tick()?,
        };
        let simulation = state.simulation.ok_or("预览模拟机没有姿态")?;
        let position = simulation.trunk_position;
        let orientation = simulation.trunk_quaternion;
        if !position
            .iter()
            .chain(orientation.iter())
            .all(|v| v.is_finite())
        {
            return Err(format!("第 {step} 步的模拟姿态出现非有限数值"));
        }
        let tilt = (1.0 - 2.0 * (orientation[1].powi(2) + orientation[2].powi(2)))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        last = position;
        min_height = min_height.min(position[2]);
        max_tilt = max_tilt.max(tilt);
        upright += u32::from(tilt <= 45.0 && position[2] >= initial[2] * 0.5);
        let trace = execution.runner().policy_trace();
        policy_steps += u32::from(trace.is_some());
        let mut sample = serde_json::json!({
            "step": step,
            "phase": state.phase,
            "seconds": period.as_secs_f64() * f64::from(step),
            "trunkPosition": position,
            "trunkQuaternion": orientation,
            "baseVelocity": simulation.base_velocity,
            "motorPositions": simulation.motor_positions,
            "passivePositions": simulation.passive_positions,
            "bodyPoses": simulation.frame.bodies,
            "positions": state.positions,
            "targets": state.targets,
            "observation": trace.map(|trace| &trace.observation),
            "action": trace.map(|trace| &trace.action),
            "tiltDeg": tilt,
            "lastError": state.last_error,
        });
        if let Some((floor, feet)) = contact_map {
            let mut flags = [false; 3];
            for [a, b] in &simulation.contacts {
                if *a == floor || *b == floor {
                    let geom = if *a == floor { b } else { a };
                    let slot = feet.iter().position(|foot| foot == geom).unwrap_or(2);
                    flags[slot] = true;
                }
            }
            sample["contacts"] = serde_json::json!(simulation.contacts);
            sample["contactFlags"] = serde_json::json!(flags);
            sample["actuatorHistory"] = serde_json::json!(execution.simulation_applied_target_history());
            sample["physicsStep"] = serde_json::json!(simulation.physics_step);
            sample["simulationTime"] = serde_json::json!(simulation.time);
            sample["command"] = serde_json::json!(step_command);
            if startup.is_some() {
                sample["activePolicySha256"] = serde_json::json!(active_sha256);
                sample["effectiveTwist"] = serde_json::json!(trace.map(|trace| trace.command.twist));
            }
        }
        log.write("debug", "sample", &sample)?;
        evidence.samples.set(step);
        let sample_frame = if start.is_some() {
            step % SAMPLE_STRIDE == 0 || step == steps
        } else {
            (step - 1) % SAMPLE_STRIDE == 0
        };
        if sample_frame {
            if simulation.frame.bodies.len() != scene.model.bodies.len() {
                return Err("预览姿态和显示模型的刚体数量不一致".into());
            }
            frames.push(TrainingFrame {
                run_id: input.run_id.clone(),
                sequence: u64::from(step),
                environment_index: 0,
                model_kind: machine.model_kind,
                execution_fingerprint: fingerprint.clone(),
                positions: state.positions.into_iter().map(Some).collect(),
                trunk_position: position,
                trunk_quaternion: orientation,
                frame: simulation.frame,
                preview_scene: None,
            });
        }
    }
    if policy_steps == 0 {
        return Err("预览未执行任何策略推理".into());
    }
    let report = TrainingPreviewReport {
        log_path: log.path().display().to_string(),
        run_id: input.run_id.clone(),
        checkpoint_id: input.checkpoint_id.clone(),
        policy_sha256,
        execution_fingerprint: fingerprint,
        command,
        steps,
        policy_steps,
        seconds: period.as_secs_f64() * f64::from(steps),
        displacement_m: [last[0] - initial[0], last[1] - initial[1]],
        min_height_m: min_height,
        max_tilt_deg: max_tilt,
        upright_fraction: f64::from(upright) / f64::from(steps),
    };
    log.write("info", "report", &report)?;
    Ok(TrainingPreview {
        report,
        scene,
        sample_interval_ms: (period * SAMPLE_STRIDE).as_millis() as u32,
        frames,
    })
}

pub(crate) fn run_cli(
    config: &Path,
    output: Option<&Path>,
    input: &TrainingPreviewInput,
) -> Result<(), String> {
    run_cli_with_start(config, output, input, None, None, None)
}

pub(crate) fn run_cli_with_start(
    config: &Path,
    output: Option<&Path>,
    input: &TrainingPreviewInput,
    start: Option<PathBuf>,
    actions: Option<PathBuf>,
    startup_walk: Option<PathBuf>,
) -> Result<(), String> {
    let config = config.canonicalize().map_err(|error| error.to_string())?;
    let runs = training_runs_root(Some(&config), output);
    let round = super::rounds::directory_in(&runs, &input.run_id)?;
    let logs = output.map(|root| root.join("logs"))
        .unwrap_or_else(|| log_directory(Some(&config)));
    let machines = crate::platform::state::machine_store::load_machines(Some(&config))?;
    let machine = machines
        .virtual_machines
        .iter()
        .find(|machine| machine.id == input.virtual_machine_id)
        .ok_or("预览模拟机不存在")?;
    let start = start
        .map(|path| {
            let file = File::open(&path).map_err(|error| format!("{}: {error}", path.display()))?;
            serde_json::from_reader::<_, RecordedStart>(file).map_err(|error| error.to_string())
        })
        .transpose()?;
    let actions = actions.map(|path| {
        let file = File::open(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        serde_json::from_reader::<_, Vec<[f32; ACTION_LEN]>>(file).map_err(|error| error.to_string())
    }).transpose()?;
    let startup_walk = startup_walk.map(|path| {
        let file = File::open(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        serde_json::from_reader::<_, StartupWalk>(file).map_err(|error| error.to_string())
    }).transpose()?;
    let start = match start {
        Some(start) => Some(start),
        None => resolve_start(&round, machine, input.start_id.as_deref())?,
    };
    let control = match (actions.as_deref(), startup_walk.as_ref()) {
        (Some(actions), None) => PreviewControl::Scripted(actions),
        (None, Some(plan)) => PreviewControl::WalkAfterStartup(plan),
        (None, None) => PreviewControl::Policy,
        _ => return Err("动作序列和起步接行走不能用于同一次回放".into()),
    };
    let result = run_with_start(Some(&config), machine, input, start.as_ref(), control, &round, &logs);
    let result = result?;
    println!(
        "{}",
        serde_json::to_string(&result.report).map_err(|error| error.to_string())?
    );
    Ok(())
}
