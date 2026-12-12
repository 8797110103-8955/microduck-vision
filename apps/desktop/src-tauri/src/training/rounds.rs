//! Experiment rounds, checkpoint lineage and explicit immutable policy publication.

use crate::{
    runtime::policy::{TRAINED_POLICIES, policy_directory},
    runtime::session::state::DesktopState,
    types::{
        Checkpoint, CombinedTrainingSource, PolicyEntry,
        PublicationTarget, RoundRecord, RoundSummary, ServoModelKey, TrainingProgress, TrainingSources,
        TrainingStartInput,
    },
};
use microduck_training::{
    deepmimic::valid_id,
    progress::training_runs_root,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

pub(crate) const EUREKA_TASK: &str = "Microduck-Eureka-StandUp-Flat-v1";
const TRAINING_SOURCES_FILE: &str = "training-sources.json";

pub(super) fn record_sources(directory: &Path, sources: &TrainingSources) -> Result<(), String> {
    let history = directory.parent().ok_or("实验目录无效")?;
    let lock = fs::File::options()
        .write(true)
        .create(true)
        .truncate(false)
        .open(history.join(".training-sources.lock"))
        .map_err(|error| error.to_string())?;
    lock.lock().map_err(|error| error.to_string())?;
    let path = history.join(TRAINING_SOURCES_FILE);
    let temporary = path.with_extension("json.tmp");
    write(&temporary, sources)?;
    fs::rename(temporary, path).map_err(|error| error.to_string())
}

pub(crate) fn task_sources(config: Option<&Path>, task_id: &str) -> Result<Option<TrainingSources>, String> {
    let mut visited = HashSet::new();
    for (directory, record) in records(config)? {
        if record.task_id != task_id || !visited.insert(record.experiment_id) {
            continue;
        }
        let Some(history) = directory.parent() else { continue };
        if let Ok(sources) = read::<TrainingSources>(&history.join(TRAINING_SOURCES_FILE))
            && !sources.recordings.is_empty()
        {
            return Ok(Some(sources));
        }
    }
    Ok(None)
}

fn source_document(directory: &Path) -> Result<Option<CombinedTrainingSource>, String> {
    let path = directory.join("data-source.json");
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.to_string()),
    };
    serde_json::from_slice(&bytes).map(Some).map_err(|error| format!("初态存档无效：{error}"))
}

pub(super) fn combined_source(directory: &Path) -> Result<Option<CombinedTrainingSource>, String> {
    let Some(source) = source_document(directory)? else {
        return Ok(None);
    };
    let mut roles = HashSet::new();
    let recordings: HashSet<_> = source.recordings.iter().map(|item| &item.recording_id).collect();
    if source.version != 1
        || !valid_id(&source.id)
        || source.name.trim().is_empty()
        || !source.recordings.iter().all(|recording| {
            !recording.role.trim().is_empty()
                && roles.insert(recording.role.as_str())
                && valid_id(&recording.recording_id)
                && microduck_training::artifacts::digest_is_valid(&recording.mcap_sha256)
        })
        || recordings.is_empty()
    {
        return Err("初态存档需要至少一条有效录制".into());
    }
    let mut ids = HashSet::new();
    let mut preview_frames = Vec::new();
    let load_start = |id: &str| -> Result<_, String> {
        let start = super::preview::saved_start(directory, id)?;
        if !source.recordings.iter().any(|recording| {
            recording.recording_id == start.recording_id && recording.mcap_sha256 == start.mcap_sha256
        }) {
            return Err("初态不属于该轮登记的联合数据源".into());
        }
        Ok(start)
    };
    for start in &source.preview_starts {
        if start.label.trim().is_empty() || !ids.insert(start.id.as_str()) {
            return Err("联合数据源的预览初态重复或缺少名称".into());
        }
        preview_frames.push(load_start(&start.id)?);
    }
    let mut groups = HashSet::new();
    let mut training_frames = HashSet::new();
    let mut weight = 0.0;
    for group in &source.training_groups {
        if !valid_id(&group.id)
            || !groups.insert(&group.id)
            || !(0.0 < group.weight && group.weight <= 1.0)
            || group.starts.is_empty()
        {
            return Err("联合数据源的训练分组或权重无效".into());
        }
        weight += group.weight;
        for id in &group.starts {
            if !ids.insert(id) {
                return Err("训练初态重复或与预览初态共用 ID".into());
            }
            let start = load_start(id)?;
            if overlaps_preview(&start, &preview_frames) {
                return Err(format!("训练初态 {id} 与预览初态的来源或速度差分邻帧重叠"));
            }
            if !training_frames.insert((start.mcap_sha256, start.segment, start.tick)) {
                return Err("联合数据源重复登记同一训练帧".into());
            }
        }
    }
    if !source.training_groups.is_empty() && (weight - 1.0).abs() > 1e-8 {
        return Err("联合数据源的训练权重总和须为 1".into());
    }
    Ok(Some(source))
}

fn overlaps_preview(
    start: &super::preview::RecordedStart,
    preview: &[super::preview::RecordedStart],
) -> bool {
    preview.iter().any(|other| {
        start.mcap_sha256 == other.mcap_sha256
            && start.segment == other.segment
            && start.tick.abs_diff(other.tick) <= 2
    })
}

fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

fn write(path: &Path, value: &impl Serialize) -> Result<(), String> {
    fs::write(
        path,
        serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
}

pub(crate) fn records(config: Option<&Path>) -> Result<Vec<(PathBuf, RoundRecord)>, String> {
    records_in(&training_runs_root(config, None))
}

fn records_in(root: &Path) -> Result<Vec<(PathBuf, RoundRecord)>, String> {
    if !root.is_dir() {
        return Ok(vec![]);
    }
    let mut result = vec![];
    for experiment in fs::read_dir(root).map_err(|e| e.to_string())? {
        let experiment = experiment.map_err(|e| e.to_string())?;
        if !experiment.file_type().map_err(|e| e.to_string())?.is_dir() {
            continue;
        }
        for round in fs::read_dir(experiment.path()).map_err(|e| e.to_string())? {
            let round = round.map_err(|e| e.to_string())?;
            if !round.file_type().map_err(|e| e.to_string())?.is_dir() {
                continue;
            }
            let path = round.path().canonicalize().map_err(|e| e.to_string())?;
            if !path.starts_with(root.canonicalize().map_err(|e| e.to_string())?) {
                return Err("训练轮次路径超出结果目录".into());
            }
            if let Ok(record) = read::<RoundRecord>(&path.join("round.json")) {
                if record.experiment_id != experiment.file_name().to_string_lossy()
                    || round.file_name().to_string_lossy() != format!("round-{:04}", record.round)
                {
                    return Err("训练轮次记录与目录不一致".into());
                }
                result.push((path, record));
            }
        }
    }
    result.sort_by(|a, b| b.1.run_id.cmp(&a.1.run_id));
    Ok(result)
}

pub(crate) fn directory(config: Option<&Path>, run: &str) -> Result<PathBuf, String> {
    directory_in(&training_runs_root(config, None), run)
}

pub(crate) fn directory_in(root: &Path, run: &str) -> Result<PathBuf, String> {
    records_in(root)?
        .into_iter()
        .find(|(_, r)| r.run_id == run)
        .map(|(p, _)| p)
        .ok_or("训练轮次不存在".into())
}

pub(crate) fn checkpoint(
    directory: &Path,
    id: &str,
) -> Result<(PathBuf, Checkpoint, PathBuf), String> {
    if !valid_id(id) {
        return Err("无效的 checkpoint ID".into());
    }
    let root = directory.canonicalize().map_err(|e| e.to_string())?;
    let snapshot = root
        .join("checkpoints")
        .join(id)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if !snapshot.starts_with(&root) {
        return Err("Checkpoint 路径超出轮次目录".into());
    }
    let info: Checkpoint = read(&snapshot.join("checkpoint.json"))?;
    if info.id != id
        || !Path::new(&info.file)
            .components()
            .all(|p| matches!(p, std::path::Component::Normal(_)))
    {
        return Err("Checkpoint 清单无效".into());
    }
    let file = root
        .join(&info.file)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if !file.starts_with(&root) || !file.is_file() {
        return Err("Checkpoint 文件路径无效".into());
    }
    Ok((file, info, snapshot))
}

pub(super) fn verified_checkpoint(
    directory: &Path,
    id: &str,
) -> Result<(PathBuf, Checkpoint, PathBuf), String> {
    let (file, info, snapshot) = checkpoint(directory, id)?;
    let actual_sha256 = format!("{:x}", Sha256::digest(fs::read(&file).map_err(|e| e.to_string())?));
    if actual_sha256 != info.sha256 {
        return Err("Checkpoint 摘要无效".into());
    }
    Ok((file, info, snapshot))
}

pub(crate) fn list(config: Option<&Path>) -> Result<Vec<RoundSummary>, String> {
    records(config)?
        .into_iter()
        .map(|(path, record)| {
            let mut checkpoints = vec![];
            if let Ok(entries) = fs::read_dir(path.join("checkpoints")) {
                for entry in entries.flatten() {
                    let id = entry.file_name().to_string_lossy().into_owned();
                    if let Ok((_, info, _)) = checkpoint(&path, &id) {
                        checkpoints.push(info);
                    }
                }
            }
            checkpoints.sort_by_key(|c| c.iteration);
            let (preview_model_kind, preview_starts, preview_error) = match source_document(&path) {
                Ok(Some(source)) => (Some(source.model_kind), source.preview_starts, None),
                Ok(None) => (None, vec![], None),
                Err(error) => (None, vec![], Some(error)),
            };
            Ok(RoundSummary {
                record,
                progress: read(&path.join("progress.json")).ok(),
                checkpoints,
                preview_model_kind,
                preview_starts,
                preview_error,
            })
        })
        .collect()
}

fn task_id(input: &TrainingStartInput) -> Result<&str, String> {
    input
        .args
        .get(2)
        .filter(|s| !s.is_empty())
        .map(String::as_str)
        .ok_or_else(|| "缺少训练任务".into())
}

pub(super) struct ExperimentReplacement {
    original: PathBuf,
    backup: PathBuf,
    replacement: PathBuf,
}

impl ExperimentReplacement {
    pub(super) fn finish(self) {
        if let Err(error) = fs::remove_dir_all(&self.backup) {
            eprintln!("删除同名训练备份失败（{}）：{error}", self.backup.display());
        }
    }

    pub(super) fn restore(self) -> Result<(), String> {
        let restore = || -> std::io::Result<()> {
            if self.replacement.try_exists()? {
                let failed = self
                    .backup
                    .with_file_name(format!(".failed-{}", uuid::Uuid::new_v4()));
                fs::rename(&self.replacement, failed)?;
            }
            fs::rename(&self.backup, &self.original)
        };
        restore().map_err(|error| format!("恢复旧训练失败（{}）：{error}", self.backup.display()))
    }
}

pub(super) fn stage_fresh_experiment(
    config: Option<&Path>,
    input: &TrainingStartInput,
    servo_model: ServoModelKey,
) -> Result<Option<ExperimentReplacement>, String> {
    stage_fresh_experiment_in(&training_runs_root(config, None), input, servo_model)
}

pub(super) fn stage_fresh_experiment_in(
    root: &Path,
    input: &TrainingStartInput,
    servo_model: ServoModelKey,
) -> Result<Option<ExperimentReplacement>, String> {
    let id = input
        .experiment_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty());
    if input.replace_existing_experiment && (input.initialization.is_some() || id.is_none()) {
        return Err("删除同名训练只适用于已指定训练 ID 的从头训练".into());
    }
    let Some(id) = id.filter(|_| input.initialization.is_none()) else {
        return Ok(None);
    };
    if !valid_id(id) || id.ends_with('.') {
        return Err("训练 ID 只能包含字母、数字、横线、下划线和点，且不能以点结尾".into());
    }
    let find = || -> std::io::Result<_> {
        let entries = match fs::read_dir(root) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error),
        };
        for entry in entries {
            let entry = entry?;
            if entry.file_name().to_string_lossy().eq_ignore_ascii_case(id) {
                return Ok(Some(entry));
            }
        }
        Ok(None)
    };
    let Some(entry) = find().map_err(|error| error.to_string())? else {
        return if input.replace_existing_experiment {
            Err("同名训练已不存在，请刷新训练历史".into())
        } else {
            Ok(None)
        };
    };
    if !input.replace_existing_experiment {
        return Err("训练 ID 已存在，请更换 ID 或勾选删除同名训练".into());
    }
    let root = root.canonicalize().map_err(|error| error.to_string())?;
    let original = root.join(entry.file_name());
    if !entry
        .file_type()
        .map_err(|error| error.to_string())?
        .is_dir()
        || original.canonicalize().map_err(|error| error.to_string())? != original
    {
        return Err("同名训练目录无效".into());
    }
    let task = task_id(input)?;
    let old_rounds = records_in(&root)?;
    let old_rounds: Vec<_> = old_rounds
        .iter()
        .filter(|(path, _)| path.parent() == Some(&original))
        .collect();
    let entries = fs::read_dir(&original).map_err(|error| error.to_string())?;
    if old_rounds.is_empty()
        || entries.count() != old_rounds.len()
        || old_rounds.iter().any(|(path, record)| {
            record.task_id != task
                || !read::<TrainingProgress>(&path.join("progress.json"))
                    .is_ok_and(|progress| progress.metadata.servo_profile == servo_model)
        })
    {
        return Err("同名训练包含不匹配或无法识别的任务或电机，无法替换".into());
    }
    let backup = root
        .parent()
        .ok_or("训练目录无效")?
        .join(format!(".replaced-{}", uuid::Uuid::new_v4()));
    fs::rename(&original, &backup).map_err(|error| format!("暂存同名训练失败：{error}"))?;
    Ok(Some(ExperimentReplacement {
        original,
        backup,
        replacement: root.join(id),
    }))
}

pub(crate) fn allocate(
    config: Option<&Path>,
    input: &mut TrainingStartInput,
    run_id: &str,
) -> Result<PathBuf, String> {
    allocate_in(&training_runs_root(config, None), input, run_id)
}

pub(super) fn allocate_in(
    root: &Path,
    input: &mut TrainingStartInput,
    run_id: &str,
) -> Result<PathBuf, String> {
    let task_id = task_id(input)?.to_owned();
    let all = records_in(root)?;
    let parent = input
        .initialization
        .as_ref()
        .map(|init| {
            let (path, record) = all
                .iter()
                .find(|(_, r)| r.run_id == init.parent_run_id)
                .ok_or("父轮次不存在")?;
            if record.task_id != task_id {
                return Err("只能继承相同 task 的 checkpoint".to_owned());
            }
            checkpoint(path, &init.checkpoint)?;
            Ok(record.experiment_id.clone())
        })
        .transpose()?;
    let experiment_id = input
        .experiment_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or(parent)
        .unwrap_or_else(|| format!("experiment-{}", uuid::Uuid::new_v4()));
    if !valid_id(&experiment_id) {
        return Err("实验 ID 只能包含字母、数字、横线、下划线和点".into());
    }
    if all
        .iter()
        .any(|(_, r)| r.experiment_id == experiment_id && r.task_id != task_id)
    {
        return Err("同一实验只能使用一个 task".into());
    }
    let round = all
        .iter()
        .filter(|(_, r)| r.experiment_id == experiment_id)
        .map(|(_, r)| r.round)
        .max()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or("轮次溢出")?;
    let directory = root.join(&experiment_id).join(format!("round-{round:04}"));
    fs::create_dir_all(directory.parent().ok_or("实验目录无效")?).map_err(|e| e.to_string())?;
    fs::create_dir(&directory).map_err(|e| e.to_string())?;
    write(&directory.join("request.json"), input)?;
    write(
        &directory.join("round.json"),
        &RoundRecord {
            run_id: run_id.into(),
            experiment_id: experiment_id.clone(),
            round,
            task_id,
            initialization: input.initialization.clone(),
        },
    )?;
    input.experiment_id = Some(experiment_id);
    Ok(directory)
}

pub(crate) fn install_initialization(
    input: &TrainingStartInput,
    result: &Path,
    command: &mut std::process::Command,
) -> Result<(), String> {
    if let Some(init) = &input.initialization {
        if init.reset_normalization && init.mode == crate::types::InitializationMode::Resume {
            return Err("重置归一化统计只适用于适配模式".into());
        }
        let root = result.parent().and_then(Path::parent).ok_or("训练轮次路径无效")?;
        let parent = directory_in(root, &init.parent_run_id)?;
        let (file, info, _) = checkpoint(&parent, &init.checkpoint)?;
        let path = result.join("initialization.json");
        write(
            &path,
            &serde_json::json!({
                "mode": init.mode,
                "parent_run_id": init.parent_run_id,
                "checkpoint_id": info.id,
                "parent_directory": parent,
                "checkpoint_path": file,
                "checkpoint_sha256": info.sha256,
                "reset_normalization": init.reset_normalization,
            }),
        )?;
        command.arg("--initialization").arg(path);
    }
    Ok(())
}

fn publication_reference(
    config: Option<&Path>,
    directory: &Path,
    progress: Option<&TrainingProgress>,
) -> super::policy_artifacts::PublicationReference {
    #[derive(serde::Deserialize)]
    struct MotionSource {
        recording_id: String,
    }
    #[derive(serde::Deserialize)]
    struct MotionReference {
        name: String,
        source: MotionSource,
    }
    #[derive(serde::Deserialize)]
    struct MethodMetadata {
        bundle_manifest: MotionReference,
    }

    let motion = read::<MethodMetadata>(&directory.join("training-metadata.json"))
        .ok()
        .map(|reference| reference.bundle_manifest);
    let training_policy_name = if let Some(motion) = &motion {
        crate::runtime::recordings::recording_name(config, &motion.source.recording_id).ok()
    } else {
        progress
            .and_then(|progress| progress.metadata.policy_id.clone())
            .map(|id| {
                crate::runtime::policy::catalog::list(config)
                    .ok()
                    .and_then(|policies| policies.into_iter().find(|policy| policy.id == id))
                    .map_or(id, |policy| policy.name)
            })
    };
    super::policy_artifacts::PublicationReference {
        task_id: None,
        motion_name: motion.map(|motion| motion.name),
        training_policy_name,
    }
}

pub(crate) fn publication_targets(config: Option<&Path>) -> Vec<PublicationTarget> {
    super::policy_artifacts::publication_targets(&policy_directory(config, TRAINED_POLICIES))
}

pub(crate) fn publish(
    state: &DesktopState,
    run_id: &str,
    checkpoint_id: &str,
    name: &str,
    append_to: Option<&str>,
) -> Result<PolicyEntry, String> {
    let _guard = state.training_start.lock().map_err(|e| e.to_string())?;
    if name.trim().is_empty() {
        return Err("请填写发布名称".into());
    }
    let config = state.config_dir.as_deref();
    let directory = directory(config, run_id)?;
    let (_, _, snapshot) = verified_checkpoint(&directory, checkpoint_id)?;
    let progress = read::<TrainingProgress>(&directory.join("progress.json")).ok();
    let body = crate::runtime::machines::body_catalog::official()?;
    let selection = super::policy_artifacts::resolve(&directory, &snapshot, "candidate".into(), body)?;
    let _publication_lock = if append_to.is_some() {
        // Serialize appends across desktop instances while keeping lock files out of policy bundles.
        let lock = fs::File::options()
            .write(true)
            .create(true)
            .truncate(false)
            .open(training_runs_root(config, None).with_file_name(".publication.lock"))
            .map_err(|error| format!("打开发布锁失败：{error}"))?;
        lock.lock()
            .map_err(|error| format!("锁定发布目录失败：{error}"))?;
        Some(lock)
    } else {
        None
    };
    super::policy_artifacts::publish(
        &policy_directory(config, TRAINED_POLICIES),
        name.trim(),
        body,
        selection,
        publication_reference(config, &directory, progress.as_ref()),
        progress.map(|progress| progress.metadata.servo_profile),
        append_to,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch() -> PathBuf {
        crate::platform::helpers::test_directory().join(format!("rounds-{}", uuid::Uuid::new_v4()))
    }

    fn input(state: &DesktopState) -> TrainingStartInput {
        TrainingStartInput {
            initialization: None,
            replace_existing_experiment: false,
            program: "uv".into(),
            args: [
                "run",
                "train",
                "Mjlab-Velocity-Flat-MicroDuck",
                "--num-envs",
                "2",
                "--seed",
                "0",
                "--agent.max-iterations",
                "1",
                "--agent.save-interval",
                "1",
                "--agent.num-steps-per-env",
                "8",
                "--agent.logger",
                "tensorboard",
                "--agent.upload-model",
                "False",
            ]
            .map(str::to_owned)
            .to_vec(),
            virtual_machine_id: state.virtual_machines.lock().unwrap()[0].id.clone(),
            policy_id: None,
            experiment_id: Some("rehearsal".into()),
            recipe: "round-test".into(),
            teacher_motion_provenance: "task".into(),
            dataset_path: None,
        }
    }

    #[test]
    fn task_source_lookup_uses_the_history_summary_and_is_optional() {
        use crate::types::{ModelKindKey, TrainingRecordingModel};

        let config = scratch().join("config");
        let state = DesktopState::new(Some(config.clone()));
        let mut request = input(&state);
        let first = allocate(Some(&config), &mut request, "run-one").unwrap();
        let second = allocate(Some(&config), &mut request, "run-two").unwrap();
        let task = task_id(&request).unwrap().to_owned();
        assert!(task_sources(Some(&config), &task).unwrap().is_none());

        for (round, model) in [(&first, ModelKindKey::Hd1910), (&second, ModelKindKey::Xl330)] {
            record_sources(round, &TrainingSources {
                target_model_kind: model,
                recordings: vec![TrainingRecordingModel {
                    id: "recording".into(),
                    model_kinds: vec!["xl330".into()],
                }],
            }).unwrap();
            assert!(!round.join(TRAINING_SOURCES_FILE).exists());
        }
        assert_eq!(task_sources(Some(&config), &task).unwrap().unwrap().target_model_kind, ModelKindKey::Xl330);

        let index = first.parent().unwrap().join(TRAINING_SOURCES_FILE);
        fs::write(index, "invalid json").unwrap();
        assert!(task_sources(Some(&config), &task).unwrap().is_none());
        assert_eq!(list(Some(&config)).unwrap().len(), 2);
    }

    #[test]
    fn rounds_have_stable_lineage_and_never_become_policies_automatically() {
        let config = scratch().join("config");
        let state = DesktopState::new(Some(config.clone()));
        let mut request = input(&state);
        let first = allocate(Some(&config), &mut request, "run-one").unwrap();
        let second = allocate(Some(&config), &mut request, "run-two").unwrap();
        assert!(first.ends_with("rehearsal/round-0001"));
        assert!(second.ends_with("rehearsal/round-0002"));
        assert_eq!(list(Some(&config)).unwrap().len(), 2);
        assert!(!policy_directory(Some(&config), TRAINED_POLICIES).exists());
        assert!(directory(Some(&config), "../outside").is_err());
        request.experiment_id = Some("../outside".into());
        assert!(allocate(Some(&config), &mut request, "run-three").is_err());
        request.experiment_id = Some("rehearsal".into());
        request.args[2] = "different-task".into();
        assert!(allocate(Some(&config), &mut request, "run-three").is_err());
        assert!(checkpoint(&first, "../outside").is_err());
    }

    #[test]
    fn resume_can_select_a_checkpoint_with_a_stale_digest() {
        let config = scratch().join("config");
        let state = DesktopState::new(Some(config.clone()));
        let mut request = input(&state);
        let parent = allocate(Some(&config), &mut request, "run-parent").unwrap();
        let snapshot = parent.join("checkpoints/update-001");
        fs::create_dir_all(&snapshot).unwrap();
        let file = parent.join("update-001.pt");
        fs::write(&file, b"replacement checkpoint").unwrap();
        let previous_sha256 = "a".repeat(64);
        write(
            &snapshot.join("checkpoint.json"),
            &Checkpoint {
                id: "update-001".into(),
                file: "update-001.pt".into(),
                sha256: previous_sha256.clone(),
                iteration: 1,
            },
        )
        .unwrap();
        assert_eq!(list(Some(&config)).unwrap()[0].checkpoints.len(), 1);
        assert!(verified_checkpoint(&parent, "update-001").is_err());
        request.initialization = Some(crate::types::Initialization {
            mode: crate::types::InitializationMode::Resume,
            parent_run_id: "run-parent".into(),
            checkpoint: "update-001".into(),
            reset_normalization: false,
        });
        let child = allocate(Some(&config), &mut request, "run-child").unwrap();
        let mut command = std::process::Command::new("uv");
        install_initialization(&request, &child, &mut command).unwrap();
        let emitted: serde_json::Value = read(&child.join("initialization.json")).unwrap();
        assert_eq!(emitted["checkpoint_sha256"], previous_sha256);
        let path = PathBuf::from(emitted["checkpoint_path"].as_str().unwrap());
        assert_eq!(path, file.canonicalize().unwrap());
    }

    #[test]
    fn external_round_exposes_its_combined_source_without_progress() {
        let config = scratch().join("config");
        let state = DesktopState::new(Some(config.clone()));
        let mut request = input(&state);
        request.args[2] = EUREKA_TASK.into();
        let directory = allocate(Some(&config), &mut request, "run-eureka").unwrap();
        let snapshot = directory.join("checkpoints/update-25");
        fs::create_dir_all(&snapshot).unwrap();
        let checkpoint = b"intermediate training checkpoint fixture";
        fs::write(snapshot.join("policy.pt"), checkpoint).unwrap();
        write(
            &snapshot.join("checkpoint.json"),
            &Checkpoint {
                id: "update-25".into(),
                file: "checkpoints/update-25/policy.pt".into(),
                sha256: format!("{:x}", Sha256::digest(checkpoint)),
                iteration: 25,
            },
        )
        .unwrap();
        let source_path = directory.join("data-source.json");
        let mut source = CombinedTrainingSource {
            version: 1,
            id: "stand-up".into(),
            name: "起立联合录制".into(),
            model_kind: crate::types::ModelKindKey::Hd1910,
            recordings: ["low", "standing"]
                .map(|role| crate::types::TrainingRecordingSource {
                    role: role.into(),
                    recording_id: format!("recording-{role}"),
                    mcap_sha256: "a".repeat(64),
                })
                .to_vec(),
            preview_starts: vec![],
            training_groups: vec![],
        };
        write(&source_path, &source).unwrap();
        let rounds = list(Some(&config)).unwrap();
        assert_eq!(rounds[0].record.task_id, EUREKA_TASK);
        assert!(rounds[0].progress.is_none());
        assert_eq!(rounds[0].checkpoints[0].iteration, 25);
        assert_eq!(rounds[0].preview_model_kind, Some(crate::types::ModelKindKey::Hd1910));
        source.recordings.truncate(1);
        write(&source_path, &source).unwrap();
        assert!(combined_source(&directory).unwrap().is_some());
        fs::write(&source_path, b"{").unwrap();
        let rounds = list(Some(&config)).unwrap();
        assert!(rounds[0].preview_model_kind.is_none());
        assert!(rounds[0].preview_error.is_some());
        assert_eq!(rounds[0].checkpoints[0].iteration, 25);
    }
}
