//! Resolve a generic recording clip for the Python training method.

use std::path::{Path, PathBuf};

use microduck_training::deepmimic::{TASK_ID, TrainingOptions, TrainingProvenance};

use crate::runtime::session::state::DesktopState;
use crate::types::TrainingStartInput;

pub(super) struct Input {
    pub options: TrainingOptions,
    pub directory: Option<PathBuf>,
    pub recording_id: String,
}

impl Input {
    pub(super) fn arguments(&self) -> Result<Vec<String>, String> {
        self.options.arguments(self.directory.as_deref())
    }

    pub(super) fn source(&self) -> String {
        match &self.options.clip_id {
            Some(id) => format!("recording-clip:{id}"),
            None => format!("recording:{}", self.recording_id),
        }
    }

    pub(super) fn provenance(
        &self,
        config_dir: Option<&Path>,
    ) -> Result<TrainingProvenance, String> {
        let (seed, num_envs, iterations) = match (
            self.options.seed,
            self.options.num_envs,
            self.options.iterations,
        ) {
            (Some(seed), Some(num_envs), Some(iterations)) => (seed, num_envs, iterations),
            _ => {
                let project = microduck_training::bundle::project()?;
                let defaults =
                    microduck_training::launch::task_configuration(&project, config_dir, TASK_ID)?;
                let value = |request: Option<u32>, name| match request {
                    Some(value) => Ok(value),
                    None => defaults.unsigned_default(name),
                };
                (
                    value(self.options.seed, "seed")?,
                    value(self.options.num_envs, "num_envs")?,
                    value(self.options.iterations, "iterations")?,
                )
            }
        };
        Ok(TrainingProvenance {
            training_method: self.options.method().into(),
            bundle_id: self
                .options
                .clip_id
                .clone()
                .unwrap_or_else(|| self.recording_id.clone()),
            source_recording_id: self.recording_id.clone(),
            seed,
            num_envs,
            iterations,
            metadata_file: "training-metadata.json".into(),
        })
    }
}

pub(super) fn resolve(
    state: &DesktopState,
    input: &TrainingStartInput,
) -> Result<Option<Input>, String> {
    let Some(options) = &input.deepmimic else {
        if input.args.get(2).is_some_and(|task| task == TASK_ID) {
            return Err("DeepMimic 训练必须选择轨迹片段".into());
        }
        return Ok(None);
    };
    options.validate()?;
    if input.dataset_path.is_some()
        || input
            .policy_id
            .as_deref()
            .is_some_and(|id| !id.trim().is_empty())
        || !input.args.is_empty()
    {
        return Err("选择轨迹片段后，请移除 BC 数据集、参考策略和自定义命令参数".into());
    }
    let (directory, recording_id) = if let Some(id) = &options.clip_id {
        let (directory, clip) =
            crate::runtime::recordings::clips::resolve(state.config_dir.as_deref(), id)?;
        (Some(directory), clip.recording_id)
    } else {
        (None, options.recording_id.clone().ok_or("请选择录制")?)
    };
    Ok(Some(Input {
        options: options.clone(),
        directory,
        recording_id,
    }))
}
