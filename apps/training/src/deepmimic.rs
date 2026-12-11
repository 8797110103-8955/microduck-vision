//! DeepMimic launch options and training progress.

use serde::{Deserialize, Serialize};

pub const METHOD: &str = "deepmimic";
pub const TASK_ID: &str = "Microduck-DeepMimic-Velstand-Flat-v1";

#[derive(Debug, Clone, Serialize, Deserialize, specta::Type)]
#[serde(rename_all = "camelCase")]
pub struct TrainingOptions {
    pub clip_id: Option<String>,
    pub recording_id: Option<String>,
    pub seed: Option<u32>,
    pub num_envs: Option<u32>,
    pub iterations: Option<u32>,
    #[serde(default)]
    pub baseline: bool,
}

impl TrainingOptions {
    pub fn validate(&self) -> Result<(), String> {
        let reference = match (&self.clip_id, &self.recording_id) {
            (Some(id), None) | (None, Some(id)) => id,
            _ => return Err("DeepMimic requires one recording or clip".into()),
        };
        if !valid_id(reference)
            || self.num_envs == Some(0)
            || self.iterations == Some(0)
            || self.seed.is_some_and(|seed| seed > i32::MAX as u32)
        {
            return Err(
                "DeepMimic requires a recording clip and positive environment/iteration counts"
                    .into(),
            );
        }
        Ok(())
    }

    pub fn method(&self) -> &'static str {
        if self.baseline {
            "ppo-baseline"
        } else {
            METHOD
        }
    }

    pub fn arguments(&self, clip: Option<&std::path::Path>) -> Result<Vec<String>, String> {
        self.validate()?;
        let reference = if let Some(recording) = &self.recording_id {
            ["--deepmimic-recording".into(), recording.clone()]
        } else {
            let clip = clip.ok_or("Recording clip directory is required")?;
            [
                "--deepmimic-clip".into(),
                clip.to_string_lossy().into_owned(),
            ]
        };
        let mut args = crate::launch::task_arguments(TASK_ID, reference);
        for (flag, value) in [
            ("--seed", self.seed),
            ("--num-envs", self.num_envs),
            ("--iterations", self.iterations),
        ] {
            if let Some(value) = value {
                args.extend([flag.into(), value.to_string()]);
            }
        }
        if self.baseline {
            args.push("--deepmimic-baseline".into());
        }
        Ok(args)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, specta::Type)]
#[serde(rename_all = "camelCase")]
pub struct TrainingProvenance {
    pub training_method: String,
    pub bundle_id: String,
    pub source_recording_id: String,
    pub seed: u32,
    pub num_envs: u32,
    pub iterations: u32,
    pub metadata_file: String,
}

pub fn valid_id(value: &str) -> bool {
    !value.is_empty()
        && value != "."
        && value != ".."
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}
