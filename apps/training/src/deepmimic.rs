//! DeepMimic identifiers and archived training provenance.

use serde::{Deserialize, Serialize};

pub const TASK_ID: &str = "Microduck-DeepMimic-Velstand-Flat-v1";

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
