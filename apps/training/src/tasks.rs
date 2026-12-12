//! Read-only descriptions of configurations supplied by the Python task registry.

use std::collections::BTreeMap;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, specta::Type)]
#[serde(rename_all = "lowercase")]
pub enum ParameterKind {
    Integer,
    Number,
    Text,
    Path,
    Boolean,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, specta::Type)]
#[serde(untagged)]
pub enum ParameterDefault {
    Unsigned(u32),
    Number(f64),
    Text(String),
    Boolean(bool),
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, specta::Type)]
#[serde(rename_all = "camelCase")]
pub struct TaskParameter {
    pub key: String,
    pub kind: ParameterKind,
    pub flag: Option<String>,
    pub default_value: Option<ParameterDefault>,
    pub default_source: String,
    pub minimum: Option<f64>,
    pub maximum: Option<f64>,
    pub choices: Vec<String>,
    pub choice_labels: BTreeMap<String, String>,
    pub help: Option<String>,
    pub label: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, specta::Type)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum TaskSource {
    Recording {
        label: String,
        name_suffix: Option<String>,
        recording_flag: String,
        clip_flag: String,
    },
    Script {
        label: String,
        parameter_key: String,
        placeholder: String,
        storage_key: String,
    },
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, specta::Type)]
#[serde(rename_all = "camelCase")]
pub struct DesktopTrainingTask {
    pub task_id: String,
    pub label: String,
    pub source: TaskSource,
    pub experiment_prefix: String,
    pub recipe: String,
    pub recorded_preview: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, specta::Type)]
#[serde(rename_all = "camelCase")]
pub struct TaskEnvironmentConfiguration {
    pub num_envs: u32,
    pub control_hz: f64,
    pub episode_length_s: f64,
    pub terrain: Option<String>,
    pub json: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, specta::Type)]
#[serde(rename_all = "camelCase")]
pub struct RandomizationParameter {
    pub key: String,
    pub label: String,
    pub minimum: f64,
    pub maximum: f64,
    pub unit: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, specta::Type)]
#[serde(rename_all = "camelCase")]
pub struct TaskConfiguration {
    pub task_id: String,
    pub runner: String,
    pub algorithm: String,
    pub max_iterations: u32,
    pub training: TaskEnvironmentConfiguration,
    pub play: TaskEnvironmentConfiguration,
    pub rl_json: String,
    pub parameters: Vec<TaskParameter>,
    pub randomization: Vec<RandomizationParameter>,
}
