//! Training ONNX entries owned by the current desktop process.

use std::fs;

use sha2::{Digest, Sha256};

use crate::{
    runtime::{
        machines::machine_resolution::{body_profile, virtual_machine},
        session::{execution::PreviewPolicySelection, state::DesktopState},
    },
    training::{policy_artifacts, rounds},
    types::{PolicyEntry, TemporaryOnnxInput},
};

use super::catalog;

const PREFIX: &str = "temporary:";

pub(crate) fn is_temporary(id: &str) -> bool {
    id.starts_with(PREFIX)
}

#[derive(Clone)]
pub(crate) struct TemporaryPolicy {
    pub(crate) entry: PolicyEntry,
    pub(crate) model: PreviewPolicySelection,
    pub(crate) machine_id: String,
}

#[derive(Default)]
pub(crate) struct TemporaryPolicies {
    policies: Vec<TemporaryPolicy>,
    selected: Option<String>,
}

impl TemporaryPolicies {
    fn insert(&mut self, mut policy: TemporaryPolicy) -> PolicyEntry {
        policy.entry.selected = true;
        self.selected = Some(policy.entry.id.clone());
        if let Some(existing) = self.policies.iter_mut().find(|item| item.entry.id == policy.entry.id) {
            *existing = policy;
            return existing.entry.clone();
        }
        let entry = policy.entry.clone();
        self.policies.push(policy);
        entry
    }

    fn select(&mut self, id: &str) -> Result<PolicyEntry, String> {
        let mut entry = self.policies.iter().find(|item| item.entry.id == id)
            .ok_or("找不到本次启动的临时 ONNX")?.entry.clone();
        self.selected = Some(id.to_owned());
        entry.selected = true;
        Ok(entry)
    }

    pub(crate) fn selected(&self, id: &str) -> Result<TemporaryPolicy, String> {
        if self.selected.as_deref() != Some(id) {
            return Err("请先选择该临时 ONNX".into());
        }
        self.policies.iter().find(|item| item.entry.id == id)
            .cloned().ok_or_else(|| "找不到本次启动的临时 ONNX".into())
    }
}

pub(crate) fn list(state: &DesktopState, refresh: bool) -> Result<Vec<PolicyEntry>, String> {
    let config = state.config_dir.as_deref();
    let result = if refresh { catalog::refresh_list(config) } else { catalog::list(config) };
    let temporary = state.temporary_policies.lock().map_err(|error| error.to_string())?;
    let mut entries = match result {
        Ok(entries) => entries,
        Err(error) if temporary.policies.is_empty() => return Err(error),
        Err(_) => vec![],
    };
    if temporary.selected.is_some() {
        for entry in &mut entries {
            entry.selected = false;
        }
    }
    entries.extend(temporary.policies.iter().map(|item| {
        let mut entry = item.entry.clone();
        entry.selected = temporary.selected.as_deref() == Some(entry.id.as_str());
        entry
    }));
    Ok(entries)
}

pub(crate) fn select(state: &DesktopState, id: &str) -> Result<PolicyEntry, String> {
    if is_temporary(id) {
        return state.temporary_policies.lock().map_err(|error| error.to_string())?.select(id);
    }
    let result = catalog::select(state.config_dir.as_deref(), id)?;
    state.temporary_policies.lock().map_err(|error| error.to_string())?.selected = None;
    Ok(result)
}

pub(crate) fn add(state: &DesktopState, input: TemporaryOnnxInput) -> Result<PolicyEntry, String> {
    let config = state.config_dir.as_deref();
    let machine = virtual_machine(state, &input.virtual_machine_id)?;
    let round = rounds::directory(config, &input.run_id)?;
    let (_, checkpoint, snapshot) = rounds::checkpoint(&round, &input.checkpoint_id)?;
    let key = serde_json::to_vec(&(&input.run_id, &input.checkpoint_id, &input.virtual_machine_id))
        .map_err(|error| error.to_string())?;
    let id = format!("{PREFIX}{:x}", Sha256::digest(key));
    let body = body_profile(&machine.body_id)?;
    let mut model = policy_artifacts::resolve(&round, &snapshot, id.clone(), body)?;
    let training = model.training.as_mut().ok_or("训练产物缺少来源")?;
    let bytes = fs::read(&model.path).map_err(|error| error.to_string())?;
    if format!("{:x}", Sha256::digest(&bytes)) != training.sha256 {
        return Err("训练 ONNX 文件摘要与产物清单不一致".into());
    }
    training.source["training_run_id"] = serde_json::json!(input.run_id);
    training.source["checkpoint_id"] = serde_json::json!(input.checkpoint_id);
    let experiment = round.parent().and_then(std::path::Path::file_name)
        .and_then(std::ffi::OsStr::to_str).unwrap_or(&input.run_id);
    let round_name = round.file_name().and_then(std::ffi::OsStr::to_str).unwrap_or("");
    let entry = PolicyEntry {
        id,
        name: format!("{experiment} · {round_name} · 第 {} 次更新", checkpoint.iteration),
        file: model.path.file_name().and_then(std::ffi::OsStr::to_str)
            .unwrap_or("policy.onnx").to_owned(),
        source_url: String::new(),
        cached: true,
        selected: true,
        size: bytes.len() as u64,
        kind: Some("temporary".into()),
        slot: (model.command.is_some() || !training.requires_recorded_start())
            .then(|| "walk".to_owned()),
        duration_s: None,
        command: model.command.clone(),
    };
    let _transition = state.execution_transition.lock().map_err(|error| error.to_string())?;
    if state.recorder.is_active() {
        return Err("请先停止采集，再添加临时 ONNX".into());
    }
    Ok(state.temporary_policies.lock().map_err(|error| error.to_string())?.insert(TemporaryPolicy {
        entry, model, machine_id: machine.id,
    }))
}
