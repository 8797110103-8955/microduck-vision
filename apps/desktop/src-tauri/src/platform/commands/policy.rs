//! Policy management commands.
//!
//! Policy files and manifests are owned by [`crate::runtime::policy::catalog`]; this module only
//! exposes that service to the frontend and opens the cache folder when requested.

use tauri::{Manager, State};

use crate::runtime::policy::{catalog as policy, temporary};
use crate::runtime::session::state::DesktopState;
use crate::types::PolicyEntry;

#[tauri::command]
#[specta::specta]
pub(crate) fn policy_list(state: State<'_, DesktopState>) -> Result<Vec<PolicyEntry>, String> {
    temporary::list(&state, false)
}

#[tauri::command]
#[specta::specta]
pub(crate) async fn policy_refresh(
    state: State<'_, DesktopState>,
) -> Result<Vec<PolicyEntry>, String> {
    let app = state.app_handle.lock().map_err(|error| error.to_string())?
        .clone().ok_or("策略通道尚未初始化")?;
    tauri::async_runtime::spawn_blocking(move || temporary::list(app.state::<DesktopState>().inner(), true))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
#[specta::specta]
pub(crate) fn policy_download(
    state: State<'_, DesktopState>,
    id: String,
) -> Result<PolicyEntry, String> {
    policy::download(state.config_dir.as_deref(), &id)
}

#[tauri::command]
#[specta::specta]
pub(crate) fn policy_select(
    state: State<'_, DesktopState>,
    id: String,
) -> Result<PolicyEntry, String> {
    let _transition = state
        .execution_transition
        .lock()
        .map_err(|e| e.to_string())?;
    if state.recorder.is_active() {
        return Err("请先停止采集，再切换 ONNX".into());
    }
    temporary::select(&state, &id)
}

#[tauri::command]
#[specta::specta]
pub(crate) fn policy_open_folder(state: State<'_, DesktopState>) -> Result<(), String> {
    policy::open_folder(state.config_dir.as_deref())
}
