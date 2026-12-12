//! Native recording capabilities used by Python training adapters.

use std::io;
use std::path::{Path, PathBuf};

use microduck_body_runtime::training::TaskBodyDescription;
use serde::Deserialize;

use crate::runtime::recordings::{clips, recorded_start::project_recorded_start};

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
enum Request {
    Intervals {
        recording_id: String,
    },
    ExportInterval {
        recording_id: String,
        interval_id: String,
        directory: PathBuf,
    },
    ResolveClip { clip_id: String },
    ProjectStart {
        recording_id: String,
        mcap_sha256: String,
        segment: u32,
        tick: u64,
        task: Box<TaskBodyDescription>,
    },
}

pub(crate) fn run(config: &Path) -> Result<(), String> {
    let request = serde_json::from_reader(io::stdin().lock()).map_err(|error| error.to_string())?;
    let config = Some(config);
    let result = match request {
        Request::Intervals { recording_id } => {
            serde_json::to_value(clips::scan(config, &recording_id)?)
        }
        Request::ExportInterval {
            recording_id,
            interval_id,
            directory,
        } => serde_json::to_value(clips::export_interval(
            config,
            recording_id,
            interval_id,
            &directory,
        )?),
        Request::ResolveClip { clip_id } => {
            let (directory, _) = clips::resolve(config, &clip_id)?;
            serde_json::to_value(directory)
        }
        Request::ProjectStart {
            recording_id,
            mcap_sha256,
            segment,
            tick,
            task,
        } => {
            let (initial_state, source_model) = project_recorded_start(
                config,
                &recording_id,
                &mcap_sha256,
                segment,
                tick,
                &task.joint_order,
            )?;
            let mut projected = serde_json::to_value(super::preview::RecordedStart {
                recording_id,
                mcap_sha256,
                segment,
                tick,
                task_description: *task,
                initial_state,
                frozen: false,
            }).map_err(|error| error.to_string())?;
            projected["sourceModelKind"] = serde_json::Value::String(source_model);
            Ok(projected)
        }
    }
    .map_err(|error| error.to_string())?;
    serde_json::to_writer(io::stdout().lock(), &result).map_err(|error| error.to_string())
}
