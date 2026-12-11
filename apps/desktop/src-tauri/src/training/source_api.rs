//! Native recording capabilities used by Python training adapters.

use std::io;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::runtime::recordings::clips;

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
    }
    .map_err(|error| error.to_string())?;
    serde_json::to_writer(io::stdout().lock(), &result).map_err(|error| error.to_string())
}
