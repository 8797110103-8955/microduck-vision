//! Read source recording frames with their segment metadata.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::types::{RecordingFrame, RuntimeState};

pub(super) const TIME_TOLERANCE_S: f64 = 1e-8;

struct CountedRead<'a> {
    reader: BufReader<File>,
    position: &'a Cell<u64>,
}

impl Read for CountedRead<'_> {
    fn read(&mut self, data: &mut [u8]) -> std::io::Result<usize> {
        let count = self.reader.read(data)?;
        self.position.set(self.position.get() + count as u64);
        Ok(count)
    }
}

pub(super) fn source_digest(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|error| error.to_string())?;
    let mut digest = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let count = file.read(&mut buffer).map_err(|error| error.to_string())?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

pub(super) fn runtime_metadata(metadata: &Value) -> &Value {
    &metadata["runtime"]
}

pub(super) fn valid_simulation(
    frame: &RecordingFrame,
    metadata: &Value,
) -> Result<(), &'static str> {
    let runtime = runtime_metadata(metadata);
    let profile = &runtime["simulation_execution"];
    if profile["model_kind"].as_str().is_none()
        || profile["periods"]["control_s"].as_f64().is_none_or(|period| period <= 0.0)
        || profile["periods"]["physics_substeps"].as_u64().is_none_or(|steps| steps == 0) {
        return Err("unsupported_source_profile");
    }
    if frame.status.runtime_state != RuntimeState::Running
        || frame.status.sensor_failures != 0
        || frame.status.active_body.is_none()
    {
        return Err("invalid_runtime_state");
    }
    let simulation = frame
        .status
        .simulation
        .as_ref()
        .ok_or("missing_simulation")?;
    let names = runtime["joint_order"]
        .as_array()
        .ok_or("missing_joint_names")?;
    if names.is_empty()
        || simulation.motor_positions.len() != names.len()
        || simulation.passive_positions.len() != names.len()
    {
        return Err("invalid_joint_or_policy_layout");
    }
    if !simulation.time.is_finite()
        || simulation.time < 0.0
        || simulation
            .motor_positions
            .iter()
            .chain(&simulation.passive_positions)
            .chain(&simulation.trunk_position)
            .chain(&simulation.trunk_quaternion)
            .chain(&simulation.base_velocity)
            .any(|value| !value.is_finite())
    {
        return Err("non_finite_state");
    }
    Ok(())
}

pub(super) fn boundary_with_period(
    previous: &RecordingFrame,
    next: &RecordingFrame,
    control_s: f64,
    physics_steps: u64,
) -> Option<&'static str> {
    let old = previous
        .status
        .simulation
        .as_ref()
        .expect("validated simulation");
    let new = next
        .status
        .simulation
        .as_ref()
        .expect("validated simulation");
    if previous.segment_id != next.segment_id {
        return Some("segment_changed");
    }
    if previous.status.execution_generation != next.status.execution_generation
        || previous.status.runtime_generation != next.status.runtime_generation
        || previous.status.config_revision != next.status.config_revision
        || previous.duck_id != next.duck_id
    {
        return Some("execution_changed");
    }
    if (new.time - old.time - control_s).abs() > TIME_TOLERANCE_S {
        return Some("simulation_time_discontinuity");
    }
    if previous.status.tick.checked_add(1) != Some(next.status.tick) {
        return Some("tick_discontinuity");
    }
    if old.physics_step.checked_add(physics_steps) != Some(new.physics_step) {
        return Some("physics_step_discontinuity");
    }
    None
}

/// Visit frame messages in file order. Return the file position and error if decoding failed.
pub(super) fn read_frames(
    path: &Path,
    mut consume: impl FnMut(u32, RecordingFrame, &Value) -> Result<(), String>,
) -> Result<Option<(u64, String)>, String> {
    let position = Cell::new(0);
    let input = CountedRead {
        reader: BufReader::new(File::open(path).map_err(|e| e.to_string())?),
        position: &position,
    };
    let mut metadata = BTreeMap::new();
    let mut recording_context = json!({});
    let mut index = 0u32;
    for message in mcap::io::MessageReader::new(input) {
        let parsed = message
            .map_err(|error| error.to_string())
            .and_then(|message| match message.channel.topic.as_str() {
                "/duck/events" => {
                    let event: Value =
                        serde_json::from_slice(&message.data).map_err(|e| e.to_string())?;
                    if event["event"] == "recording_started" {
                        recording_context = event["context"]["metadata"].clone();
                    }
                    if event["event"] == "segment_started" {
                        let segment = event["context"]["segment_id"]
                            .as_u64()
                            .and_then(|v| u32::try_from(v).ok())
                            .ok_or("Invalid segment ID")?;
                        let mut context = recording_context.clone();
                        context["runtime"] = event["context"]["metadata"].clone();
                        metadata.insert(segment, context);
                    }
                    Ok(None)
                }
                "/duck/runtime" => super::decode_frame(&message.data)
                    .map(Some)
                    .map_err(|e| e.to_string()),
                _ => Ok(None),
            });
        let frame = match parsed {
            Ok(Some(frame)) => frame,
            Ok(None) => continue,
            Err(reason) => {
                return Ok(Some((position.get(), reason)));
            }
        };
        let context = metadata.get(&frame.segment_id).unwrap_or(&Value::Null);
        consume(index, frame, context)?;
        index = index.checked_add(1).ok_or("Too many source frames")?;
    }
    Ok(None)
}
