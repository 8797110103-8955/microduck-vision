//! Locate and validate the physics state at a recorded starting pose.

use std::collections::BTreeMap;
use std::path::Path;

use microduck_body_runtime::simulation::mujoco::{BacklashInitialState, SimulationInitialState};
use serde_json::Value;

use crate::types::RecordingFrame;

use super::source::{
    boundary_with_period, read_frames, runtime_metadata, source_digest, valid_simulation,
};

fn visit(
    config: Option<&Path>,
    id: &str,
    sha256: &str,
    mut consume: impl FnMut(&RecordingFrame, &Value) -> Result<(), String>,
) -> Result<(), String> {
    let path = super::recording_path(config, id)?.join("runtime.mcap");
    if source_digest(&path)? != sha256 {
        return Err("回放初态的 MCAP 摘要与录制不匹配".into());
    }
    let failure = read_frames(&path, |_, frame, context| {
        if frame.recording_id == id && valid_simulation(&frame, context).is_ok() {
            consume(&frame, context)?;
        }
        Ok(())
    })?;
    if failure.is_some() || source_digest(&path)? != sha256 {
        return Err("回放初态的 MCAP 摘要或读取状态无效".into());
    }
    Ok(())
}

pub(crate) fn verify_recorded_start(
    config: Option<&Path>,
    id: &str,
    sha256: &str,
    segment: u32,
    tick: u64,
    projected: &SimulationInitialState,
    joint_order: &[String],
) -> Result<(), String> {
    if let Some(backlash) = &projected.backlash {
        let (recorded, _) = project_recorded_start(config, id, sha256, segment, tick, joint_order)?;
        let recorded_backlash = recorded.backlash.expect("projected backlash state");
        for (actual, expected) in [
            (
                projected.root_pose.as_slice(),
                recorded.root_pose.as_slice(),
            ),
            (
                projected.root_velocity.as_slice(),
                recorded.root_velocity.as_slice(),
            ),
            (&projected.joint_positions, &recorded.joint_positions),
            (&projected.joint_velocities, &recorded.joint_velocities),
            (&backlash.positions, &recorded_backlash.positions),
            (&backlash.velocities, &recorded_backlash.velocities),
        ] {
            if actual.len() != expected.len()
                || !actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() <= 1e-8)
            {
                return Err("XL330 回放初态与录制不匹配".into());
            }
        }
        return Ok(());
    }
    let mut found = false;
    visit(config, id, sha256, |frame, context| {
        if frame.segment_id != segment || frame.status.tick != tick {
            return Ok(());
        }
        let simulation = frame
            .status
            .simulation
            .as_ref()
            .expect("validated simulation");
        let recorded_root = [simulation.trunk_position[2]]
            .into_iter()
            .chain(simulation.trunk_quaternion)
            .chain(simulation.base_velocity);
        let projected_root = projected.root_pose[2..]
            .iter()
            .chain(&projected.root_velocity);
        let names_match = runtime_metadata(context)["joint_order"]
            .as_array()
            .is_some_and(|names| {
                names
                    .iter()
                    .map(Value::as_str)
                    .eq(joint_order.iter().map(|name| Some(name.as_str())))
            });
        if found
            || !names_match
            || projected.root_pose[..2] != [0.0; 2]
            || projected_root
                .zip(recorded_root)
                .any(|(actual, expected)| (actual - expected).abs() > 1e-8)
        {
            return Err("回放初态的根状态或关节顺序与录制不匹配".into());
        }
        found = true;
        Ok(())
    })?;
    if !found {
        return Err("回放初态的 MCAP、分段或控制步与录制不匹配".into());
    }
    Ok(())
}

pub(crate) fn project_recorded_start(
    config: Option<&Path>,
    id: &str,
    sha256: &str,
    segment: u32,
    tick: u64,
    joint_order: &[String],
) -> Result<(SimulationInitialState, String), String> {
    let mut frames = BTreeMap::new();
    visit(config, id, sha256, |frame, context| {
        if frame.segment_id != segment || frame.status.tick.abs_diff(tick) > 1 {
            return Ok(());
        }
        let runtime = runtime_metadata(context);
        let names_match = runtime["joint_order"].as_array().is_some_and(|names| {
            names
                .iter()
                .map(Value::as_str)
                .eq(joint_order.iter().map(|name| Some(name.as_str())))
        });
        let profile = &runtime["simulation_execution"];
        let source = (
            profile["model_kind"].as_str().unwrap().to_owned(),
            profile["periods"]["control_s"].as_f64().unwrap(),
            profile["periods"]["physics_substeps"].as_u64().unwrap(),
        );
        if !names_match || frames.insert(frame.status.tick, (frame.clone(), source)).is_some() {
            return Err("录制初态的关节顺序或帧号无效".into());
        }
        Ok(())
    })?;
    let (frame, source) = frames.get(&tick).ok_or("录制缺少指定初态帧")?;
    let prev = tick
        .checked_sub(1)
        .and_then(|i| frames.get(&i))
        .filter(|(prev, period)| {
            prev.episode_id == frame.episode_id && period == source
                && boundary_with_period(prev, frame, source.1, source.2).is_none()
        })
        .map(|(prev, _)| prev);
    let next = tick
        .checked_add(1)
        .and_then(|i| frames.get(&i))
        .filter(|(next, period)| {
            next.episode_id == frame.episode_id && period == source
                && boundary_with_period(frame, next, source.1, source.2).is_none()
        })
        .map(|(next, _)| next);
    if prev.is_none() && next.is_none() {
        return Err("录制初态缺少同回合的连续帧，无法恢复关节速度".into());
    }
    let state = frame.status.simulation.as_ref().unwrap();
    let left = prev.unwrap_or(frame).status.simulation.as_ref().unwrap();
    let right = next.unwrap_or(frame).status.simulation.as_ref().unwrap();
    let elapsed = right.time - left.time;
    let derivative =
        |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| (b - a) / elapsed).collect();
    let [w, x, y, z] = state.trunk_quaternion;
    Ok((
        SimulationInitialState {
            root_pose: [0.0, 0.0, state.trunk_position[2], w, x, y, z],
            root_velocity: state.base_velocity,
            joint_positions: state.motor_positions.clone(),
            joint_velocities: derivative(&left.motor_positions, &right.motor_positions),
            backlash: Some(BacklashInitialState {
                positions: state.passive_positions.clone(),
                velocities: derivative(&left.passive_positions, &right.passive_positions),
            }),
        },
        source.0.clone(),
    ))
}
