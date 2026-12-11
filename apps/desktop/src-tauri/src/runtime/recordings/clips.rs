//! Catalog and save contiguous native recording clips without adapting their motion data.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use microduck_body_runtime::models::assets::{OfficialAssets, load_official_body};
use serde_json::{Value, json};

use crate::types::{
    RecordingClip, RecordingClipFrame, RecordingClipInterval, RecordingClipPreview,
    RecordingClipRequest, RecordingClipScan, RecordingFrame, RecordingReadFailure,
};

use super::source::{
    TIME_TOLERANCE_S, boundary_with_period, read_frames, runtime_metadata, source_digest,
};

fn source_periods(frame: &RecordingFrame, profile: &Value) -> Result<(f64, u64), &'static str> {
    let control = profile["periods"]["control_s"]
        .as_f64()
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or("missing_control_period")?;
    let substeps = profile["periods"]["physics_substeps"]
        .as_u64()
        .filter(|value| *value > 0)
        .ok_or("missing_physics_steps")?;
    let sim = frame
        .status
        .simulation
        .as_ref()
        .ok_or("missing_simulation")?;
    if profile["body"]["id"].as_str().is_none() || profile["model_kind"].as_str().is_none() {
        return Err("missing_simulation_profile");
    }
    if !sim.time.is_finite() || sim.time < 0.0 || sim.frame.bodies.is_empty() {
        return Err("invalid_simulation_frame");
    }
    Ok((control, substeps))
}

/// Visit frames in file order. The caller receives only validated frames and current
/// segment metadata. Read errors retain the last completely decoded frame location.
fn visit(
    config: Option<&Path>,
    id: &str,
    mut consume: impl FnMut(u32, &RecordingFrame, &Value, &RecordingClipInterval) -> Result<(), String>,
) -> Result<RecordingClipScan, String> {
    let path = super::recording_path(config, id)?.join("runtime.mcap");
    let hash = source_digest(&path)?;
    let mut report = RecordingClipScan {
        recording_id: id.into(),
        mcap_sha256: hash,
        intervals: Vec::new(),
        frames_read: 0,
        excluded_reasons: BTreeMap::new(),
        read_failure: None,
    };
    let mut previous = None;
    let failure = read_frames(&path, |index, frame, context| {
        report.frames_read = index.checked_add(1).ok_or("Too many source frames")?;
        let profile = &runtime_metadata(context)["simulation_execution"];
        let timing = if frame.recording_id != id {
            Err("recording_id_mismatch")
        } else {
            source_periods(&frame, profile)
        };
        let (control_s, substeps) = match timing {
            Ok(periods) => periods,
            Err(reason) => {
                *report.excluded_reasons.entry(reason.into()).or_default() += 1;
                previous = None;
                return Ok(());
            }
        };
        let reason = previous
            .as_ref()
            .and_then(|old| boundary_with_period(old, &frame, control_s, substeps));
        if previous.is_none() || reason.is_some() {
            let sim = frame.status.simulation.as_ref().unwrap();
            let mut excluded_reasons = BTreeMap::new();
            if let Some(reason) = reason {
                excluded_reasons.insert(reason.into(), 1);
            }
            report.intervals.push(RecordingClipInterval {
                id: format!("{}-{index}", &report.mcap_sha256[..16]),
                body_id: context["runtime"]["simulation_execution"]["body"]["id"]
                    .as_str()
                    .unwrap()
                    .into(),
                model_kind: context["runtime"]["simulation_execution"]["model_kind"]
                    .as_str()
                    .unwrap()
                    .into(),
                control_s,
                segment_id: frame.segment_id,
                execution_generation: frame.status.execution_generation,
                first_frame: index,
                last_frame: index,
                first_simulation_s: sim.time,
                last_simulation_s: sim.time,
                frames: 0,
                excluded_reasons,
            });
        }
        let interval = report.intervals.last_mut().unwrap();
        interval.last_frame = index;
        interval.last_simulation_s = frame.status.simulation.as_ref().unwrap().time;
        interval.frames += 1;
        consume(index, &frame, context, interval)?;
        previous = Some(frame);
        Ok(())
    })?;
    report.read_failure = failure.map(|(bytes_read, reason)| RecordingReadFailure {
        bytes_read,
        last_reliable_frame: report.frames_read.checked_sub(1),
        reason,
    });
    if source_digest(&path)? != report.mcap_sha256 {
        return Err("Recording changed during source scan".into());
    }
    Ok(report)
}

pub(crate) fn scan(config: Option<&Path>, id: &str) -> Result<RecordingClipScan, String> {
    visit(config, id, |_, _, _, _| Ok(()))
}

fn source_scene(metadata: &Value) -> Result<(duck_body::OfficialScene, Vec<f64>), String> {
    let profile = &runtime_metadata(metadata)["simulation_execution"];
    let assets = OfficialAssets::Embedded;
    let body = load_official_body(&assets).map_err(|error| error.to_string())?;
    let mut template = body.template().clone();
    template.assets.display_mjcf = profile["simulation"]["scenario"]["robot_xml"]
        .as_str()
        .ok_or("录制缺少机器人场景")?
        .into();
    let scene = duck_body::OfficialScene::from_body(&template, &assets)
        .map_err(|error| error.to_string())?;
    Ok((scene, template.control.home_pose))
}

pub(crate) fn preview(
    config: Option<&Path>,
    recording_id: &str,
    interval_id: &str,
) -> Result<RecordingClipPreview, String> {
    const MAX_FRAMES: usize = 2000;
    let mut scene: Option<crate::types::SceneInfo> = None;
    let mut frames = Vec::new();
    let mut last = None;
    let mut stride = 1usize;
    let report = visit(config, recording_id, |index, frame, metadata, interval| {
        if interval.id != interval_id {
            return Ok(());
        }
        if scene.is_none() {
            let (model, home) = source_scene(metadata)?;
            scene = Some(crate::runtime::scene::project_scene(&model, &home)?);
        }
        let simulation = frame
            .status
            .simulation
            .as_ref()
            .expect("validated simulation");
        if simulation.frame.bodies.len() != scene.as_ref().unwrap().model.bodies.len() {
            return Err("录制帧和预览场景的刚体数量不一致".into());
        }
        let sample = RecordingClipFrame {
            time_s: simulation.time - interval.first_simulation_s,
            trunk_position: simulation.trunk_position,
            trunk_quaternion: simulation.trunk_quaternion,
            frame: simulation.frame.clone(),
        };
        if ((index - interval.first_frame) as usize).is_multiple_of(stride) {
            frames.push(sample);
            if frames.len() == MAX_FRAMES {
                last = frames.pop();
                frames = std::mem::take(&mut frames).into_iter().step_by(2).collect();
                stride *= 2;
            } else {
                last = None;
            }
        } else {
            last = Some(sample);
        }
        Ok(())
    })?;
    if let Some(error) = report.read_failure {
        return Err(format!("录制读取失败：{}", error.reason));
    }
    let scene = scene.ok_or("找不到所选录制区间")?;
    frames.extend(last);
    Ok(RecordingClipPreview { scene, frames })
}

fn write_clip(
    config: Option<&Path>,
    request: &RecordingClipRequest,
    directory: &Path,
    id: String,
) -> Result<RecordingClip, String> {
    let report = scan(config, &request.recording_id)?;
    if let Some(error) = &report.read_failure {
        return Err(format!(
            "MCAP read failed after frame {:?}, byte {}: {}",
            error.last_reliable_frame, error.bytes_read, error.reason
        ));
    }
    let interval = report
        .intervals
        .iter()
        .find(|interval| interval.id == request.interval_id)
        .ok_or("Source interval no longer exists")?;
    if !request.start_s.is_finite()
        || !request.end_s.is_finite()
        || request.start_s < 0.0
        || request.end_s <= request.start_s
        || request.end_s
            > interval.last_simulation_s - interval.first_simulation_s + TIME_TOLERANCE_S
    {
        return Err("Selected times exceed source interval".into());
    }
    let frames_path = directory.join("source-frames.jsonl");
    let mut writer = BufWriter::new(File::create(&frames_path).map_err(|e| e.to_string())?);
    let mut first = None;
    let mut last = None;
    let mut count = 0;
    let mut metadata = None;
    let second = visit(config, &request.recording_id, |index, frame, context, _| {
        let time = frame.status.simulation.as_ref().unwrap().time - interval.first_simulation_s;
        if index >= interval.first_frame
            && index <= interval.last_frame
            && time >= request.start_s - TIME_TOLERANCE_S
            && time <= request.end_s + TIME_TOLERANCE_S
        {
            serde_json::to_writer(&mut writer, frame).map_err(|e| e.to_string())?;
            writeln!(writer).map_err(|e| e.to_string())?;
            let position = (index, frame.status.simulation.as_ref().unwrap().time);
            first.get_or_insert(position);
            last = Some(position);
            count += 1;
            metadata.get_or_insert_with(|| context.clone());
        }
        Ok(())
    })?;
    if second.read_failure.is_some() || second.mcap_sha256 != report.mcap_sha256 {
        return Err("Recording changed before export completed".into());
    }
    if count < 2 {
        return Err("片段至少需要两帧连续的仿真数据".into());
    }
    writer.flush().map_err(|e| e.to_string())?;
    let (first_frame, first_simulation_s) = first.expect("at least two selected frames");
    let (last_frame, last_simulation_s) = last.expect("at least two selected frames");
    let metadata = metadata.unwrap();
    let profile = &runtime_metadata(&metadata)["simulation_execution"];
    let assets = OfficialAssets::Embedded;
    let export =
        microduck_body_runtime::training::export_recorded_native_simulation(profile, &assets)?;
    let model_path = directory.join("simulation-profile.json");
    fs::write(&model_path, export).map_err(|e| e.to_string())?;
    let (scene, _) = source_scene(&metadata)?;
    let names: Vec<_> = scene.model().bodies.iter().map(|body| &body.name).collect();
    let clip = RecordingClip {
        id,
        name: request.name.trim().into(),
        recording_id: request.recording_id.clone(),
        body_id: interval.body_id.clone(),
        model_kind: interval.model_kind.clone(),
        control_s: interval.control_s,
        frames: count,
        duration_s: last_simulation_s - first_simulation_s,
    };
    let context = json!({"format_version":1, "clip":clip, "created_at_ms":super::now_ms(),
        "recording_id":request.recording_id,"interval":interval,"first_frame":first_frame,"last_frame":last_frame,
        "first_simulation_s":first_simulation_s,"last_simulation_s":last_simulation_s,
        "frames":count,"mcap_sha256":report.mcap_sha256,"frames_sha256":source_digest(&frames_path)?,"metadata":metadata,
        "simulation_sha256":source_digest(&model_path)?,"body_names":names,"excluded_reasons":report.excluded_reasons});
    std::fs::write(
        directory.join("source-context.json"),
        serde_json::to_vec(&context).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(clip)
}

pub(crate) fn save(
    config: Option<&Path>,
    request: &RecordingClipRequest,
) -> Result<RecordingClip, String> {
    if request.name.trim().is_empty() {
        return Err("请填写片段名称".into());
    }
    let recording = super::recording_path(config, &request.recording_id)?;
    if !recording.join("runtime.mcap").is_file() {
        return Err("找不到片段的原始录制".into());
    }
    let recordings = super::root(config)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let recording = recording.canonicalize().map_err(|e| e.to_string())?;
    if recording.parent() != Some(recordings.as_path()) {
        return Err("录制目录不在存档中".into());
    }
    let root = recording.join("clips");
    fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    if root.canonicalize().map_err(|e| e.to_string())? != root {
        return Err("无效的轨迹片段目录".into());
    }
    let id = format!("clip-{}", uuid::Uuid::new_v4());
    let pending = root.join(format!(".{id}"));
    fs::create_dir(&pending).map_err(|e| e.to_string())?;
    let result = write_clip(config, request, &pending, id.clone()).and_then(|clip| {
        fs::rename(&pending, root.join(&id)).map_err(|e| e.to_string())?;
        Ok(clip)
    });
    if result.is_err() {
        let _ = fs::remove_dir_all(pending);
    }
    result
}

pub(crate) fn export_interval(
    config: Option<&Path>,
    recording_id: String,
    interval_id: String,
    directory: &Path,
) -> Result<RecordingClip, String> {
    let report = scan(config, &recording_id)?;
    let interval = report
        .intervals
        .iter()
        .find(|item| item.id == interval_id)
        .ok_or("录制中找不到选定的连续区间")?;
    let request = RecordingClipRequest {
        name: super::recording_name(config, &recording_id)?,
        recording_id,
        interval_id,
        start_s: 0.0,
        end_s: interval.last_simulation_s - interval.first_simulation_s,
    };
    let id = directory
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("无效的训练录制导出目录")?
        .to_owned();
    fs::create_dir(directory).map_err(|error| error.to_string())?;
    write_clip(config, &request, directory, id)
}

fn catalog(
    config: Option<&Path>,
    recording_id: Option<&str>,
) -> Result<Vec<(PathBuf, RecordingClip)>, String> {
    let root = super::root(config);
    let recordings = if let Some(id) = recording_id {
        vec![super::recording_path(config, id)?]
    } else if !root.is_dir() {
        return Ok(vec![]);
    } else {
        fs::read_dir(&root)
            .map_err(|e| e.to_string())?
            .filter_map(Result::ok)
            .filter(|entry| entry.file_type().is_ok_and(|ty| ty.is_dir()))
            .map(|entry| entry.path())
            .collect()
    };
    let mut clips = Vec::new();
    if !root.is_dir() {
        return Ok(clips);
    }
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    for recording in recordings {
        let path = recording.join("clips");
        if !path.is_dir() {
            continue;
        }
        for entry in fs::read_dir(path)
            .map_err(|e| e.to_string())?
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_ok_and(|ty| ty.is_dir()) {
                continue;
            }
            let entry_name = entry.file_name();
            let Some(name) = entry_name.to_str().filter(|name| {
                name.as_bytes()
                    .first()
                    .is_some_and(u8::is_ascii_alphanumeric)
                    && name.chars().all(super::is_id_character)
            }) else {
                continue;
            };
            let directory = entry.path().canonicalize().map_err(|e| e.to_string())?;
            if !directory.starts_with(&root) {
                continue;
            }
            let bytes = match fs::read(directory.join("source-context.json")) {
                Ok(bytes) => bytes,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error.to_string()),
            };
            let manifest: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            let clip: RecordingClip =
                serde_json::from_value(manifest["clip"].clone()).map_err(|e| e.to_string())?;
            if manifest["format_version"] != 1
                || clip.id != name
                || recording.file_name().and_then(|id| id.to_str())
                    != Some(clip.recording_id.as_str())
            {
                return Err("轨迹片段的存档标识不一致".into());
            }
            clips.push((directory, clip));
        }
    }
    clips.sort_by(|(_, left), (_, right)| left.name.cmp(&right.name).then(left.id.cmp(&right.id)));
    Ok(clips)
}

pub(crate) fn list(
    config: Option<&Path>,
    recording_id: Option<&str>,
) -> Result<Vec<RecordingClip>, String> {
    Ok(catalog(config, recording_id)?
        .into_iter()
        .map(|(_, clip)| clip)
        .collect())
}

pub(crate) fn resolve(config: Option<&Path>, id: &str) -> Result<(PathBuf, RecordingClip), String> {
    let mut matches = catalog(config, None)?
        .into_iter()
        .filter(|(_, clip)| clip.id == id);
    let clip = matches.next().ok_or("找不到轨迹片段")?;
    if matches.next().is_some() {
        return Err("轨迹片段 ID 重复".into());
    }
    Ok(clip)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_resolves_a_clip_with_its_preserved_archive_id() {
        let config = crate::platform::helpers::test_directory()
            .join(format!("clip-archive-{}", uuid::Uuid::new_v4()))
            .join("config");
        let id = "motion-archived";
        let recording_id = "fixture-recording";
        let directory = super::super::recording_path(Some(&config), recording_id)
            .unwrap()
            .join("clips")
            .join(id);
        fs::create_dir_all(&directory).unwrap();
        let context = json!({
            "format_version": 1,
            "clip": {
                "id": id, "name": "Restored clip", "recording_id": recording_id,
                "body_id": "official", "model_kind": "xl330", "control_s": 0.02,
                "frames": 12, "duration_s": 0.22,
            }
        });
        fs::write(directory.join("source-context.json"), context.to_string()).unwrap();
        assert_eq!(list(Some(&config), None).unwrap()[0].id, id);
        let (resolved, clip) = resolve(Some(&config), id).unwrap();
        assert_eq!(resolved, directory.canonicalize().unwrap());
        assert_eq!(clip.recording_id, recording_id);
    }

    #[test]
    #[ignore = "requires a local XL330 recording"]
    fn clip_preview_uses_the_selected_interval_clock_and_scene() {
        let config =
            std::path::PathBuf::from(std::env::var_os("MICRODUCK_CLIP_TEST_CONFIG").unwrap());
        let id = std::env::var("MICRODUCK_CLIP_TEST_RECORDING").unwrap();
        let report = scan(Some(&config), &id).unwrap();
        let interval = report
            .intervals
            .iter()
            .find(|interval| interval.frames >= 3)
            .unwrap();
        let selected = preview(Some(&config), &id, &interval.id).unwrap();
        assert_eq!(selected.frames[0].time_s, 0.0);
        let duration = interval.last_simulation_s - interval.first_simulation_s;
        assert!((selected.frames.last().unwrap().time_s - duration).abs() <= TIME_TOLERANCE_S);
        assert!(selected.frames.len() <= interval.frames as usize);
        assert!(
            selected
                .frames
                .windows(2)
                .all(|pair| pair[0].time_s < pair[1].time_s)
        );
        assert!(
            selected
                .frames
                .iter()
                .all(|frame| frame.frame.bodies.len() == selected.scene.model.bodies.len())
        );
        assert!(preview(Some(&config), &id, "missing-interval").is_err());

        let scratch = crate::platform::helpers::test_directory()
            .join(format!("clip-roundtrip-{}", uuid::Uuid::new_v4()))
            .join("config");
        let recording = super::super::recording_path(Some(&scratch), &id).unwrap();
        fs::create_dir_all(&recording).unwrap();
        fs::copy(
            super::super::recording_path(Some(&config), &id)
                .unwrap()
                .join("runtime.mcap"),
            recording.join("runtime.mcap"),
        )
        .unwrap();
        let clip = save(
            Some(&scratch),
            &RecordingClipRequest {
                recording_id: id.clone(),
                interval_id: interval.id.clone(),
                name: "Fixture clip".into(),
                start_s: 0.0,
                end_s: duration.min(1.0),
            },
        )
        .unwrap();
        assert_eq!(list(Some(&scratch), Some(&id)).unwrap()[0].id, clip.id);
        let (directory, saved) = resolve(Some(&scratch), &clip.id).unwrap();
        assert_eq!(saved.frames, clip.frames);
        assert!(directory.join("source-frames.jsonl").is_file());
        assert!(directory.join("simulation-profile.json").is_file());
        assert!(!directory.join("manifest.json").exists());
        println!("CLIP_FIXTURE={}", directory.display());
    }
}
