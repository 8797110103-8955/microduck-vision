"""Load a user provider and archive its resolved Eureka training and preview cases."""

import hashlib
import json
from typing import Any

from training.runtime import write_snapshot

from .standup import project_start, read_starts

DEFAULT_SOURCE = "./training/eureka.py"


def prepare_source(context, path, limits=None):
    path = context.resolve(path)
    directory = context.run_dir
    program = path.read_bytes()
    identity = {"path": str(path), "sha256": hashlib.sha256(program).hexdigest()}
    target_model = context.target_model
    saved = directory / "source-provider.json"
    reset_path = directory / "recorded-starts.json"
    if saved.is_file():
        prepared = json.loads(saved.read_bytes())
        if prepared["provider"] != identity or prepared["target_model"] != target_model:
            raise ValueError("Eureka data provider or target changed after the round was described")
        return reset_path, prepared

    # Execute the bytes that are archived for this run. __file__ points at the
    # original script so providers can resolve their own neighboring inputs.
    namespace: dict[str, Any] = {"__file__": str(path), "__name__": "__eureka_source__"}
    exec(compile(program, str(path), "exec"), namespace)  # noqa: S102 - the selected provider is Python code
    provide = namespace.get("provide")
    if not callable(provide):
        raise ValueError(f"{path} must define provide(context)")  # noqa: TRY004 - invalid provider contract
    supplied = provide(context)
    groups, previews = supplied["training_groups"], supplied["preview_starts"]
    identifiers, recordings, projected, used = set(), {}, {}, set()
    source_models = {}
    frozen = set()
    preview_frames = {}

    def project(case, *, preview=False):
        case_id, recording_id, digest, segment, tick = (
            case[key] for key in ("id", "recording_id", "mcap_sha256", "segment", "tick")
        )
        if (
            not isinstance(case_id, str)
            or not case_id
            or case_id in identifiers
            or not all(c.isascii() and (c.isalnum() or c in "-_") for c in case_id)
        ):
            raise ValueError(f"Invalid or repeated Eureka start ID: {case_id!r}")
        if (
            not isinstance(recording_id, str)
            or not recording_id
            or recording_id in (".", "..")
            or not all(c.isascii() and (c.isalnum() or c in "-_.") for c in recording_id)
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
            or type(segment) is not int
            or not 0 <= segment < 2**32
            or type(tick) is not int
            or not 0 <= tick < 2**64
        ):
            raise ValueError(f"Invalid recording coordinates for Eureka start {case_id}")
        identifiers.add(case_id)
        frame = (digest, segment, tick)
        if preview:
            preview_frames.setdefault((digest, segment), set()).add(tick)
        elif frame in used or any(abs(tick - other) <= 2 for other in preview_frames.get((digest, segment), ())):
            raise ValueError(f"Eureka training case {case_id} repeats a frame or overlaps a preview case")
        else:
            used.add(frame)
        previous = recordings.setdefault(recording_id, digest)
        if previous != digest:
            raise ValueError(f"Inconsistent recording checksum for {recording_id}")
        if "initial_state" in case:
            projected[case_id] = {
                "recordingId": recording_id,
                "mcapSha256": digest,
                "segment": segment,
                "tick": tick,
                "taskDescription": context.task,
                "initialState": case["initial_state"],
                "sourceModelKind": case.get("source_model_kind"),
            }
            frozen.add(case_id)
        else:
            try:
                projected[case_id] = context.project_start(recording_id, digest, segment, tick)
            except ValueError as error:
                raise ValueError(f"Cannot project Eureka case {case_id} from {recording_id}: {error}") from error
        record = projected[case_id]
        model = record.pop("sourceModelKind", None)
        source_models.setdefault(recording_id, set()).add(model or "unknown")
        names = context.task["joint_order"]
        record["initialState"] = project_start(
            record["initialState"], names, backlash=context.task["requires_backlash"], limits=limits or {}
        )
        return {**record["initialState"], "id": case_id, "jointNames": names}

    preview_starts = []
    preview_states = []
    for case in previews:
        label = case["label"]
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Eureka preview starts require a label")
        preview_states.append(project(case, preview=True))
        preview_starts.append({"id": case["id"], "label": label})
    manifest = {
        "groups": [
            {"id": group["id"], "weight": group["weight"], "starts": [project(case) for case in group["starts"]]}
            for group in groups
        ]
    }
    read_starts(json.dumps(manifest, allow_nan=False))
    if preview_states:
        read_starts(json.dumps({"groups": [{"id": "preview", "weight": 1, "starts": preview_states}]}, allow_nan=False))
    source = {
        "version": 1,
        "id": "eureka-provider",
        "name": path.stem,
        "modelKind": target_model,
        "recordings": [
            {"role": recording_id, "recordingId": recording_id, "mcapSha256": digest}
            for recording_id, digest in recordings.items()
        ],
        "trainingGroups": [
            {"id": group["id"], "weight": group["weight"], "starts": [case["id"] for case in group["starts"]]}
            for group in groups
        ],
        "previewStarts": preview_starts,
    }
    directory.mkdir(parents=True, exist_ok=True)
    starts_dir = directory / "starts"
    starts_dir.mkdir(exist_ok=True)
    frozen_starts = {}
    for case_id, state in projected.items():
        output = starts_dir / f"{case_id}.json"
        write_snapshot(output, state)
        if case_id in frozen:
            frozen_starts[case_id] = hashlib.sha256(output.read_bytes()).hexdigest()
    write_snapshot(reset_path, manifest)
    write_snapshot(directory / "data-source.json", source)
    write_snapshot(
        directory / "score-cases.json",
        [{"id": case["id"], "group": case.get("group", "diagnostic")} for case in previews],
    )
    (directory / "eureka-source.py").write_bytes(program)
    prepared = {
        "provider": identity,
        "frozen_starts": frozen_starts,
        "target_model": target_model,
        "recording_models": {key: sorted(models) for key, models in source_models.items()},
    }
    write_snapshot(saved, prepared)
    return reset_path, prepared
