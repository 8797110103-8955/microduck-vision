"""Read native preview evidence from one JSON Lines log."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .logs import read_log_records


PREVIEW_CATEGORY = "training.preview"


@dataclass(frozen=True)
class PreviewLog:
    records: dict
    samples: list
    samples_sha256: str


def read_preview_log(path):
    records = {}
    samples = []
    digest = hashlib.sha256()
    for record in read_log_records(path):
        if record["category"] != PREVIEW_CATEGORY:
            continue
        event, context = record["event"], record["context"]
        if event == "sample":
            digest.update(json.dumps(context, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
            digest.update(b"\n")
            samples.append(context)
        else:
            if event in records:
                raise ValueError(f"duplicate {event} in preview log {path}")
            records[event] = context
    if "request" not in records:
        raise ValueError(f"preview log has no request: {path}")
    return PreviewLog(records, samples, digest.hexdigest())


def read_scored_preview(result):
    path = Path(result["preview_log"])
    replay = read_preview_log(path)
    if replay.samples_sha256 != result["samples_sha256"]:
        raise ValueError(f"native samples changed: {path}")
    return replay
