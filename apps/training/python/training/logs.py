"""Read the shared application log record used by Rust and Python tools."""

import json


def read_log_records(path):
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            record = json.loads(line)
            if (
                not isinstance(record, dict)
                or type(record.get("timestamp_ms")) is not int
                or not all(
                    isinstance(record.get(key), str) and record[key]
                    for key in ("app_session_id", "category", "level", "event")
                )
                or "context" not in record
            ):
                raise ValueError(f"invalid log record at {path}:{line_number}")
            yield record
