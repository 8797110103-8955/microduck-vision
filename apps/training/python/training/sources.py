"""Provide native recording operations and run paths to training adapters."""

import json
import subprocess
from pathlib import Path


def default_training_scratch():
    cwd = Path.cwd()
    for start in (cwd, Path(__file__).resolve().parent):
        for directory in (start, *start.parents):
            if (directory / "AGENTS.md").is_file() and (directory / "apps/training/python/train.py").is_file():
                return directory / "target/training"
    return cwd / "target/training"


def preview_output_options(run_dir, config):
    if run_dir is None or len(run_dir.parents) < 3 or run_dir.parents[1].name != "runs":
        return []
    output = run_dir.parents[2]
    desktop_output = (Path(config).resolve().parent / "training").resolve()
    if output == desktop_output or (desktop_output.is_dir() and output.is_dir() and output.samefile(desktop_output)):
        return []
    return ["--output-dir", output]


class SourceContext:
    def __init__(self, args, task, target_model=None):
        self.root = (args.application_root or Path.cwd()).resolve()
        self.run_dir = args.run_dir.resolve() if args.run_dir is not None else None
        self.task = task
        self.target_model = target_model
        self.executable = args.native_executable
        self.config = args.native_config
        self.machine = args.native_machine

    def resolve(self, path):
        return (self.root / path).resolve()

    def native(self, operation, **parameters):
        if self.executable is None or self.config is None:
            raise ValueError("Recording input requires the desktop native executable and config directory")
        result = subprocess.run(
            [self.executable, "--config-dir", self.config, "training-data"],
            input=json.dumps({"operation": operation, **parameters}, allow_nan=False),
            encoding="utf-8",
            capture_output=True,
            check=False,
        )
        if result.returncode:
            raise ValueError(result.stderr.strip() or f"Native recording operation failed ({result.returncode})")
        return json.loads(result.stdout)

    def recording_intervals(self, recording_id):
        return self.native("intervals", recording_id=recording_id)

    def export_interval(self, recording_id, interval_id, directory):
        return self.native(
            "export_interval", recording_id=recording_id, interval_id=interval_id, directory=str(directory)
        )

    def clip_directory(self, clip_id):
        return Path(self.native("resolve_clip", clip_id=clip_id))

    def project_start(self, recording_id, mcap_sha256, segment, tick):
        return self.native(
            "project_start",
            recording_id=recording_id,
            mcap_sha256=mcap_sha256,
            segment=segment,
            tick=tick,
            task=self.task,
        )

    @property
    def can_replay(self):
        return bool(self.executable and self.config and self.machine)

    def replay(self, run_id, checkpoint, *, steps=None, start=None, startup=None):
        command = [
            self.executable,
            "--config-dir",
            self.config,
            "preview",
            "--machine",
            self.machine,
            "--run-id",
            run_id,
            "--checkpoint",
            checkpoint,
        ]
        command += preview_output_options(self.run_dir, self.config)
        if steps is not None:
            command += ["--steps", str(steps)]
        if start is not None:
            command += ["--start-id", start]
        if startup is not None:
            command += ["--startup-walk", startup]
        return json.loads(subprocess.run(command, capture_output=True, encoding="utf-8", check=True).stdout)
