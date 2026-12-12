"""Save method-specific scores independently from the training artifact."""

import json
import subprocess
import sys
from pathlib import Path

from .runtime import write_snapshot
from .sources import SourceContext


def read_json(path):
    return json.loads(path.read_bytes())


def checkpoints(round_dir):
    return sorted(
        (read_json(path) for path in round_dir.glob("checkpoints/*/checkpoint.json")),
        key=lambda checkpoint: checkpoint["iteration"],
    )


def score_round(args, method):
    context = SourceContext(args, None)
    run_dir = context.run_dir
    if run_dir is None:
        raise ValueError("Scoring requires a run directory")
    run = read_json(run_dir / "run-result.json")
    if run["task_id"] != args.task:
        raise ValueError("Score task does not match the saved round")
    saved = run_dir / "score-context.json"
    if context.can_replay:
        write_snapshot(
            saved, {"executable": str(context.executable), "config": str(context.config), "machine": context.machine}
        )
    elif saved.is_file():
        previous = read_json(saved)
        context.executable = Path(previous["executable"])
        context.config = Path(previous["config"])
        context.machine = previous["machine"]
    print(f"Scoring {args.task}", file=sys.stderr)
    try:
        score = method.score(context, checkpoints(run_dir))
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        score = {
            "status": "failed",
            "error": error.stderr.strip()
            if isinstance(error, subprocess.CalledProcessError) and error.stderr
            else str(error),
        }
    result = {"task_id": args.task, **score}
    write_snapshot(run_dir / "scores.json", result)
    return result
