import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from eureka.source import prepare_source
from eureka.standup import project_start


class EurekaSourceTests(unittest.TestCase):
    def test_projects_backlash_state_into_a_single_hinge_and_checks_target_limits(self):
        raw = {
            "jointPositions": [0.55, 0.1],
            "jointVelocities": [0.3, 0.2],
            "backlash": {"positions": [0.01, -0.02], "velocities": [0.1, 0.2]},
        }
        projected = project_start(raw, ["hip", "knee"], backlash=False, limits={"hip": (-0.5, 0.5)})
        self.assertNotIn("backlash", projected)
        self.assertEqual(projected["jointPositions"], [0.5, 0.08])
        self.assertEqual(projected["jointVelocities"], [0, 0.4])
        self.assertEqual(raw["jointPositions"], [0.55, 0.1])

    def test_provider_can_freeze_a_preprojected_case_and_keeps_recorded_cases_native(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "round"
            task = {"joint_order": ["joint"], "requires_backlash": True}
            initial = {
                "rootPose": [0, 0, 0.1, 1, 0, 0, 0],
                "rootVelocity": [0] * 6,
                "jointPositions": [0],
                "jointVelocities": [0],
                "backlash": {"positions": [0], "velocities": [0]},
            }
            recording = {"recording_id": "archive", "segment": 1, "mcap_sha256": "a" * 64}
            project = Mock(
                return_value={
                    "recordingId": "archive",
                    "segment": 1,
                    "mcapSha256": "a" * 64,
                    "tick": 10,
                    "initialState": initial,
                    "taskDescription": task,
                    "sourceModelKind": "xl330",
                }
            )
            context = SimpleNamespace(
                resolve=lambda path: root / path, project_start=project, run_dir=run, task=task, target_model="xl330"
            )
            source = root / "eureka.py"
            data = {
                "training_groups": [
                    {
                        "id": "low",
                        "weight": 1,
                        "starts": [
                            {**recording, "id": "train", "tick": 10},
                        ],
                    }
                ],
                "preview_starts": [
                    {**recording, "id": "frozen", "tick": 20, "label": "Frozen", "initial_state": initial},
                ],
            }
            source.write_text(f"def provide(context):\n    return {data!r}\n", encoding="utf-8")
            projected, metadata = prepare_source(context, source)
            project.assert_called_once_with("archive", "a" * 64, 1, 10)
            state = run / "starts/frozen.json"
            self.assertEqual(json.loads(state.read_bytes())["initialState"], initial)
            self.assertNotIn("sourceModelKind", json.loads((run / "starts/train.json").read_bytes()))
            self.assertEqual(metadata["frozen_starts"], {"frozen": hashlib.sha256(state.read_bytes()).hexdigest()})
            self.assertEqual(prepare_source(context, source), (projected, metadata))
            project.assert_called_once()
