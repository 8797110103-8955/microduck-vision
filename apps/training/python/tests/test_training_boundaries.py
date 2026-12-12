"""Exercise import boundaries in fresh interpreters, including vendor hooks."""

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PYTHON = Path(__file__).resolve().parents[1]


class TrainingBoundaryTests(unittest.TestCase):
    def run_isolated(self, code):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-B", "-c", code],
                cwd=directory,
                env={**os.environ, "PYTHONPATH": str(PYTHON)},
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_shared_modules_do_not_import_methods_or_cli(self):
        for path in (PYTHON / "training").glob("*.py"):
            # Discovery composes all application tasks; execution helpers stay independent.
            if path.name == "tasks.py":
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                imports = (
                    [alias.name for alias in node.names]
                    if isinstance(node, ast.Import)
                    else ([node.module or ""] if isinstance(node, ast.ImportFrom) else [])
                )
                for name in imports:
                    self.assertFalse(name == "train" or name.startswith(("deepmimic", "eureka")), (path, name))
                if path.name == "body.py" and isinstance(node, (ast.If, ast.Match)):
                    expression = node.test if isinstance(node, ast.If) else node.subject
                    self.assertNotIn("model_kind", ast.unparse(expression))

    def test_converter_does_not_load_mjlab_registry_or_initialize_cuda(self):
        self.run_isolated("""
import importlib.abc
import sys
attempted = []
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "mjlab" or fullname.startswith("mjlab_microduck"):
            attempted.append(fullname)
            raise RuntimeError("conversion must not load training tasks")
sys.meta_path.insert(0, Guard())
import torch
def forbidden(*args, **kwargs):
    attempted.append("cuda.init")
    raise RuntimeError("conversion must not initialize CUDA")
torch.cuda.init = torch.cuda._lazy_init = forbidden
import deepmimic.convert
assert not attempted, attempted
assert "mjlab_microduck.tasks" not in sys.modules
assert not torch.cuda.is_initialized()
""")

    def test_official_task_loads_without_deepmimic(self):
        self.run_isolated("""
import importlib.abc
import sys
attempted = []
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("deepmimic", "eureka")):
            attempted.append(fullname)
            raise RuntimeError("ordinary training must not load DeepMimic")
sys.meta_path.insert(0, Guard())
from training.runtime import task_config
cfg = task_config("Mjlab-Velocity-Flat-MicroDuck", [], num_envs=1, iterations=1)
assert cfg.agent.algorithm.class_name != "deepmimic.masked_ppo:MaskedPPO"
assert not attempted, attempted
assert not any(name.startswith("deepmimic") for name in sys.modules)
""")

    def test_subprocess_queries_emit_json_and_only_load_selected_method(self):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "training.tasks"],
            env={**os.environ, "PYTHONPATH": str(PYTHON)},
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        listed = json.loads(result.stdout)
        for task_id, allowed, other in (
            ("Microduck-DeepMimic-Velstand-Flat-v1", "deepmimic", "eureka"),
            ("Microduck-Eureka-StandUp-Flat-v1", "eureka", "deepmimic"),
        ):
            self.assertEqual(listed.count(task_id), 1)
            self.run_isolated(f"""
import sys
from training.tasks import task_configuration
assert task_configuration({task_id!r})["taskId"] == {task_id!r}
assert {allowed!r} + ".task" in sys.modules
assert {allowed!r} + ".run" not in sys.modules
assert not any(name.startswith({other!r}) for name in sys.modules)
""")

    def test_rejects_a_task_registered_by_another_provider(self):
        self.run_isolated("""
from training.tasks import register_application_tasks
register_application_tasks("Mjlab-Velocity-Flat-MicroDuck")
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, register_mjlab_task
official = "Mjlab-Velocity-Flat-MicroDuck"
for task in ("Microduck-DeepMimic-Velstand-Flat-v1", "Microduck-Eureka-StandUp-Flat-v1"):
    register_mjlab_task(task, load_env_cfg(official), load_env_cfg(official, play=True), load_rl_cfg(official))
    try:
        register_application_tasks(task)
    except ValueError as error:
        assert "already registered" in str(error)
    else:
        raise AssertionError("accepted another provider's registration")
""")
