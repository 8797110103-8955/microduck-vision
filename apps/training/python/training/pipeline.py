"""Load task configuration, resolve inputs, train and score a saved round."""

import argparse
import hashlib
import json
import os
import secrets
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

from training import randomization
from training.artifacts import write_artifact
from training.parameters import SEED_MAX, common_options, effective_values, requested_values
from training.runtime import DEFAULT_NUM_ENVS, describe_task, install_profile, task_config
from training.scoring import score_round
from training.sources import SourceContext
from training.tasks import application_package, register_application_tasks, task_randomization, training_method


def parse_parameters(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("operation", choices=("describe", "run", "score", "evaluate-teacher"))
    parser.add_argument("task")
    parser.add_argument("--joint-order", type=json.loads)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--preview-bodies", type=json.loads)
    common_options(parser)
    parser.add_argument("--client", choices=("desktop", "cli"), default="cli", help=argparse.SUPPRESS)
    parser.add_argument("--resolved-seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--teacher-spec", type=Path)
    parser.add_argument("--evaluation-steps", type=int, default=100)
    parser.add_argument("--evaluation-seed", type=int, default=0)
    parser.add_argument("--described-input-sha256", help=argparse.SUPPRESS)
    for path in ("application-root", "native-executable", "native-config"):
        parser.add_argument(f"--{path}", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--native-machine", help=argparse.SUPPRESS)
    parser.add_argument("--target-model", choices=("xl330", "hd1910", "hd1910-compatible"))
    flags = {flag.split("=", 1)[0] for flag in argv}
    if "--hf-jobs" in flags:
        parser.error("desktop training runs locally")
    selection, _ = parser.parse_known_args(argv)
    package = application_package(selection.task)
    if package and "--init-checkpoint" in flags:
        parser.error("application checkpoint inheritance requires --initialization")
    try:
        with redirect_stdout(sys.stderr):
            register_application_tasks(selection.task)
            method = training_method(selection.task)
    except KeyError as error:
        parser.error(error.args[0])
    method_options = method.add_options(parser) if method is not None else ()
    args, trailing = parser.parse_known_args(argv)
    return parser, args, trailing, flags, method, method_options


def load_configuration(args, trailing, method, joints, target_model):
    target_environment = getattr(method, "target_environment", None)
    source_factory = getattr(method, "source_spec_factory", None)
    cfg = task_config(
        args.task,
        trailing,
        num_envs=args.num_envs,
        terrain=args.terrain,
        seed=args.seed,
        iterations=args.iterations,
        default_num_envs=1 if args.operation == "evaluate-teacher" else DEFAULT_NUM_ENVS,
        environment=target_environment(target_model) if target_environment else None,
    )
    source_factory = source_factory(target_model) if source_factory else None
    description = describe_task(args.task, cfg.env, joints, source_spec_factory=source_factory)
    binding = (
        method.bind(args, cfg, description, SourceContext(args, description, target_model))
        if method is not None
        else None
    )
    return cfg, description, binding, source_factory


def main(argv=None):
    parser, args, trailing, flags, method, method_options = parse_parameters(sys.argv[1:] if argv is None else argv)
    if args.operation == "score":
        if args.run_dir is None or method is None or trailing:
            parser.error("score requires a registered application method and --run-dir")
        print(json.dumps(score_round(args, method), allow_nan=False))
        return
    if trailing and trailing[0] == "--":
        trailing = trailing[1:]
    try:
        if method is not None:
            method.validate_options(args)
    except ValueError as error:
        parser.error(str(error))
    from mjlab_microduck.checkpoints import consume_init_flag

    trailing = consume_init_flag(trailing)
    requested = requested_values(args, flags, method_options)
    randomization_fields = task_randomization(args.task)
    run_arguments = []
    if args.resolved_seed is not None:
        if args.operation != "run" or args.seed is not None or args.described_input_sha256 is None:
            parser.error("a resolved seed belongs to a run with its original describe result")
        args.seed = args.resolved_seed
    elif randomization_fields and args.seed is None and args.client == "cli":
        if args.described_input_sha256 is not None:
            parser.error("pass the effective --seed returned by describe")
        args.seed = secrets.randbelow(SEED_MAX) + 1
        run_arguments = ["--resolved-seed", str(args.seed)]
    if trailing:
        requested["upstream_options"] = trailing

    def configure(joints, model):
        return load_configuration(args, trailing, method, joints, model)

    if args.operation == "describe":
        if not isinstance(args.joint_order, list) or not args.joint_order:
            parser.error("describe requires --joint-order")
        with redirect_stdout(sys.stderr):
            cfg, result, binding, _ = configure(args.joint_order, args.target_model or "xl330")
            parameters = resolved_parameters(args, cfg, binding, randomization_fields)
            recordings = getattr(binding, "recording_models", {})
            result = {
                **result,
                "training_inputs_sha256": training_inputs_sha256(binding, parameters),
                "training_parameters": {"requested": requested, "effective": parameters},
                "run_arguments": run_arguments,
                "run_metadata": method.run_metadata(args, cfg, binding) if method is not None else None,
                "training_sources": {
                    "targetModelKind": args.target_model or "xl330",
                    "recordings": [{"id": key, "modelKinds": models} for key, models in sorted(recordings.items())],
                },
            }
        print(json.dumps(result, allow_nan=False))
        return
    if args.profile is None or args.run_dir is None:
        parser.error("run requires --profile and --run-dir")
    from training.rounds import record_execution

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    tracking = record_execution(run_dir, args.task, requested) if args.operation == "run" else nullcontext()
    with tracking as result:
        execute(args, parser, configure, run_dir, randomization_fields, result)
    if args.operation == "run" and method is not None:
        score_round(args, method)


def resolved_parameters(args, cfg, binding, randomization_fields):
    enabled = cfg.agent.seed > 0 if randomization_fields else args.domain_randomization != "off"
    if (
        randomization_fields
        and args.domain_randomization is not None
        and enabled != (args.domain_randomization == "on")
    ):
        raise ValueError("Domain randomization follows --seed: 0 disables it and a positive seed enables it")
    parameters = effective_values(cfg, enabled)
    parameters["report_env_origins"] = args.report_env_origins == "on"
    parameters["live_preview"] = args.live_preview == "on"
    if randomization_fields:
        parameters["randomization"] = {
            "algorithm": randomization.ALGORITHM,
            "parameters": randomization_fields if enabled else (),
        }
    if binding is not None:
        parameters.update(binding.effective_parameters())
    return parameters


def training_inputs_sha256(binding, parameters):
    inputs = {"parameters": parameters, "method": binding.describe_inputs() if binding is not None else None}
    document = json.dumps(inputs, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(document.encode("utf-8")).hexdigest()


def install_preview(args, cfg, profile):
    if args.operation == "run" and args.live_preview != "on":
        return
    run_id = os.environ.get("MICRODUCK_TRAINING_RUN_ID")
    if run_id and args.preview_bodies:
        from training_preview import install_training_preview

        install_training_preview(cfg.env, profile, run_id, args.preview_bodies)


def execute(args, parser, configure, run_dir, randomization_fields, result):
    from training.body import load_profile

    profile = load_profile(args.profile)
    if args.target_model is not None and profile.model_kind != args.target_model:
        raise ValueError("Selected target model differs from the resolved training profile")
    cfg, _, binding, source_factory = configure(profile.execution["joint_order"], profile.model_kind)
    parameters = resolved_parameters(args, cfg, binding, randomization_fields)
    domain_randomization = parameters["domain_randomization"]
    if (
        args.described_input_sha256 is not None
        and training_inputs_sha256(binding, parameters) != args.described_input_sha256
    ):
        raise ValueError("Training inputs changed between describe and run")
    if result is not None:
        result["effective"].update(parameters, gpu_ids=cfg.gpu_ids)
        if cfg.gpu_ids and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "MJLab requires a CUDA-enabled PyTorch environment for this run. "
                    "Check the NVIDIA driver and launch Microduck with the CUDA environment."
                )
        result["stage"] = "install_profile"
    install_profile(
        args.task,
        cfg,
        profile,
        run_dir,
        domain_randomization=domain_randomization and not randomization_fields,
        source_spec_factory=source_factory,
    )
    if randomization_fields:
        randomization.install(cfg.env, run_dir, cfg.agent.seed, randomization_fields)
    if args.operation == "evaluate-teacher":
        if args.teacher_spec is None or cfg.env.scene.num_envs != 1 or domain_randomization:
            parser.error("teacher evaluation requires a teacher spec, one environment and domain randomization off")
        if not 1 <= args.evaluation_steps <= 5000 or not 0 <= args.evaluation_seed <= 2**31 - 1:
            parser.error("invalid teacher evaluation steps or seed")
        from teacher_evaluation import evaluate

        install_preview(args, cfg, profile)
        evaluate(cfg, profile, args.teacher_spec, run_dir, args.evaluation_steps, args.evaluation_seed)
        return
    from training.rounds import install as install_round
    from training.scene import install_origin_report, launch_training

    result["stage"] = "bind_inputs"
    reference = binding.round_reference(cfg, profile, run_dir) if binding is not None else None
    checkpoint_updates = getattr(binding, "checkpoint_updates", None)
    export_metadata = getattr(binding, "onnx_metadata", None)
    onnx_metadata = export_metadata() if export_metadata is not None else None
    if checkpoint_updates is not None:
        result["checkpoint_updates"] = list(checkpoint_updates)
    result["stage"] = "verify_round"
    with install_round(
        args.task,
        cfg,
        profile,
        run_dir,
        args.initialization,
        domain_randomization=domain_randomization,
        reference=reference,
        learn_hook=getattr(binding, "learn", None),
        result=result,
        checkpoint_updates=checkpoint_updates,
        onnx_metadata=onnx_metadata,
    ):
        install = getattr(binding, "install", None)
        if install is not None:
            install(cfg, profile, run_dir)
        result["effective"].update(effective_values(cfg, domain_randomization))
        install_preview(args, cfg, profile)
        if parameters["report_env_origins"]:
            install_origin_report(cfg.env, run_dir)
        cwd = Path.cwd()
        try:
            os.chdir(run_dir)
            result["stage"] = "launch"
            launch_training(args.task, cfg)
        finally:
            os.chdir(cwd)
    if parameters["report_env_origins"]:
        result["environment_origins"] = sorted(path.name for path in run_dir.glob("environment-origins*.json"))
    if not (run_dir / "reviews" / "stopped.json").is_file():
        result["stage"] = "export"
        final_onnx = getattr(binding, "final_onnx", None)
        write_artifact(
            run_dir,
            profile,
            domain_randomization=domain_randomization,
            model_path=final_onnx(run_dir) if final_onnx is not None else None,
            onnx_metadata=onnx_metadata,
        )
        result["stage"] = "complete"
