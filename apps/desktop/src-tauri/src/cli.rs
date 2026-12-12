//! Command-line entry points for training and preview without opening the desktop window.

use std::{
    ffi::OsString,
    fs::File,
    path::{Path, PathBuf},
};

use clap::{Args, Parser, Subcommand};
use serde::de::DeserializeOwned;

use crate::{
    training::{preview, process},
    types::{Initialization, InitializationMode, TrainingPreviewInput, TrainingStartInput},
};

#[derive(Parser)]
#[command(
    name = "",
    no_binary_name = true,
    about = "Query training tasks, train policies and preview saved checkpoints",
    after_help = "See tasks --help, train --help and preview --help for command options."
)]
struct Cli {
    /// Directory containing machines.toml. On Windows, defaults to the desktop app's config directory.
    #[arg(long, global = true)]
    config_dir: Option<PathBuf>,
    /// Separate archive root for training and preview. Omit it to use the desktop application's data directory.
    #[arg(long, global = true)]
    output_dir: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List registered MJLab tasks or show the registered defaults for one task.
    Tasks {
        #[arg(long)]
        task: Option<String>,
    },
    /// Train an application task on a configured virtual machine.
    Train(TrainArgs),
    /// Serve native recording data to a Python training provider.
    #[command(hide = true)]
    TrainingData,
    /// Replay a saved training checkpoint on a virtual machine.
    ///
    /// Runs without opening the desktop window. Prints a JSON report with
    /// displacement, minimum height, maximum tilt, and upright fraction. Saves
    /// the report, diagnostics and control samples in logs/preview-<id>.jsonl.
    #[command(
        after_help = "Example\n  preview --machine MACHINE_ID --run-id RUN_ID --checkpoint CHECKPOINT_ID"
    )]
    Preview {
        /// Virtual machine ID from machines.toml.
        #[arg(long)]
        machine: String,
        /// Run ID of the training round that owns the checkpoint.
        #[arg(long)]
        run_id: String,
        /// ID of the saved checkpoint within the training round.
        #[arg(long)]
        checkpoint: String,
        #[arg(
            long,
            help = format!("Number of control steps, from 1 to {}. Defaults to {}.", preview::MAX_STEPS, preview::DEFAULT_STEPS),
            value_parser = clap::value_parser!(u32).range(1..=i64::from(preview::MAX_STEPS))
        )]
        steps: Option<u32>,
        /// JSON containing a projected recorded initial state and the training task description.
        #[arg(long)]
        recorded_start: Option<PathBuf>,
        /// Initial pose ID registered in the round's combined data source.
        #[arg(long, conflicts_with = "recorded_start")]
        start_id: Option<String>,
        /// Replay a JSON array of 14-channel actions from a recorded start.
        #[arg(long)]
        actions: Option<PathBuf>,
        /// Replay a recorded start into a cached walking policy using a JSON switch plan.
        #[arg(long, requires = "start_id", conflicts_with = "actions")]
        startup_walk: Option<PathBuf>,
    },
}

#[derive(Args)]
struct TrainArgs {
    /// Virtual machine ID from machines.toml.
    #[arg(long)]
    machine: String,
    /// Registered Python training task ID.
    #[arg(long)]
    task: String,
    #[arg(long)]
    experiment_id: Option<String>,
    #[arg(long, requires = "checkpoint")]
    parent_run_id: Option<String>,
    #[arg(long, requires = "parent_run_id")]
    checkpoint: Option<String>,
    /// How to inherit the parent checkpoint. Defaults to resume when a parent is supplied.
    #[arg(long, requires = "parent_run_id", value_parser = ["resume", "adapt"])]
    mode: Option<String>,
    #[arg(long, requires = "mode")]
    reset_normalization: bool,
    /// Python training options after `--`. Use `tasks --task TASK` to list them.
    #[arg(last = true)]
    task_args: Vec<String>,
}

impl TrainArgs {
    fn into_request(self) -> Result<TrainingStartInput, String> {
        let mode = if self.mode.as_deref() == Some("adapt") {
            InitializationMode::Adapt
        } else {
            InitializationMode::Resume
        };
        if self.reset_normalization && mode != InitializationMode::Adapt {
            return Err("--reset-normalization requires --mode adapt".into());
        }
        let initialization =
            self.parent_run_id
                .zip(self.checkpoint)
                .map(|(parent_run_id, checkpoint)| Initialization {
                    mode,
                    parent_run_id,
                    checkpoint,
                    reset_normalization: self.reset_normalization,
                });
        let args = microduck_training::launch::task_arguments(&self.task, self.task_args);
        Ok(TrainingStartInput {
            initialization,
            replace_existing_experiment: false,
            program: "uv".into(),
            args,
            virtual_machine_id: self.machine,
            policy_id: None,
            experiment_id: self.experiment_id,
            recipe: self.task,
            teacher_motion_provenance: String::new(),
            dataset_path: None,
        })
    }
}

pub(crate) fn run(args: &[OsString]) -> i32 {
    #[cfg(windows)]
    attach_console();
    let result = match args.first().and_then(|arg| arg.to_str()) {
        Some("--training-run" | "--training-preview") => run_json(args),
        _ => match Cli::try_parse_from(args) {
            Ok(cli) => run_flags(cli),
            Err(error) => {
                let _ = error.print();
                return error.exit_code();
            }
        },
    };
    match result {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("{error}");
            1
        }
    }
}

fn run_flags(cli: Cli) -> Result<(), String> {
    let config = cli
        .config_dir
        .or_else(default_config_directory)
        .ok_or("pass --config-dir with the directory containing machines.toml")?;
    match cli.command {
        Command::TrainingData => crate::training::source_api::run(&config),
        Command::Tasks { task } => {
            let project = microduck_training::bundle::project()?;
            let output = match task {
                Some(task_id) => serde_json::to_string(
                    &microduck_training::launch::task_configuration(&project, Some(&config), &task_id)?,
                ),
                None => serde_json::to_string(
                    &microduck_training::launch::registered_tasks(&project, Some(&config))?,
                ),
            }.map_err(|error| error.to_string())?;
            println!("{output}");
            Ok(())
        }
        Command::Train(args) => {
            let output = absolute_output(cli.output_dir)?;
            process::run_cli(&config, output.as_deref(), args.into_request()?)
        }
        Command::Preview {
            machine,
            run_id,
            checkpoint,
            steps,
            recorded_start,
            start_id,
            actions,
            startup_walk,
        } => {
            let output = absolute_output(cli.output_dir)?;
            preview::run_cli_with_start(
                &config,
                output.as_deref(),
                &TrainingPreviewInput {
                    run_id,
                    checkpoint_id: checkpoint,
                    virtual_machine_id: machine,
                    steps,
                    start_id,
                },
                recorded_start,
                actions,
                startup_walk,
            )
        }
    }
}

#[derive(Parser)]
#[command(no_binary_name = true)]
struct JsonArgs {
    config: PathBuf,
    request: PathBuf,
    #[arg(long)]
    output_dir: Option<PathBuf>,
}

fn run_json(args: &[OsString]) -> Result<(), String> {
    let JsonArgs { config, request, output_dir } =
        JsonArgs::try_parse_from(&args[1..]).map_err(|error| error.to_string())?;
    let output = absolute_output(output_dir)?;
    if args[0] == "--training-run" {
        let input: TrainingStartInput = read_request(&request)?;
        process::run_cli(&config, output.as_deref(), input)
    } else {
        let input: TrainingPreviewInput = read_request(&request)?;
        preview::run_cli(&config, output.as_deref(), &input)
    }
}

fn absolute_output(output: Option<PathBuf>) -> Result<Option<PathBuf>, String> {
    output.map(std::path::absolute).transpose().map_err(|error| error.to_string())
}

fn read_request<T: DeserializeOwned>(path: &Path) -> Result<T, String> {
    let file = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    serde_json::from_reader(file).map_err(|error| format!("{}: {error}", path.display()))
}

fn default_config_directory() -> Option<PathBuf> {
    #[cfg(windows)]
    return std::env::var_os("APPDATA")
        .map(|path| PathBuf::from(path).join("microduck-vision/config"));
    #[cfg(not(windows))]
    None
}

#[cfg(windows)]
fn attach_console() {
    use windows_sys::Win32::System::Console::{
        ATTACH_PARENT_PROCESS, AttachConsole, GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE,
    };

    // SAFETY: These calls use documented handle selectors and the parent-process sentinel.
    // Preserve inherited stdout and stderr when a caller captures the JSON stream.
    unsafe {
        if GetStdHandle(STD_OUTPUT_HANDLE).is_null() && GetStdHandle(STD_ERROR_HANDLE).is_null() {
            AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn train_passes_task_arguments_to_python_verbatim() {
        let cli = Cli::try_parse_from([
            "train", "--machine", "test-machine", "--task", "test-task",
            "--output-dir", "scratch results", "--",
            "--seed=0", "--iterations", "bad value", "--eureka-source", "training/my source.py",
        ])
        .unwrap();
        assert_eq!(cli.output_dir.as_deref(), Some(Path::new("scratch results")));
        let Command::Train(train) = cli.command else {
            panic!("expected train")
        };
        assert_eq!(train.into_request().unwrap().args, [
            "run", "train", "test-task", "--seed=0", "--iterations", "bad value",
            "--eureka-source", "training/my source.py",
        ]);
    }

    #[test]
    fn training_does_not_select_an_output_override_by_default() {
        let cli = Cli::try_parse_from(["train", "--machine", "test-machine", "--task", "test-task"])
            .unwrap();
        assert_eq!(absolute_output(cli.output_dir).unwrap(), None);
    }
}
