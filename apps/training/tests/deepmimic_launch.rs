#[path = "../../../.cargo/test_directory.rs"]
mod test_paths;

use microduck_training::deepmimic::TASK_ID;
use microduck_training::launch::{MjlabRun, task_arguments};
use test_paths::test_directory;

#[test]
fn python_training_receives_task_arguments_unchanged() {
    let directory = test_directory();
    let project = microduck_training::bundle::project().unwrap();
    let result = directory.join("result");
    let args = task_arguments(TASK_ID, ["--deepmimic-clip-id", "clip-fixture", "--seed=0"].map(str::to_owned));
    let run = MjlabRun::new("uv", &args, &project, &result).unwrap();
    let command = run.command("run", &directory.join("venv"), None).unwrap();
    let arguments: Vec<_> = command
        .get_args()
        .map(|value| value.to_string_lossy())
        .collect();
    assert_eq!(&arguments[..3], &["run", "--frozen", "--project"]);
    assert!(arguments.windows(2).any(|pair| pair == ["run", TASK_ID]));
    assert!(
        arguments
            .windows(2)
            .any(|pair| pair == ["--deepmimic-clip-id", "clip-fixture"])
    );
    assert!(
        arguments
            .windows(2)
            .any(|pair| pair == ["--run-dir", &result.to_string_lossy()])
    );
    assert_eq!(arguments.last().unwrap(), "--seed=0");
    assert!(
        microduck_training::bundle::modules(&project)
            .join("deepmimic/convert.py")
            .is_file()
    );
    assert_eq!(command.get_current_dir(), Some(result.as_path()));
}

#[test]
fn changed_project_lock_fails_before_launching_python() {
    let directory = test_directory().join(microduck_training::progress::new_training_run_id());
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(
        directory.join("pyproject.toml"),
        "[project]\nname='changed'\n",
    )
    .unwrap();
    std::fs::write(directory.join("uv.lock"), "version = 1\n").unwrap();
    let args = task_arguments(TASK_ID, []);
    let error = MjlabRun::new("uv", &args, &directory, &directory)
        .err()
        .unwrap();
    assert!(error.contains("锁定环境"));
}
