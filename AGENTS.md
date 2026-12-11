> Agents keep temporary, project-related files (scratch scripts, logs, notes) in `target/.agentic/`.
> Record only traps that are easy to fall into, not module layout. File format changes get no compatibility code.

# Project conventions

- `vendor/` is official code pinned to a release: never edit it or run `git subtree pull`. Use it directly, and port only what cannot be used as is.
- `crates/` holds only product-agnostic foundation APIs. Product logic (virtual machines, robots, storage, UI flows) belongs to the app.
- Static assets used by the desktop UI belong in `apps/desktop/assets`; do not add UI static assets under `apps/desktop/src/assets`.
- Put a crate's boundary with other crates in a comment right under its Cargo `description` and in its README.
- In TypeScript, derive types from existing types and function return values; do not hand-write duplicate state or result types when inference can provide them.
- During development, run `pnpm generate` when a Tauri IPC command is added, renamed, removed, or its arguments, return type, or shared Rust types change. Also run it when the generated types are missing after checkout. `pnpm release` runs it automatically.
- In Vue, bind event resources to the current scope: register them in setup/composables and clean them with `onScopeDispose` directly or through VueUse; never register them during rendering or ref callbacks.

# Training

- Register each task and its MJLab defaults in the method's Python `task.py`, then add it to `training/tasks.py`. Declare options through `training/parameters.py` so the desktop and CLI use the same defaults and ranges. For desktop tasks, declare the task label and input component in `task.py`. Resolve the training environment from the selected simulator and project recordings in the training method. Keep source and target models in the run evidence.
- Keep the shared order of configuration, parameter resolution, training and scoring in `training/pipeline.py`. A method's `run.py` validates options, binds its inputs and provides its scorer. Keep reward logic, references and acceptance criteria with the method.
- Pass source IDs or script paths through the desktop and CLI. Keep recording queries and native projection in `training/sources.py` and its desktop backend. Local Eureka providers implement `provide(context)`, live outside the source tree and select their own recordings, training groups and preview cases.
- Archive the resolved inputs, checkpoints and score evidence in the round directory under `training/runs/`. Keep the latest optional `training-sources.json` summary in the experiment directory. Verify task discovery and parameter defaults, then exercise `describe`, `run` and `score` through the common entry point with a small fixture.

# Commit rules

- Explain _why_; the diff already shows what changed.
- Keep the title short and imperative, using stable, searchable domain, module, or behavior keywords without implementation details.
- The body is optional; when needed, mention only user-visible behavior, important constraints, or compatibility information. Leave function names, file names, and config keys to the diff unless they are important search terms.
