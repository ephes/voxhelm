# Agent Guidelines

## Development workflow

This project uses **trunk-based development**. Do all work directly on `main`:

- Commit small, coherent changes straight to `main` and keep it releasable.
- Do **not** create feature branches unless the user explicitly asks for one.
- Pull/fast-forward `main` before starting and before pushing.

## Checks

- `just check` runs `lint` (ruff check), `format-check` (ruff format --check), `typecheck` (mypy), `check-migrations` (`makemigrations --check --dry-run` with `tests.settings`) and `test` (pytest). CI (`.github/workflows/ci.yml`, manual `workflow_dispatch` only, macOS arm64) runs the same.
- Tests marked `requires_models` skip when the Kokoro models/espeak-ng are absent.
- Tests with real processes, sockets or threads must pass on a loaded machine: wait for a signal instead of a fixed pause, and let whatever has to be interrupted stay stuck far longer than any limit. `tests/real_time.py` has the helpers. Write fake command line tools with `tests/fake_programs.py`; macOS spends 0.13 s on the first run of every new executable.
- Deployment is not done from this repo: it runs through ops-control (e.g. `just deploy-one voxhelm macstudio`, see README).
