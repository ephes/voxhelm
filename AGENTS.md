# Agent Guidelines

## Development workflow

This project uses **trunk-based development**. Do all work directly on `main`:

- Commit small, coherent changes straight to `main` and keep it releasable.
- Do **not** create feature branches unless the user explicitly asks for one.
- Pull/fast-forward `main` before starting and before pushing.

## Checks

- `just check` runs `lint` (ruff check), `format-check` (ruff format --check), `typecheck` (mypy), `check-migrations` (`makemigrations --check --dry-run` with `tests.settings`) and `test` (pytest). CI (`.github/workflows/ci.yml`, manual `workflow_dispatch` only, macOS arm64) runs the same.
- Tests marked `requires_models` skip when the Kokoro models/espeak-ng are absent.
- Deployment is not done from this repo: it runs through ops-control (e.g. `just deploy-one voxhelm macstudio`, see README).
