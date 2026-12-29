"""Fake command line tools for tests.

macOS checks every newly written executable when it first runs, which takes about 0.13 s
per file. So each fake tool is a hard link to one launcher per test session, and its
source sits next to it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_LAUNCHER = """#!{python}
import sys

with open(sys.argv[0] + ".source", encoding="utf-8") as file:
    program = compile(file.read(), sys.argv[0], "exec")
exec(program)
"""
_launcher: Path | None = None


def create_launcher(directory: Path) -> None:
    global _launcher
    _launcher = directory / "launcher"
    _launcher.write_text(_LAUNCHER.format(python=sys.executable), encoding="utf-8")
    # Read-only: a test that rewrote its tool in place would change all of them.
    _launcher.chmod(0o555)


def write_program(path: Path, source: str) -> None:
    """Make ``path`` an executable that runs the Python ``source``."""
    assert _launcher is not None, "the session fixture has not created the launcher"
    path.with_name(f"{path.name}.source").write_text(source, encoding="utf-8")
    path.unlink(missing_ok=True)
    os.link(_launcher, path)
