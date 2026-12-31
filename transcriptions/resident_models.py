"""MLX models kept loaded in this process for calls that cannot wait for a load."""

from __future__ import annotations

import logging
import traceback
from collections.abc import Callable
from pathlib import Path
from stat import S_ISREG
from time import monotonic
from typing import Any

from transcriptions.mlx_memory import limit_mlx_cache
from transcriptions.native_output import file_generation
from transcriptions.types import BackendUnavailableError

_LOGGER = logging.getLogger(__name__)

type ModelGeneration = tuple[Path, tuple[tuple[int, ...], ...]]


class ResidentModels:
    """Loaded models by configured directory, reloaded when the installed files change.

    Not locked: the owner calls ``get`` and ``clear`` under the lock its inference holds.
    """

    def __init__(self, label: str, files: tuple[str, ...]) -> None:
        self.label = label
        self.files = files
        self._loaded: dict[Path, tuple[ModelGeneration, Any]] = {}

    def __len__(self) -> int:
        return len(self._loaded)

    def clear(self) -> None:
        self._loaded.clear()

    def installed_generation(self, configured: Path) -> ModelGeneration:
        directory = configured.resolve()
        try:
            files = [(directory / name).stat() for name in self.files]
        except OSError as exc:
            raise BackendUnavailableError(f"{self.label} model files are unavailable.") from exc
        if not all(S_ISREG(metadata.st_mode) for metadata in files):
            raise BackendUnavailableError(f"{self.label} model files must be regular files.")
        return directory, tuple(map(file_generation, files))

    def get(self, configured: Path, load: Callable[[Path], Any]) -> Any:
        generation = self.installed_generation(configured)
        resident = self._loaded.get(configured)
        if resident is not None and resident[0] == generation:
            return resident[1]
        # Free the outdated model before the next one takes its memory.
        del resident
        self._loaded.pop(configured, None)
        limit_mlx_cache()
        started = monotonic()
        model = load(generation[0])
        if self.installed_generation(configured) != generation:
            raise BackendUnavailableError(f"{self.label} model changed while loading.")
        self._loaded[configured] = (generation, model)
        _LOGGER.info("%s model loaded seconds=%.1f", self.label.lower(), monotonic() - started)
        return model


def clear_exception_frames(exc: BaseException) -> None:
    """Drop the locals of the frames in ``exc``'s traceback and its chain."""
    seen: set[int] = set()
    pending: list[BaseException | None] = [exc]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        pending.extend((current.__cause__, current.__context__))
