"""A bound on the memory MLX keeps for reuse in this process."""

from __future__ import annotations

# MLX keeps freed buffers for reuse and by default lets them grow to nearly the
# whole memory (121 GB on a 128 GB Mac). Each decode window of a long recording
# leaves buffers of other sizes, so the cache grows with the recording. The
# models' own arrays are in use, not cached, and do not count against this.
MLX_CACHE_LIMIT_BYTES = 1024**3


def limit_mlx_cache() -> None:
    """Cap MLX's buffer cache; call before a model loads. Holds for the whole process."""
    import mlx.core as mx

    mx.set_cache_limit(MLX_CACHE_LIMIT_BYTES)
