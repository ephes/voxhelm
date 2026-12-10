"""Send dictation clips to a running Voxhelm sync endpoint and record text and latency.

usage: dictation_endpoint_bench.py MANIFEST AUDIO_DIR OUTPUT MODEL
       [--url URL] [--language-from-manifest]

MANIFEST is a JSON list of clips with at least ``id`` and ``file`` (and ``lang`` for
``--language-from-manifest``). The bearer token comes from ``VOXHELM_BENCH_TOKEN``;
it is never printed. OUTPUT is a JSON object ``{id: {"text", "seconds", "backend",
"model", "replacements"}}``, the shape the ASR research's ``score.py`` reads.
Latency is the client-side wall time of one request (upload, decode, inference,
post-processing), measured after one warm-up request.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("audio_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("model")
    parser.add_argument("--url", default="http://127.0.0.1:8787/v1/audio/transcriptions")
    parser.add_argument("--language-from-manifest", action="store_true")
    args = parser.parse_args()
    token = os.environ.get("VOXHELM_BENCH_TOKEN", "")
    if not token:
        parser.error("VOXHELM_BENCH_TOKEN is not set")
    clips = json.loads(args.manifest.read_text(encoding="utf-8"))

    def send(client: httpx.Client, clip: dict[str, object]) -> tuple[httpx.Response, float]:
        data = {"model": args.model, "response_format": "json"}
        if args.language_from_manifest:
            data["language"] = str(clip["lang"])
        path = args.audio_dir / str(clip["file"])
        started = time.monotonic()
        with path.open("rb") as stream:
            response = client.post(
                args.url,
                headers={"Authorization": f"Bearer {token}"},
                data=data,
                files={"file": (path.name, stream, "audio/wav")},
            )
        return response, time.monotonic() - started

    results: dict[str, dict[str, object]] = {}
    with httpx.Client(timeout=300) as client:
        send(client, clips[0])  # warm-up: a cold model load is not dictation latency
        for clip in clips:
            response, seconds = send(client, clip)
            if response.status_code != 200:
                print(f"{clip['id']}: HTTP {response.status_code}", file=sys.stderr)
                return 1
            results[str(clip["id"])] = {
                "text": response.json()["text"],
                "seconds": round(seconds, 3),
                "backend": response.headers.get("X-Voxhelm-Backend", ""),
                "model": response.headers.get("X-Voxhelm-Model", ""),
                "replacements": response.headers.get("X-Voxhelm-Replacements", ""),
            }
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    latencies = sorted(float(str(entry["seconds"])) for entry in results.values())
    backends = sorted({str(entry["backend"]) for entry in results.values()})
    print(
        f"{args.output.stem}: clips={len(latencies)} "
        f"mean_s={sum(latencies) / len(latencies):.3f} "
        f"p90_s={latencies[int(0.9 * len(latencies))]:.3f} backends={','.join(backends)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
