"""Reads Wyoming events with limits the client cannot exceed."""

from __future__ import annotations

import asyncio
import json

from wyoming.asr import Transcribe
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.tts import Synthesize

EVENT_READ_TIMEOUT_SECONDS = 30


class WyomingEventRejected(Exception):
    """A client event was refused before its body was read."""

    def __init__(self, code: str, text: str) -> None:
        super().__init__(text)
        self.code = code
        self.text = text


def _declared_length(header: dict, key: str, limit: int) -> int:
    value = header.get(key)
    if value is None:
        return 0
    # bool is an int subclass; JSON true/false is not a length.
    if type(value) is not int or value < 0:
        raise WyomingEventRejected("invalid_event", f"Invalid {key} in event header.")
    if value > limit:
        raise WyomingEventRejected(
            "event_too_large",
            f"Event {key} {value} exceeds the configured limit of {limit} bytes.",
        )
    return value


async def read_bounded_event(
    reader: asyncio.StreamReader,
    *,
    max_data_bytes: int,
    max_payload_bytes: int,
) -> Event | None:
    """Apply one elapsed deadline to the header and both bounded event bodies."""
    try:
        async with asyncio.timeout(EVENT_READ_TIMEOUT_SECONDS):
            return await _read_bounded_event(
                reader, max_data_bytes=max_data_bytes, max_payload_bytes=max_payload_bytes
            )
    except TimeoutError as exc:
        raise WyomingEventRejected("event_timeout", "Event read deadline exceeded.") from exc


async def _read_bounded_event(
    reader: asyncio.StreamReader,
    *,
    max_data_bytes: int,
    max_payload_bytes: int,
) -> Event | None:
    """Read one Wyoming event, refusing oversized or malformed ones before reading their body.

    Mirrors ``wyoming.event.async_read_event`` (wyoming 1.8.0), whose ``readexactly`` calls
    trust the client-declared ``data_length`` and ``payload_length``. The header line itself
    is bounded by the stream reader's limit (64 KiB by default). Returns ``None`` when the
    client disconnects, and raises ``WyomingEventRejected`` for an event that must be refused.
    """
    try:
        json_line = await reader.readline()
    except ValueError as exc:  # header line longer than the stream reader limit
        raise WyomingEventRejected(
            "event_too_large", "Event header exceeds the line length limit."
        ) from exc
    if not json_line:
        return None

    try:
        header = json.loads(json_line)
    except ValueError as exc:
        raise WyomingEventRejected("invalid_event", "Event header is not valid JSON.") from exc
    if not isinstance(header, dict) or not isinstance(header.get("type"), str):
        raise WyomingEventRejected("invalid_event", "Event header has no valid type.")
    data = header.get("data")
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise WyomingEventRejected("invalid_event", "Event data is not a JSON object.")

    data_length = _declared_length(header, "data_length", max_data_bytes)
    payload_length = _declared_length(header, "payload_length", max_payload_bytes)

    try:
        if data_length > 0:
            data_bytes = await reader.readexactly(data_length)
            try:
                extra_data = json.loads(data_bytes)
            except ValueError as exc:
                raise WyomingEventRejected(
                    "invalid_event", "Event data is not valid JSON."
                ) from exc
            if not isinstance(extra_data, dict):
                raise WyomingEventRejected("invalid_event", "Event data is not a JSON object.")
            data.update(extra_data)

        payload: bytes | None = None
        if payload_length > 0:
            payload = await reader.readexactly(payload_length)
    except asyncio.IncompleteReadError:
        # The client disconnected in the middle of an event.
        return None

    return Event(type=header["type"], data=data, payload=payload)


def validate_typed_event(event: Event) -> None:
    """Check consumed fields before library dataclass parsing or handler state changes."""
    data = event.data
    invalid = False
    if Synthesize.is_type(event.type):
        invalid = not isinstance(data.get("text"), str)
        voice = data.get("voice", {})
        if not isinstance(voice, dict):
            invalid = True
        else:
            invalid |= any(
                value is not None and not isinstance(value, str)
                for value in (voice.get(key) for key in ("name", "language", "speaker"))
            )
    elif Transcribe.is_type(event.type):
        invalid = any(
            value is not None and not isinstance(value, str)
            for value in (data.get("name"), data.get("language"))
        )
    elif AudioStart.is_type(event.type) or AudioChunk.is_type(event.type):
        invalid = any(
            type(data.get(key)) is not int or data[key] <= 0
            for key in ("rate", "width", "channels")
        )
        if not invalid:
            invalid = (
                not 8000 <= data["rate"] <= 192000
                or data["width"] not in (1, 2, 4)
                or data["channels"] not in (1, 2)
            )
    if (
        AudioStart.is_type(event.type)
        or AudioChunk.is_type(event.type)
        or AudioStop.is_type(event.type)
    ):
        timestamp = data.get("timestamp")
        invalid |= timestamp is not None and type(timestamp) is not int
    if invalid:
        raise WyomingEventRejected("invalid_event", "Invalid event fields.")
