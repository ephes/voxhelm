"""SSRF guards for URL media fetches: redirects, resolved IPs and DNS pinning."""

from __future__ import annotations

import io
import json
import socket
import tempfile
import threading
from collections.abc import Iterator
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from jobs import media
from jobs.media import (
    MAX_URL_REDIRECTS,
    _AllowlistRedirectHandler,
    download_allowed_media,
    validate_resolved_address,
)
from tests.real_time import STUCK_SECONDS, assert_interrupted, serving
from transcriptions.errors import ApiError
from transcriptions.input_media import download_allowed_url_to_tempfile

AUDIO_BYTES = b"ID3fake-mp3-payload"


class _Handler(BaseHTTPRequestHandler):
    requests_seen: list[tuple[str, str]] = []

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        type(self).requests_seen.append((self.path, self.headers.get("Host", "")))
        port = self.server.server_address[1]  # type: ignore[index]
        if self.path == "/file.mp3":
            self.send_response(200)
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Content-Length", str(len(AUDIO_BYTES)))
            self.end_headers()
            self.wfile.write(AUDIO_BYTES)
            return
        if self.path.split("?")[0] in {"/signed.m4a", "/Gr%C3%B6%C3%9Fe%201.mp3"}:
            # What a store answers for a file whose type it does not know.
            self.send_response(200)
            self.send_header("Content-Type", "binary/octet-stream")
            self.send_header("Content-Length", str(len(AUDIO_BYTES)))
            self.end_headers()
            self.wfile.write(AUDIO_BYTES)
            return
        if self.path in {
            "/partial",
            "/partial-no-range",
            "/range-200",
            "/empty-range",
            "/empty",
            "/empty-no-length",
            "/no-content",
            "/reset-content",
            "/no-length",
        }:
            status = {
                "/partial": 206,
                "/partial-no-range": 206,
                "/no-content": 204,
                "/reset-content": 205,
            }.get(self.path, 200)
            body = (
                b""
                if self.path
                in {
                    "/empty",
                    "/empty-no-length",
                    "/no-content",
                    "/reset-content",
                }
                else AUDIO_BYTES
            )
            self.send_response(status)
            self.send_header("Content-Type", "audio/mpeg")
            if self.path in {"/partial", "/range-200", "/empty-range"}:
                self.send_header(
                    "Content-Range",
                    "" if self.path == "/empty-range" else f"bytes 0-{len(body) - 1}/10000",
                )
            if self.path not in {"/empty-no-length", "/no-length"}:
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        targets = {
            "/same-host": f"http://127.0.0.1:{port}/file.mp3",
            "/relative": "/file.mp3",
            "/metadata": "http://169.254.169.254/latest/meta-data/",
            "/foreign": "https://evil.example.net/file.mp3",
            "/downgrade": "http://media.example.com/file.mp3",
            "/other-loopback-name": f"http://localhost:{port}/file.mp3",
            "/ftp": "ftp://127.0.0.1/file.mp3",
            "/to-signed": "/signed.m4a?signature=abc",
        }
        if self.path.startswith("/loop/"):
            hop = int(self.path.rsplit("/", 1)[1])
            location = f"/loop/{hop + 1}"
        elif self.path.startswith("/chain/"):
            remaining = int(self.path.rsplit("/", 1)[1])
            location = "/file.mp3" if remaining <= 1 else f"/chain/{remaining - 1}"
        else:
            location = targets.get(self.path, "")
        if not location:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()


@pytest.fixture
def media_server() -> Iterator[str]:
    _Handler.requests_seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    with serving(server):
        yield f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture
def isolated_tempdir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


@pytest.fixture
def local_allowlist(settings: Any) -> None:
    # The local test server is a trusted plain-HTTP host on loopback.
    settings.VOXHELM_ALLOWED_URL_HOSTS = {"127.0.0.1", "media.example.com"}
    settings.VOXHELM_TRUSTED_HTTP_HOSTS = {"127.0.0.1"}
    settings.VOXHELM_PRIVATE_URL_HOSTS = set()
    settings.VOXHELM_BATCH_MAX_DOWNLOAD_BYTES = 1024
    settings.VOXHELM_MAX_URL_DOWNLOAD_BYTES = 1024
    # One try per batch download unless a test exercises the retry loop.
    settings.VOXHELM_BATCH_URL_FETCH_ATTEMPTS = 1


def _fetch_media(url: str) -> Path:
    return download_allowed_media(source_url=url).path


def _fetch_input(url: str) -> Path:
    return download_allowed_url_to_tempfile(source_url=url)


ENTRY_POINTS = [
    pytest.param(_fetch_media, id="jobs.media.download_allowed_media"),
    pytest.param(_fetch_input, id="transcriptions.download_allowed_url_to_tempfile"),
]


@pytest.mark.parametrize("status, error_class", [(503, media.TransientFetchError), (404, ApiError)])
@pytest.mark.parametrize("close_fails", [False, True])
def test_fetch_closes_http_error_response(
    local_allowlist, monkeypatch, caplog, status, error_class, close_fails
):
    url = "http://127.0.0.1/file.mp3"

    body = io.BytesIO(b"unread error body")
    error = HTTPError(url, status, "synthetic reason", Message(), body)
    close_response = error.close

    def close():
        assert body.tell() == 0
        close_response()
        if close_fails:
            raise OSError("synthetic-private-close-detail")

    monkeypatch.setattr(error, "close", close)
    monkeypatch.setattr(media, "open_allowed_url", Mock(side_effect=error))

    with pytest.raises(error_class, match=f"URL fetch failed with HTTP {status}") as excinfo:
        _fetch_media(url)

    assert type(excinfo.value) is error_class
    assert excinfo.value.__cause__ is error
    assert body.closed
    assert ("URL fetch cleanup failed: HTTP error response close." in caplog.text) == close_fails
    assert "synthetic-private-close-detail" not in caplog.text


@pytest.mark.parametrize("fetch", ENTRY_POINTS)
@pytest.mark.parametrize(
    "path",
    [
        "/partial",
        "/partial-no-range",
        "/range-200",
        "/empty-range",
        "/empty",
        "/empty-no-length",
        "/no-content",
        "/reset-content",
    ],
)
def test_incomplete_media_is_refused_before_allocating_a_file(
    fetch,
    path,
    media_server,
    local_allowlist,
    isolated_tempdir,
    monkeypatch,
    settings,
    retry_sleeps,
):
    allocations = []
    reserve = media.reserve_temp_media_path

    def track_reserve(**kwargs):
        allocations.append(kwargs)
        return reserve(**kwargs)

    monkeypatch.setattr(media, "reserve_temp_media_path", track_reserve)
    settings.VOXHELM_BATCH_URL_FETCH_ATTEMPTS = 3
    with pytest.raises(ApiError, match="complete response|empty media") as excinfo:
        fetch(f"{media_server}{path}")
    assert not isinstance(excinfo.value, media.TransientFetchError)
    assert allocations == []
    assert list(isolated_tempdir.iterdir()) == []
    assert len(_Handler.requests_seen) == 1
    assert retry_sleeps == []


@pytest.mark.parametrize("fetch", ENTRY_POINTS)
@pytest.mark.parametrize(
    ("path", "suffix"),
    [
        ("/signed.m4a?signature=abc", ".m4a"),
        ("/signed.m4a#t=30", ".m4a"),
        ("/signed.m4a?next=/video.mp4", ".m4a"),
        ("/to-signed", ".m4a"),
        # As pasted into the operator console; the server only knows the encoded path.
        ("/Größe 1.mp3", ".mp3"),
        ("/Gr%C3%B6%C3%9Fe%201.mp3", ".mp3"),
    ],
)
def test_suffix_comes_from_the_url_path_and_odd_characters_are_encoded(
    fetch, path, suffix, media_server, local_allowlist, isolated_tempdir
):
    result = fetch(f" {media_server}{path}")
    assert result.suffix == suffix
    assert result.read_bytes() == AUDIO_BYTES


@pytest.mark.parametrize("fetch", ENTRY_POINTS)
@pytest.mark.parametrize("path", ["/file.mp3", "/no-length"])
def test_complete_nonempty_media_is_accepted(
    fetch,
    path,
    media_server,
    local_allowlist,
    isolated_tempdir,
):
    result = fetch(f"{media_server}{path}")
    try:
        assert result.read_bytes() == AUDIO_BYTES
    finally:
        result.unlink(missing_ok=True)


@pytest.mark.django_db
@pytest.mark.parametrize("entry_point", ["sync", "batch"])
@pytest.mark.parametrize("path", ["/partial", "/range-200", "/empty"])
def test_incomplete_media_never_reaches_inference(
    entry_point,
    path,
    client,
    media_server,
    local_allowlist,
    isolated_tempdir,
    monkeypatch,
    settings,
):
    calls = []

    def forbidden_inference(*args, **kwargs):
        calls.append(True)
        raise AssertionError("Incomplete media reached inference")

    monkeypatch.setattr("transcriptions.views.transcribe_audio", forbidden_inference)
    monkeypatch.setattr("jobs.local_execution.transcribe_audio", forbidden_inference)
    url = f"{media_server}{path}"
    payload: dict[str, Any]
    if entry_point == "sync":
        endpoint = "/v1/audio/transcriptions"
        payload = {"url": url, "model": "whisper-1"}
    else:
        settings.TASKS = {
            "default": {"BACKEND": "django_tasks.backends.immediate.ImmediateBackend"}
        }
        endpoint = "/v1/jobs"
        payload = {
            "job_type": "transcribe",
            "backend": "auto",
            "model": "auto",
            "input": {"kind": "url", "url": url},
            "output": {"formats": ["text"]},
        }
    response = client.post(
        endpoint,
        data=json.dumps(payload),
        content_type="application/json",
        HTTP_AUTHORIZATION="Bearer test-token",
    )
    if entry_point == "sync":
        assert response.status_code == 400
    else:
        assert response.status_code == 201
        assert response.json()["state"] == "failed"
    assert "complete response" in response.json()["error"]["message"] or (
        "empty media" in response.json()["error"]["message"]
    )
    assert calls == []
    assert list(isolated_tempdir.iterdir()) == []


@pytest.mark.parametrize("fetch", ENTRY_POINTS)
@pytest.mark.parametrize("failure", ["read", "api", "cancel"])
def test_temp_removal_failure_preserves_fetch_error(
    fetch, failure, local_allowlist, isolated_tempdir, monkeypatch, caplog
):
    url = "http://127.0.0.1/file.mp3"
    primary = {
        "read": OSError("primary read failure"),
        "api": ApiError("primary input failure", status=413),
        "cancel": KeyboardInterrupt("primary cancellation"),
    }[failure]
    expected_class = media.TransientFetchError if failure == "read" else type(primary)
    unlink_attempts = []

    class Response(io.BytesIO):
        status = 200
        headers = Message()
        headers["Content-Type"] = "audio/mpeg"

        def geturl(self):
            return url

        def read1(self, size=-1):
            if self.tell():
                raise primary
            return super().read1(size)

    def fail_unlink(path, *, missing_ok=False):
        assert missing_ok
        assert path.parent == isolated_tempdir
        assert path.read_bytes() == AUDIO_BYTES
        unlink_attempts.append(path)
        raise PermissionError("synthetic-private-unlink-detail")

    monkeypatch.setattr(media, "open_allowed_url", lambda *a, **kw: Response(AUDIO_BYTES))
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail_unlink)
        with pytest.raises(expected_class) as excinfo:
            fetch(url)

    assert type(excinfo.value) is expected_class
    if failure == "read":
        assert excinfo.value.__cause__ is primary
    else:
        assert excinfo.value is primary
    assert len(unlink_attempts) == 1
    assert list(isolated_tempdir.iterdir()) == unlink_attempts
    assert caplog.messages == ["URL fetch cleanup failed: temporary media removal."]


@pytest.mark.parametrize("fetch", ENTRY_POINTS)
@pytest.mark.parametrize("failure", ["api", "read", "cancel", None])
@pytest.mark.parametrize("nested", [False, True])
def test_cleanup_attempts_all_closes_and_restores_the_callers_deadline(
    fetch,
    failure,
    nested,
    local_allowlist,
    isolated_tempdir,
    monkeypatch,
    caplog,
    settings,
    retry_sleeps,
):
    if failure is None:
        settings.VOXHELM_BATCH_URL_FETCH_ATTEMPTS = 3
    original_deadline = media._FetchDeadline
    previous = original_deadline(30) if nested else None
    marker = media._FETCH_DEADLINE.set(previous)
    duplicates = [Mock(spec=socket.socket) for _ in range(3)]
    duplicates[0].close.side_effect = OSError("synthetic-private-close-detail")
    duplicates[1].close.side_effect = OSError("synthetic-private-second-detail")
    deadlines = []
    primary = {
        "api": ApiError("primary input failure"),
        "read": OSError("primary read failure"),
        "cancel": KeyboardInterrupt("primary cancellation"),
        None: None,
    }[failure]

    def make_deadline(seconds):
        deadline = original_deadline(seconds)
        deadline.sockets.extend(duplicates)
        deadlines.append(deadline)
        return deadline

    class Response(io.BytesIO):
        status = 200
        headers = Message()
        headers["Content-Type"] = "audio/mpeg"

        def geturl(self):
            return "http://127.0.0.1/file.mp3"

        def read1(self, size=-1):
            if primary is not None and self.tell():
                # A leaked deadline would poison the next resolve in this context.
                deadlines[-1].ends_at = 0
                raise primary
            return super().read1(size)

    monkeypatch.setattr(media, "_FetchDeadline", make_deadline)
    monkeypatch.setattr(media, "open_allowed_url", lambda *a, **kw: Response(AUDIO_BYTES))
    try:
        expected_error = KeyboardInterrupt if failure == "cancel" else ApiError
        try:
            raise LookupError("An unrelated error handled by the caller")
        except LookupError:
            with pytest.raises(expected_error) as excinfo:
                fetch("http://127.0.0.1/file.mp3")
        if failure in {"api", "cancel"}:
            assert excinfo.value is primary
        elif failure == "read":
            assert isinstance(excinfo.value, media.TransientFetchError)
            assert excinfo.value.__cause__ is primary
        else:
            assert isinstance(excinfo.value, ApiError)
            assert excinfo.value.message == "URL fetch cleanup failed."
            assert excinfo.value.status == 500
            assert not isinstance(excinfo.value, media.TransientFetchError)
        for duplicate in duplicates:
            duplicate.close.assert_called_once_with()
        assert media._FETCH_DEADLINE.get() is previous
        assert deadlines[0].timer.finished.is_set()
        assert list(isolated_tempdir.iterdir()) == []
        assert "synthetic-private" not in caplog.text
        assert "URL fetch cleanup failed: socket close." in caplog.text
        assert retry_sleeps == []

        # Exercise the resolver and a complete follow-up fetch in the same context.
        primary = None
        monkeypatch.setattr(media, "_FetchDeadline", original_deadline)
        monkeypatch.setattr(media, "resolve_host_addresses", lambda *a: [])
        assert media._resolve_with_deadline("synthetic.example", 80) == []
        result = fetch("http://127.0.0.1/file.mp3")
        assert result.read_bytes() == AUDIO_BYTES
        result.unlink()
        assert media._FETCH_DEADLINE.get() is previous
    finally:
        media._FETCH_DEADLINE.reset(marker)


@pytest.mark.parametrize("fetch", ENTRY_POINTS)
@pytest.mark.parametrize("path", ["/same-host", "/relative", "/chain/3"])
def test_redirect_within_allowlist_is_followed(
    fetch, path, media_server, local_allowlist, isolated_tempdir
):
    result = fetch(f"{media_server}{path}")
    try:
        assert result.read_bytes() == AUDIO_BYTES
        assert result.suffix == ".mp3"
    finally:
        result.unlink(missing_ok=True)


@pytest.mark.parametrize("fetch", ENTRY_POINTS)
@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("/metadata", "allowlist"),
        ("/foreign", "allowlist"),
        ("/other-loopback-name", "allowlist"),
        ("/downgrade", "Plain HTTP"),
    ],
)
def test_redirect_outside_allowlist_is_rejected(
    fetch, path, message, media_server, local_allowlist, isolated_tempdir
):
    with pytest.raises(ApiError) as excinfo:
        fetch(f"{media_server}{path}")
    assert "redirect rejected" in excinfo.value.message
    assert message in excinfo.value.message
    assert [seen for seen, _host in _Handler.requests_seen] == [path]
    assert list(isolated_tempdir.iterdir()) == []


@pytest.mark.parametrize("fetch", ENTRY_POINTS)
def test_redirect_to_non_http_scheme_is_rejected(
    fetch, media_server, local_allowlist, isolated_tempdir
):
    with pytest.raises(ApiError):
        fetch(f"{media_server}/ftp")
    assert list(isolated_tempdir.iterdir()) == []


@pytest.mark.parametrize("fetch", ENTRY_POINTS)
def test_redirect_hops_are_capped(fetch, media_server, local_allowlist, isolated_tempdir):
    with pytest.raises(ApiError) as excinfo:
        fetch(f"{media_server}/loop/0")
    assert f"exceeded {MAX_URL_REDIRECTS} redirects" in excinfo.value.message
    assert len(_Handler.requests_seen) == MAX_URL_REDIRECTS + 1
    assert list(isolated_tempdir.iterdir()) == []


def test_redirect_chain_at_cap_succeeds(media_server, local_allowlist, isolated_tempdir):
    result = _fetch_media(f"{media_server}/chain/{MAX_URL_REDIRECTS}")
    try:
        assert result.read_bytes() == AUDIO_BYTES
    finally:
        result.unlink(missing_ok=True)


@pytest.mark.parametrize("fetch", ENTRY_POINTS)
def test_size_limit_after_redirect_leaves_no_temp_file(
    fetch, media_server, local_allowlist, isolated_tempdir, settings
):
    settings.VOXHELM_BATCH_MAX_DOWNLOAD_BYTES = 4
    settings.VOXHELM_MAX_URL_DOWNLOAD_BYTES = 4
    with pytest.raises(ApiError) as excinfo:
        fetch(f"{media_server}/same-host")
    assert "download limit" in excinfo.value.message
    assert list(isolated_tempdir.iterdir()) == []


def test_https_to_http_redirect_is_rejected_by_handler(settings):
    settings.VOXHELM_ALLOWED_URL_HOSTS = {"media.example.com"}
    settings.VOXHELM_TRUSTED_HTTP_HOSTS = set()

    class _Fp:
        closed = False

        def close(self) -> None:
            self.closed = True

    fp = _Fp()
    with pytest.raises(ApiError) as excinfo:
        _AllowlistRedirectHandler().redirect_request(
            Request("https://media.example.com/a.mp3"),
            fp,
            302,
            "Found",
            {},
            "http://media.example.com/a.mp3",
        )
    assert "Plain HTTP" in excinfo.value.message
    assert fp.closed


@pytest.mark.parametrize(
    "address",
    [
        "169.254.169.254",
        "fd00:ec2::254",
        "100.100.100.200",
        "192.0.0.192",
        "fe80::1",
        "::ffff:169.254.169.254",
        "0.0.0.0",
        "0.1.2.3",
        "::",
        "224.0.0.1",
        "240.0.0.1",
    ],
)
def test_blocked_addresses_rejected_even_for_private_hosts(settings, address):
    settings.VOXHELM_PRIVATE_URL_HOSTS = {"media.example.com"}
    settings.VOXHELM_TRUSTED_HTTP_HOSTS = {"media.example.com"}
    with pytest.raises(ApiError, match="blocked network address"):
        validate_resolved_address("media.example.com", address)


@pytest.mark.parametrize(
    "address",
    ["10.0.0.5", "192.168.1.10", "172.16.0.1", "127.0.0.1", "::1", "100.93.155.101", "fd00::1"],
)
def test_non_public_addresses_need_private_host_opt_in(settings, address):
    settings.VOXHELM_PRIVATE_URL_HOSTS = set()
    settings.VOXHELM_TRUSTED_HTTP_HOSTS = set()
    with pytest.raises(ApiError, match="non-public network address"):
        validate_resolved_address("media.example.com", address)

    settings.VOXHELM_PRIVATE_URL_HOSTS = {"Media.Example.com"}
    validate_resolved_address("media.example.com", address)

    settings.VOXHELM_PRIVATE_URL_HOSTS = set()
    settings.VOXHELM_TRUSTED_HTTP_HOSTS = {"media.example.com"}
    validate_resolved_address("media.example.com", address)


def test_public_addresses_are_accepted(settings):
    settings.VOXHELM_PRIVATE_URL_HOSTS = set()
    settings.VOXHELM_TRUSTED_HTTP_HOSTS = set()
    validate_resolved_address("media.example.com", "65.8.102.6")
    validate_resolved_address("media.example.com", "2600:9000:208a:5c00:3:44a7:6140:21")


def _stub_dns(monkeypatch: pytest.MonkeyPatch, answers: dict[str, list[str]]) -> list[str]:
    lookups: list[str] = []

    def fake_resolve(host: str, port: int):
        lookups.append(host)
        result = []
        for address in answers[host]:
            family = socket.AF_INET6 if ":" in address else socket.AF_INET
            sockaddr = (address, port, 0, 0) if family == socket.AF_INET6 else (address, port)
            result.append((family, socket.SOCK_STREAM, socket.IPPROTO_TCP, sockaddr))
        return result

    monkeypatch.setattr(media, "resolve_host_addresses", fake_resolve)
    return lookups


@pytest.mark.parametrize("fetch", ENTRY_POINTS)
def test_allowlisted_host_resolving_to_metadata_is_rejected(
    fetch, monkeypatch, settings, isolated_tempdir
):
    settings.VOXHELM_ALLOWED_URL_HOSTS = {"media.example.com"}
    settings.VOXHELM_TRUSTED_HTTP_HOSTS = set()
    lookups = _stub_dns(monkeypatch, {"media.example.com": ["169.254.169.254"]})
    with pytest.raises(ApiError, match="blocked network address"):
        fetch("https://media.example.com/file.mp3")
    assert lookups == ["media.example.com"]
    assert list(isolated_tempdir.iterdir()) == []


@pytest.mark.parametrize("fetch", ENTRY_POINTS)
def test_allowlisted_public_host_resolving_privately_is_rejected(
    fetch, monkeypatch, settings, isolated_tempdir
):
    settings.VOXHELM_ALLOWED_URL_HOSTS = {"media.example.com"}
    settings.VOXHELM_TRUSTED_HTTP_HOSTS = set()
    settings.VOXHELM_PRIVATE_URL_HOSTS = set()
    _stub_dns(monkeypatch, {"media.example.com": ["10.0.0.5"]})
    with pytest.raises(ApiError, match="non-public network address"):
        fetch("https://media.example.com/file.mp3")


def test_mixed_dns_answer_with_blocked_address_is_rejected(monkeypatch, settings):
    settings.VOXHELM_ALLOWED_URL_HOSTS = {"media.example.com"}
    settings.VOXHELM_TRUSTED_HTTP_HOSTS = set()
    _stub_dns(monkeypatch, {"media.example.com": ["65.8.102.6", "169.254.169.254"]})
    with pytest.raises(ApiError, match="blocked network address"):
        download_allowed_media(source_url="https://media.example.com/file.mp3")


def test_connection_is_pinned_to_the_validated_address(
    media_server, monkeypatch, settings, isolated_tempdir
):
    # The trusted internal host resolves (once) to the loopback test server; the
    # socket connects to exactly that validated address and keeps the Host header.
    port = int(media_server.rsplit(":", 1)[1])
    settings.VOXHELM_ALLOWED_URL_HOSTS = {"internal.example.lan"}
    settings.VOXHELM_TRUSTED_HTTP_HOSTS = {"internal.example.lan"}
    lookups = _stub_dns(monkeypatch, {"internal.example.lan": ["127.0.0.1"]})
    connected: list[Any] = []
    original_connect = socket.socket.connect

    def recording_connect(self, address):
        connected.append(address)
        return original_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", recording_connect)
    result = download_allowed_media(source_url=f"http://internal.example.lan:{port}/file.mp3")
    try:
        assert result.path.read_bytes() == AUDIO_BYTES
    finally:
        result.path.unlink(missing_ok=True)
    assert lookups == ["internal.example.lan"]
    assert connected == [("127.0.0.1", port)]
    assert _Handler.requests_seen == [("/file.mp3", f"internal.example.lan:{port}")]


def test_environment_proxy_is_ignored(media_server, local_allowlist, monkeypatch, isolated_tempdir):
    monkeypatch.setenv("http_proxy", "http://203.0.113.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://203.0.113.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    result = _fetch_media(f"{media_server}/file.mp3")
    try:
        assert result.read_bytes() == AUDIO_BYTES
    finally:
        result.unlink(missing_ok=True)


@pytest.mark.parametrize("phase", ["body", "headers", "redirect"])
@pytest.mark.parametrize("fetch", ENTRY_POINTS)
def test_elapsed_budget_stops_slow_progress(
    phase, fetch, local_allowlist, isolated_tempdir, settings
):
    import time

    # Progress never stops by itself; it ends when the client closes the connection.
    steps = range(int(STUCK_SECONDS / 0.04))

    class SlowHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):  # noqa: N802
            try:
                if phase == "headers":
                    # One endless line: http.client refuses more than 100 headers itself.
                    self.wfile.write(b"HTTP/1.1 200 OK\r\nX-Progress: ")
                    self.wfile.flush()
                    for _ in steps:
                        time.sleep(0.04)
                        self.wfile.write(b"x")
                        self.wfile.flush()
                    self.wfile.write(b"\r\nContent-Type: audio/mpeg\r\n\r\n")
                elif phase == "redirect" and self.path != "/file.mp3":
                    time.sleep(0.12)
                    self.send_response(302)
                    self.send_header("Location", "/file.mp3")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/mpeg")
                    self.send_header("Content-Length", str(len(steps)))
                    self.end_headers()
                for _ in steps:
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    time.sleep(0.04)
            except OSError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
    settings.VOXHELM_URL_FETCH_TIMEOUT_SECONDS = 0.2
    settings.VOXHELM_BATCH_URL_FETCH_TIMEOUT_SECONDS = 0.2
    with serving(server):
        with assert_interrupted(), pytest.raises(ApiError):
            fetch(f"http://127.0.0.1:{server.server_port}/slow.mp3")
        assert list(isolated_tempdir.iterdir()) == []


def test_dns_consumes_elapsed_budget(monkeypatch, settings, local_allowlist, isolated_tempdir):
    release = threading.Event()

    def slow_dns(*args):
        release.wait(STUCK_SECONDS)
        return []

    monkeypatch.setattr(media, "resolve_host_addresses", slow_dns)
    settings.VOXHELM_URL_FETCH_TIMEOUT_SECONDS = 0.05
    settings.VOXHELM_BATCH_URL_FETCH_TIMEOUT_SECONDS = 0.05
    with assert_interrupted(), pytest.raises(ApiError, match="elapsed budget"):
        _fetch_media("http://127.0.0.1/file.mp3")
    release.set()
    assert list(isolated_tempdir.iterdir()) == []


def test_elapsed_budget_interrupts_tls_handshake(
    monkeypatch, settings, local_allowlist, isolated_tempdir
):
    import time

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    finished = threading.Event()

    def stall_tls():
        connection, _ = listener.accept()
        with connection:
            finished.wait(STUCK_SECONDS)

    thread = threading.Thread(target=stall_tls, daemon=True)
    thread.start()
    settings.VOXHELM_URL_FETCH_TIMEOUT_SECONDS = STUCK_SECONDS
    settings.VOXHELM_BATCH_URL_FETCH_TIMEOUT_SECONDS = STUCK_SECONDS
    settings.VOXHELM_PRIVATE_URL_HOSTS = {"127.0.0.1"}
    original_resolve = media.resolve_host_addresses

    # DNS uses up all but 0.2 s of the budget. A handshake with a budget of its own
    # would wait for all of it again.
    spent = 0.0

    def delayed_dns(*args):
        nonlocal spent
        spent = STUCK_SECONDS - 0.2
        return original_resolve(*args)

    monkeypatch.setattr(media, "resolve_host_addresses", delayed_dns)
    monkeypatch.setattr(
        media,
        "time",
        SimpleNamespace(monotonic=lambda: time.monotonic() + spent, sleep=time.sleep),
    )
    try:
        with assert_interrupted(), pytest.raises(ApiError):
            _fetch_media(f"https://127.0.0.1:{listener.getsockname()[1]}/file.mp3")
        assert list(isolated_tempdir.iterdir()) == []
    finally:
        finished.set()
        listener.close()
        thread.join(timeout=3)


class _FlakyHandler(BaseHTTPRequestHandler):
    """Serves AUDIO_BYTES after a scripted sequence of failures, one per request."""

    script: list[str] = []
    requests_seen: list[str] = []

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        import time

        type(self).requests_seen.append(self.path)
        step = type(self).script.pop(0) if type(self).script else "ok"
        try:
            if step.isdigit():
                self.send_response(int(step))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if step == "truncated":
                self.send_response(200)
                self.send_header("Content-Type", "audio/mpeg")
                self.send_header("Content-Length", str(len(AUDIO_BYTES) + 10))
                self.end_headers()
                self.wfile.write(AUDIO_BYTES)
                self.close_connection = True
                return
            if step == "unsupported":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"no")
                return
            self.send_response(200)
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Content-Length", str(len(AUDIO_BYTES)))
            self.end_headers()
            for byte in AUDIO_BYTES:
                self.wfile.write(bytes([byte]))
                self.wfile.flush()
                if step == "slow":
                    time.sleep(0.03)
        except OSError:
            pass


@pytest.fixture
def flaky_server(local_allowlist) -> Iterator[str]:
    _FlakyHandler.script = []
    _FlakyHandler.requests_seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FlakyHandler)
    with serving(server):
        yield f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture
def retry_sleeps(monkeypatch) -> list[float]:
    sleeps: list[float] = []
    monkeypatch.setattr(media, "_retry_sleep", sleeps.append)
    return sleeps


def test_batch_media_uses_its_own_elapsed_budget(flaky_server, settings, isolated_tempdir):
    # About 0.5 s of body: over the sync budget, well inside the batch budget.
    settings.VOXHELM_URL_FETCH_TIMEOUT_SECONDS = 0.15
    settings.VOXHELM_BATCH_URL_FETCH_TIMEOUT_SECONDS = 5
    _FlakyHandler.script = ["slow", "slow"]
    with pytest.raises(ApiError, match="elapsed budget|URL fetch failed"):
        _fetch_input(f"{flaky_server}/file.mp3")
    result = _fetch_media(f"{flaky_server}/file.mp3")
    try:
        assert result.read_bytes() == AUDIO_BYTES
    finally:
        result.unlink(missing_ok=True)


@pytest.mark.parametrize("failure", ["503", "502", "429", "slow", "truncated"])
def test_batch_media_retries_a_transient_failure_within_one_call(
    failure, flaky_server, settings, isolated_tempdir, retry_sleeps
):
    settings.VOXHELM_BATCH_URL_FETCH_TIMEOUT_SECONDS = 0.15
    settings.VOXHELM_BATCH_URL_FETCH_ATTEMPTS = 3
    _FlakyHandler.script = [failure]
    result = _fetch_media(f"{flaky_server}/file.mp3")
    try:
        assert result.read_bytes() == AUDIO_BYTES
    finally:
        result.unlink(missing_ok=True)
    assert _FlakyHandler.requests_seen == ["/file.mp3", "/file.mp3"]
    assert retry_sleeps == [5.0]
    assert [path.name for path in isolated_tempdir.iterdir()] == []


def test_batch_media_gives_up_after_the_configured_tries(
    flaky_server, settings, isolated_tempdir, retry_sleeps
):
    settings.VOXHELM_BATCH_URL_FETCH_ATTEMPTS = 3
    _FlakyHandler.script = ["503", "503", "503", "ok"]
    with pytest.raises(media.TransientFetchError, match="HTTP 503"):
        _fetch_media(f"{flaky_server}/file.mp3")
    assert len(_FlakyHandler.requests_seen) == 3
    assert retry_sleeps == [5.0, 10.0]
    assert list(isolated_tempdir.iterdir()) == []


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("404", "HTTP 404"),
        ("403", "HTTP 403"),
        ("unsupported", "Unsupported remote media type"),
    ],
)
def test_batch_media_does_not_retry_a_permanent_failure(
    failure, message, flaky_server, settings, isolated_tempdir, retry_sleeps
):
    settings.VOXHELM_BATCH_URL_FETCH_ATTEMPTS = 3
    _FlakyHandler.script = [failure]
    # No suffix in the path, so the media type comes from Content-Type.
    with pytest.raises(ApiError, match=message) as excinfo:
        _fetch_media(f"{flaky_server}/file")
    assert not isinstance(excinfo.value, media.TransientFetchError)
    assert len(_FlakyHandler.requests_seen) == 1
    assert retry_sleeps == []
    assert list(isolated_tempdir.iterdir()) == []


def test_batch_media_does_not_retry_the_size_limit(
    flaky_server, settings, isolated_tempdir, retry_sleeps
):
    settings.VOXHELM_BATCH_URL_FETCH_ATTEMPTS = 3
    settings.VOXHELM_BATCH_MAX_DOWNLOAD_BYTES = 4
    with pytest.raises(ApiError, match="download limit") as excinfo:
        _fetch_media(f"{flaky_server}/file.mp3")
    assert not isinstance(excinfo.value, media.TransientFetchError)
    assert len(_FlakyHandler.requests_seen) == 1
    assert retry_sleeps == []


def test_batch_media_does_not_retry_an_allowlist_rejection(settings, retry_sleeps):
    settings.VOXHELM_ALLOWED_URL_HOSTS = {"media.example.com"}
    settings.VOXHELM_BATCH_URL_FETCH_ATTEMPTS = 3
    with pytest.raises(ApiError, match="allowlist") as excinfo:
        download_allowed_media(source_url="https://evil.example.net/file.mp3")
    assert not isinstance(excinfo.value, media.TransientFetchError)
    assert retry_sleeps == []


def test_batch_media_retry_backoff_is_capped(
    flaky_server, settings, isolated_tempdir, retry_sleeps
):
    settings.VOXHELM_BATCH_URL_FETCH_ATTEMPTS = 6
    _FlakyHandler.script = ["500"] * 5
    result = _fetch_media(f"{flaky_server}/file.mp3")
    result.unlink(missing_ok=True)
    assert retry_sleeps == [5.0, 10.0, 20.0, 30.0, 30.0]


def test_sync_input_fetch_is_not_retried(flaky_server, settings, isolated_tempdir, retry_sleeps):
    settings.VOXHELM_BATCH_URL_FETCH_ATTEMPTS = 3
    _FlakyHandler.script = ["503"]
    with pytest.raises(media.TransientFetchError, match="HTTP 503"):
        _fetch_input(f"{flaky_server}/file.mp3")
    assert len(_FlakyHandler.requests_seen) == 1
    assert retry_sleeps == []


@pytest.mark.parametrize("fetch", ENTRY_POINTS)
def test_body_shorter_than_content_length_is_rejected(
    fetch, flaky_server, settings, isolated_tempdir
):
    _FlakyHandler.script = ["truncated"]
    with pytest.raises(media.TransientFetchError, match="announced content length"):
        fetch(f"{flaky_server}/file.mp3")
    assert list(isolated_tempdir.iterdir()) == []
