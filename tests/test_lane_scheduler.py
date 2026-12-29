from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pytest

from config.settings import validate_non_negative_int, validate_positive_int
from lane_scheduler import (
    LANE_INTERACTIVE,
    LANE_NON_INTERACTIVE,
    AdmissionTicket,
    InferenceCancelled,
    LaneScheduler,
    WaiterRecord,
    admit_local_inference,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEAD_PID = 999999
TIMEOUT = 10.0


def wait_until(predicate: Callable[[], bool], *, timeout: float = TIMEOUT) -> bool:
    """Poll ``predicate`` until it holds, without relying on a fixed sleep."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def acquire_without_waiting(
    scheduler: LaneScheduler, monkeypatch: pytest.MonkeyPatch
) -> AdmissionTicket:
    """Admission must succeed on the first pass; a pause between two passes fails."""

    def paused(seconds: float) -> None:
        raise AssertionError("acquire had to wait")

    clock = SimpleNamespace(monotonic=time.monotonic, time=time.time, sleep=paused)
    with monkeypatch.context() as patch:
        patch.setattr("lane_scheduler.time", clock)
        return scheduler.acquire(lane=LANE_NON_INTERACTIVE)


def waiter_count(scheduler: LaneScheduler) -> int:
    return len(list(scheduler.waiters_dir.glob("*.json")))


def _waiter_count_is(scheduler: LaneScheduler, expected: int) -> bool:
    return waiter_count(scheduler) == expected


def holder_count(scheduler: LaneScheduler) -> int:
    return len(list(scheduler.holders_dir.glob("*.json")))


def write_holder(
    scheduler: LaneScheduler,
    *,
    token: str,
    lane: str = LANE_NON_INTERACTIVE,
    pid: int | None = None,
    age_seconds: float = 0.0,
    path: Path | None = None,
) -> Path:
    scheduler.root_dir.mkdir(parents=True, exist_ok=True)
    scheduler.holders_dir.mkdir(parents=True, exist_ok=True)
    holder_path = path if path is not None else scheduler.holders_dir / f"{token}.json"
    holder_path.write_text(
        json.dumps(
            {
                "token": token,
                "lane": lane,
                "pid": os.getpid() if pid is None else pid,
                "claimed_at": time.time() - age_seconds,
            }
        ),
        encoding="utf-8",
    )
    return holder_path


class OverlapTracker:
    """Records how many holders are active at once, per lane and in total."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active_total = 0
        self.active_non_interactive = 0
        self.max_total = 0
        self.max_non_interactive = 0
        self.admission_order: list[str] = []

    def entered(self, lane: str, name: str) -> None:
        with self._lock:
            self.admission_order.append(name)
            self.active_total += 1
            self.max_total = max(self.max_total, self.active_total)
            if lane == LANE_NON_INTERACTIVE:
                self.active_non_interactive += 1
                self.max_non_interactive = max(
                    self.max_non_interactive, self.active_non_interactive
                )

    def left(self, lane: str) -> None:
        with self._lock:
            self.active_total -= 1
            if lane == LANE_NON_INTERACTIVE:
                self.active_non_interactive -= 1


def test_reserved_interactive_slot_admits_interactive_while_batch_runs(tmp_path: Path) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=60, interactive_slots=1, non_interactive_slots=1
    )
    holder_ready = threading.Event()
    holder_release = threading.Event()
    interactive_admitted = threading.Event()
    interactive_release = threading.Event()
    second_batch_admitted = threading.Event()

    def holder() -> None:
        ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
        holder_ready.set()
        try:
            holder_release.wait(TIMEOUT)
        finally:
            scheduler.release(ticket)

    def interactive() -> None:
        ticket = scheduler.acquire(lane=LANE_INTERACTIVE)
        interactive_admitted.set()
        try:
            interactive_release.wait(TIMEOUT)
        finally:
            scheduler.release(ticket)

    def second_batch() -> None:
        ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
        second_batch_admitted.set()
        scheduler.release(ticket)

    threads = [
        threading.Thread(target=holder),
        threading.Thread(target=second_batch),
        threading.Thread(target=interactive),
    ]
    threads[0].start()
    assert holder_ready.wait(TIMEOUT)

    threads[1].start()
    assert wait_until(lambda: waiter_count(scheduler) == 1)

    threads[2].start()
    assert interactive_admitted.wait(TIMEOUT)
    assert not second_batch_admitted.is_set()
    assert holder_count(scheduler) == 2

    holder_release.set()
    assert second_batch_admitted.wait(TIMEOUT)

    interactive_release.set()
    for thread in threads:
        thread.join(timeout=TIMEOUT)
    assert holder_count(scheduler) == 0


def test_non_interactive_cap_blocks_a_second_batch_request(tmp_path: Path) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=60, interactive_slots=1, non_interactive_slots=1
    )
    holder_ready = threading.Event()
    holder_release = threading.Event()
    second_admitted = threading.Event()

    def holder() -> None:
        ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
        holder_ready.set()
        try:
            holder_release.wait(TIMEOUT)
        finally:
            scheduler.release(ticket)

    def second() -> None:
        ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
        second_admitted.set()
        scheduler.release(ticket)

    holder_thread = threading.Thread(target=holder)
    second_thread = threading.Thread(target=second)
    holder_thread.start()
    assert holder_ready.wait(TIMEOUT)
    second_thread.start()
    assert wait_until(lambda: waiter_count(scheduler) == 1)
    assert not second_admitted.is_set()

    holder_release.set()
    assert second_admitted.wait(TIMEOUT)
    holder_thread.join(timeout=TIMEOUT)
    second_thread.join(timeout=TIMEOUT)


def test_interactive_waiter_wins_the_next_free_slot_over_an_older_batch_waiter(
    tmp_path: Path,
) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=60, interactive_slots=0, non_interactive_slots=1
    )
    holder_ready = threading.Event()
    holder_release = threading.Event()
    tracker = OverlapTracker()

    def holder() -> None:
        ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
        holder_ready.set()
        try:
            holder_release.wait(TIMEOUT)
        finally:
            scheduler.release(ticket)

    def waiter(name: str, lane: str) -> None:
        ticket = scheduler.acquire(lane=lane)
        tracker.entered(lane, name)
        tracker.left(lane)
        scheduler.release(ticket)

    holder_thread = threading.Thread(target=holder)
    holder_thread.start()
    assert holder_ready.wait(TIMEOUT)

    older = threading.Thread(target=waiter, args=("batch", LANE_NON_INTERACTIVE))
    older.start()
    assert wait_until(lambda: waiter_count(scheduler) == 1)
    younger = threading.Thread(target=waiter, args=("interactive", LANE_INTERACTIVE))
    younger.start()
    assert wait_until(lambda: waiter_count(scheduler) == 2)

    holder_release.set()
    holder_thread.join(timeout=TIMEOUT)
    older.join(timeout=TIMEOUT)
    younger.join(timeout=TIMEOUT)

    assert tracker.admission_order == ["interactive", "batch"]


def test_total_bound_is_never_exceeded_under_mixed_load(tmp_path: Path) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=60, interactive_slots=1, non_interactive_slots=1
    )
    tracker = OverlapTracker()
    lanes = [
        LANE_NON_INTERACTIVE,
        LANE_INTERACTIVE,
        LANE_NON_INTERACTIVE,
        LANE_INTERACTIVE,
        LANE_NON_INTERACTIVE,
        LANE_INTERACTIVE,
    ]

    def worker(index: int, lane: str) -> None:
        ticket = scheduler.acquire(lane=lane)
        tracker.entered(lane, f"{lane}-{index}")
        try:
            time.sleep(0.05)
        finally:
            tracker.left(lane)
            scheduler.release(ticket)

    threads = [
        threading.Thread(target=worker, args=(index, lane)) for index, lane in enumerate(lanes)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=TIMEOUT)

    assert len(tracker.admission_order) == len(lanes)
    assert tracker.max_total <= 2
    assert tracker.max_non_interactive <= 1
    assert holder_count(scheduler) == 0


def test_same_lane_waiters_are_admitted_in_creation_order(tmp_path: Path) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=60, interactive_slots=1, non_interactive_slots=1
    )
    holder_ready = threading.Event()
    holder_release = threading.Event()
    tracker = OverlapTracker()

    def holder() -> None:
        ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
        holder_ready.set()
        try:
            holder_release.wait(TIMEOUT)
        finally:
            scheduler.release(ticket)

    def waiter(name: str) -> None:
        ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
        tracker.entered(LANE_NON_INTERACTIVE, name)
        tracker.left(LANE_NON_INTERACTIVE)
        scheduler.release(ticket)

    holder_thread = threading.Thread(target=holder)
    holder_thread.start()
    assert holder_ready.wait(TIMEOUT)

    waiters: list[threading.Thread] = []
    for index in range(3):
        thread = threading.Thread(target=waiter, args=(f"batch-{index}",))
        thread.start()
        waiters.append(thread)
        assert wait_until(functools.partial(_waiter_count_is, scheduler, index + 1))

    holder_release.set()
    holder_thread.join(timeout=TIMEOUT)
    for thread in waiters:
        thread.join(timeout=TIMEOUT)

    assert tracker.admission_order == ["batch-0", "batch-1", "batch-2"]
    assert tracker.max_non_interactive == 1


def test_interactive_waiter_is_admitted_first_when_capacity_is_full(tmp_path: Path) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=60, interactive_slots=1, non_interactive_slots=1
    )
    batch_ready = threading.Event()
    batch_release = threading.Event()
    interactive_ready = threading.Event()
    interactive_release = threading.Event()
    tracker = OverlapTracker()

    def holder(lane: str, ready: threading.Event, release: threading.Event) -> None:
        ticket = scheduler.acquire(lane=lane)
        ready.set()
        try:
            release.wait(TIMEOUT)
        finally:
            scheduler.release(ticket)

    def waiter(name: str, lane: str) -> None:
        ticket = scheduler.acquire(lane=lane)
        tracker.entered(lane, name)
        tracker.left(lane)
        scheduler.release(ticket)

    batch_holder = threading.Thread(
        target=holder, args=(LANE_NON_INTERACTIVE, batch_ready, batch_release)
    )
    batch_holder.start()
    assert batch_ready.wait(TIMEOUT)
    interactive_holder = threading.Thread(
        target=holder, args=(LANE_INTERACTIVE, interactive_ready, interactive_release)
    )
    interactive_holder.start()
    assert interactive_ready.wait(TIMEOUT)
    assert holder_count(scheduler) == 2

    older = threading.Thread(target=waiter, args=("batch", LANE_NON_INTERACTIVE))
    older.start()
    assert wait_until(lambda: waiter_count(scheduler) == 1)
    younger = threading.Thread(target=waiter, args=("interactive", LANE_INTERACTIVE))
    younger.start()
    assert wait_until(lambda: waiter_count(scheduler) == 2)

    batch_release.set()
    older.join(timeout=TIMEOUT)
    younger.join(timeout=TIMEOUT)
    interactive_release.set()
    batch_holder.join(timeout=TIMEOUT)
    interactive_holder.join(timeout=TIMEOUT)

    assert tracker.admission_order == ["interactive", "batch"]


def test_zero_interactive_slots_reproduces_single_slot_serialization(tmp_path: Path) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=60, interactive_slots=0, non_interactive_slots=1
    )
    tracker = OverlapTracker()
    lanes = [LANE_NON_INTERACTIVE, LANE_INTERACTIVE, LANE_NON_INTERACTIVE, LANE_INTERACTIVE]

    def worker(index: int, lane: str) -> None:
        ticket = scheduler.acquire(lane=lane)
        tracker.entered(lane, f"{lane}-{index}")
        try:
            time.sleep(0.05)
        finally:
            tracker.left(lane)
            scheduler.release(ticket)

    threads = [
        threading.Thread(target=worker, args=(index, lane)) for index, lane in enumerate(lanes)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=TIMEOUT)

    assert len(tracker.admission_order) == len(lanes)
    assert tracker.max_total == 1


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("lane", [LANE_INTERACTIVE, LANE_NON_INTERACTIVE])
def test_old_live_holder_keeps_capacity_until_release(tmp_path: Path, caplog, legacy, lane) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=1, interactive_slots=0, non_interactive_slots=1
    )
    old_path = write_holder(
        scheduler,
        token="old-holder",
        lane=lane,
        age_seconds=5,
        path=tmp_path / "holder.json" if legacy else None,
    )
    scheduler._ensure_layout()
    # Repeat admission scans to exercise the warning without flooding the log.
    with scheduler._control_lock():
        assert scheduler._reclaim_holders() == (
            1,
            1 if legacy or lane == LANE_NON_INTERACTIVE else 0,
        )
        assert scheduler._reclaim_holders()[0] == 1
    assert old_path.exists()
    assert sum("retained old live holder" in record.message for record in caplog.records) == 1

    admitted = threading.Event()

    def waiter() -> None:
        ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
        admitted.set()
        scheduler.release(ticket)

    thread = threading.Thread(target=waiter)
    thread.start()
    try:
        assert wait_until(lambda: waiter_count(scheduler) == 1)
        assert not admitted.wait(0.15)
        assert old_path.exists()
    finally:
        if legacy:
            old_path.unlink(missing_ok=True)
        else:
            scheduler.release(AdmissionTicket(lane=lane, token="old-holder", waited_ms=0))
        thread.join(timeout=TIMEOUT)
    assert admitted.is_set()
    assert not thread.is_alive()


def test_dead_holder_pid_is_reclaimed_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=1800, interactive_slots=1, non_interactive_slots=1
    )
    dead_path = write_holder(scheduler, token="dead-holder", pid=DEAD_PID)

    ticket = acquire_without_waiting(scheduler, monkeypatch)
    scheduler.release(ticket)

    assert not dead_path.exists()
    assert holder_count(scheduler) == 0


def test_malformed_holder_files_are_removed(tmp_path: Path) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=1800, interactive_slots=1, non_interactive_slots=1
    )
    scheduler.holders_dir.mkdir(parents=True, exist_ok=True)
    unparseable = scheduler.holders_dir / "broken.json"
    unparseable.write_text("{not json", encoding="utf-8")
    incomplete = scheduler.holders_dir / "incomplete.json"
    incomplete.write_text(json.dumps({"token": "x", "lane": LANE_INTERACTIVE}), encoding="utf-8")
    bad_lane = scheduler.holders_dir / "bad-lane.json"
    bad_lane.write_text(
        json.dumps({"token": "x", "lane": "nope", "pid": os.getpid(), "claimed_at": time.time()}),
        encoding="utf-8",
    )

    ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    assert holder_count(scheduler) == 1
    scheduler.release(ticket)

    assert not unparseable.exists()
    assert not incomplete.exists()
    assert not bad_lane.exists()
    assert holder_count(scheduler) == 0


def test_holder_file_with_invalid_utf8_is_reclaimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=1800, interactive_slots=1, non_interactive_slots=1
    )
    scheduler.holders_dir.mkdir(parents=True, exist_ok=True)
    undecodable = scheduler.holders_dir / "undecodable.json"
    undecodable.write_bytes(b'{"token": "\xff\xfe", "lane": "interactive"}')

    ticket = acquire_without_waiting(scheduler, monkeypatch)
    scheduler.release(ticket)

    assert not undecodable.exists()
    assert holder_count(scheduler) == 0


def test_holder_with_a_non_finite_claimed_at_is_reclaimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=1800, interactive_slots=1, non_interactive_slots=1
    )
    scheduler.holders_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for token, claimed_at in (("nan-holder", float("nan")), ("inf-holder", float("inf"))):
        path = scheduler.holders_dir / f"{token}.json"
        path.write_text(
            json.dumps(
                {
                    "token": token,
                    "lane": LANE_NON_INTERACTIVE,
                    "pid": os.getpid(),
                    "claimed_at": claimed_at,
                }
            ),
            encoding="utf-8",
        )
        paths.append(path)

    ticket = acquire_without_waiting(scheduler, monkeypatch)
    scheduler.release(ticket)

    assert not any(path.exists() for path in paths)


def test_waiter_file_with_invalid_utf8_does_not_block_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=1800, interactive_slots=1, non_interactive_slots=1
    )
    scheduler.waiters_dir.mkdir(parents=True, exist_ok=True)
    undecodable = scheduler.waiters_dir / "undecodable.json"
    undecodable.write_bytes(b'{"token": "\xff\xfe", "lane": "non-interactive"}')

    ticket = acquire_without_waiting(scheduler, monkeypatch)
    scheduler.release(ticket)

    assert not undecodable.exists()
    assert waiter_count(scheduler) == 0


def test_release_never_touches_another_holders_file(tmp_path: Path) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=1800, interactive_slots=1, non_interactive_slots=1
    )
    ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    scheduler.holders_dir.joinpath(f"{ticket.token}.json").unlink()
    replacement = write_holder(scheduler, token="replacement-holder")

    scheduler.release(ticket)
    scheduler.release(ticket)

    assert replacement.exists()
    assert holder_count(scheduler) == 1


def test_release_preserves_replacement_at_ticket_path(tmp_path: Path) -> None:
    import fcntl

    scheduler = LaneScheduler(root_dir=tmp_path / "lanes", stale_seconds=60)
    ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    holder_path = scheduler.holders_dir / f"{ticket.token}.json"
    original = holder_path.rename(tmp_path / "original.json")
    holder_path.write_bytes(original.read_bytes())

    with pytest.raises(RuntimeError, match="holder receipt changed"):
        scheduler.release(ticket)

    assert holder_path.read_bytes() == original.read_bytes()
    assert ticket._holder_handle is not None and ticket._holder_handle.closed
    with original.open("r+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_legacy_holder_json_counts_as_a_non_interactive_holder(tmp_path: Path) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=1800, interactive_slots=1, non_interactive_slots=1
    )
    legacy = write_holder(scheduler, token="legacy", path=tmp_path / "holder.json")
    assert legacy == scheduler.legacy_holder_path

    interactive_ticket = scheduler.acquire(lane=LANE_INTERACTIVE)
    assert legacy.exists(), "layout creation must not delete a legacy holder"

    batch_admitted = threading.Event()

    def batch() -> None:
        ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
        batch_admitted.set()
        scheduler.release(ticket)

    batch_thread = threading.Thread(target=batch)
    batch_thread.start()
    assert wait_until(lambda: waiter_count(scheduler) == 1)
    assert not batch_admitted.is_set()

    legacy.unlink()
    assert batch_admitted.wait(TIMEOUT)
    batch_thread.join(timeout=TIMEOUT)
    scheduler.release(interactive_ticket)


def test_legacy_holder_json_with_a_dead_pid_is_reclaimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=1800, interactive_slots=1, non_interactive_slots=1
    )
    legacy = write_holder(scheduler, token="legacy", pid=DEAD_PID, path=tmp_path / "holder.json")

    ticket = acquire_without_waiting(scheduler, monkeypatch)
    scheduler.release(ticket)

    assert not legacy.exists()


def test_cancel_event_while_queued_raises_and_removes_the_waiter(tmp_path: Path) -> None:
    scheduler = LaneScheduler(
        root_dir=tmp_path, stale_seconds=60, interactive_slots=0, non_interactive_slots=1
    )
    holder_ready = threading.Event()
    holder_release = threading.Event()
    cancel_event = threading.Event()
    cancelled = threading.Event()

    def holder() -> None:
        ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
        holder_ready.set()
        try:
            holder_release.wait(TIMEOUT)
        finally:
            scheduler.release(ticket)

    def waiter() -> None:
        try:
            scheduler.acquire(lane=LANE_INTERACTIVE, cancel_event=cancel_event)
        except InferenceCancelled:
            cancelled.set()

    holder_thread = threading.Thread(target=holder)
    holder_thread.start()
    assert holder_ready.wait(TIMEOUT)
    waiter_thread = threading.Thread(target=waiter)
    waiter_thread.start()
    assert wait_until(lambda: waiter_count(scheduler) == 1)

    cancel_event.set()
    assert cancelled.wait(TIMEOUT)
    waiter_thread.join(timeout=TIMEOUT)
    assert waiter_count(scheduler) == 0

    holder_release.set()
    holder_thread.join(timeout=TIMEOUT)


def test_cancel_wakes_waiter_between_queue_scans(tmp_path, monkeypatch):
    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60, interactive_slots=0)
    holder = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    cancel_event = threading.Event()
    waiting = threading.Event()
    original_wait = cancel_event.wait
    poll_interval = 2 * TIMEOUT

    def event_wait(timeout=None):
        assert timeout == poll_interval
        waiting.set()
        return original_wait(timeout)

    def unexpected_sleep(_timeout):
        waiting.set()
        assert original_wait(TIMEOUT)
        pytest.fail("Queued cancellation used an unconditional sleep")

    monkeypatch.setattr("lane_scheduler._POLL_INTERVAL_SECONDS", poll_interval)
    monkeypatch.setattr(cancel_event, "wait", event_wait)
    monkeypatch.setattr("lane_scheduler.time.sleep", unexpected_sleep)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            claim = pool.submit(scheduler.acquire, lane=LANE_INTERACTIVE, cancel_event=cancel_event)
            try:
                assert waiting.wait(TIMEOUT)
                assert waiter_count(scheduler) == 1
            finally:
                cancel_event.set()
            with pytest.raises(InferenceCancelled, match="cancelled while waiting for lane"):
                claim.result(timeout=TIMEOUT)

        assert waiter_count(scheduler) == 0
        assert list(scheduler.holders_dir.iterdir()) == [scheduler._holder_path(holder.token)]
    finally:
        scheduler.release(holder)


@pytest.mark.parametrize(
    "interactive_slots,non_interactive_slots",
    [(1, 0), (-1, 1), (0, -1)],
)
def test_constructor_rejects_invalid_slot_counts(
    tmp_path: Path, interactive_slots: int, non_interactive_slots: int
) -> None:
    with pytest.raises(ValueError):
        LaneScheduler(
            root_dir=tmp_path,
            stale_seconds=60,
            interactive_slots=interactive_slots,
            non_interactive_slots=non_interactive_slots,
        )


def test_slot_settings_validators() -> None:
    assert validate_non_negative_int("VOXHELM_LANE_SCHEDULER_INTERACTIVE_SLOTS", 0) == 0
    assert validate_non_negative_int("VOXHELM_LANE_SCHEDULER_INTERACTIVE_SLOTS", 2) == 2
    with pytest.raises(ValueError):
        validate_non_negative_int("VOXHELM_LANE_SCHEDULER_INTERACTIVE_SLOTS", -1)
    assert validate_positive_int("VOXHELM_LANE_SCHEDULER_NON_INTERACTIVE_SLOTS", 1) == 1
    with pytest.raises(ValueError):
        validate_positive_int("VOXHELM_LANE_SCHEDULER_NON_INTERACTIVE_SLOTS", 0)


CHILD_SCRIPT = """
import sys
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])

from lane_scheduler import LaneScheduler

root = Path(sys.argv[2])
lane = sys.argv[3]
admitted_path = Path(sys.argv[4])
release_arg = sys.argv[5]

scheduler = LaneScheduler(
    root_dir=root,
    stale_seconds=1800,
    interactive_slots=1,
    non_interactive_slots=1,
)
ticket = scheduler.acquire(lane=lane)
try:
    admitted_path.write_text(str(time.time()), encoding="utf-8")
    if release_arg != "-":
        release_path = Path(release_arg)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not release_path.exists():
            time.sleep(0.01)
finally:
    scheduler.release(ticket)
"""


def waiter_pids(state_dir: Path) -> set[int]:
    """Pids of the processes that currently have a waiter file queued."""
    pids: set[int] = set()
    for path in (state_dir / "waiters").glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except OSError, ValueError:
            continue
        pids.add(int(payload["pid"]))
    return pids


def test_reservation_and_cap_hold_across_real_subprocesses(tmp_path: Path) -> None:
    script_path = tmp_path / "child.py"
    script_path.write_text(CHILD_SCRIPT, encoding="utf-8")
    state_dir = tmp_path / "state"
    batch_admitted = tmp_path / "a.admitted"
    batch_release = tmp_path / "a.release"
    interactive_admitted = tmp_path / "b.admitted"
    interactive_release = tmp_path / "b.release"
    second_batch_admitted = tmp_path / "c.admitted"

    def spawn(lane: str, admitted: Path, release: Path | None) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            [
                sys.executable,
                str(script_path),
                str(REPO_ROOT),
                str(state_dir),
                lane,
                str(admitted),
                "-" if release is None else str(release),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    processes: list[subprocess.Popen[bytes]] = []
    try:
        batch = spawn(LANE_NON_INTERACTIVE, batch_admitted, batch_release)
        processes.append(batch)
        assert wait_until(batch_admitted.exists), "the batch child was never admitted"

        interactive = spawn(LANE_INTERACTIVE, interactive_admitted, interactive_release)
        processes.append(interactive)
        second_batch = spawn(LANE_NON_INTERACTIVE, second_batch_admitted, None)
        processes.append(second_batch)

        # The reserved interactive slot is honoured across processes: the
        # interactive child runs while the batch child still holds its slot.
        assert wait_until(interactive_admitted.exists), "the interactive child was never admitted"
        assert not batch_release.exists()
        assert batch_admitted.exists()

        # The non-interactive cap is honoured across processes: the second batch
        # child stays queued for as long as the first one holds the only slot.
        assert wait_until(lambda: second_batch.pid in waiter_pids(state_dir))
        assert not wait_until(second_batch_admitted.exists, timeout=0.5)
        assert second_batch.pid in waiter_pids(state_dir)
        assert not batch_release.exists()

        batch_release.touch()
        assert wait_until(second_batch_admitted.exists), "the queued batch child never ran"
        interactive_release.touch()

        for process in processes:
            _, stderr = process.communicate(timeout=60)
            assert process.returncode == 0, stderr.decode("utf-8", "replace")
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=60)

    assert not list((state_dir / "holders").glob("*.json"))


def test_admit_local_inference_is_a_no_op_when_disabled(settings, tmp_path: Path) -> None:
    scheduler_dir = tmp_path / "lane-scheduler"
    settings.VOXHELM_LANE_SCHEDULER_ENABLED = False
    settings.VOXHELM_LANE_SCHEDULER_DIR = scheduler_dir

    with admit_local_inference(LANE_INTERACTIVE) as ticket:
        assert isinstance(ticket, AdmissionTicket)
        assert ticket.token == "disabled"
        assert ticket.lane == LANE_INTERACTIVE

    assert not scheduler_dir.exists()


@pytest.mark.parametrize("worker_error", [None, InferenceCancelled, ValueError])
def test_inference_outcome_when_slot_release_fails(settings, tmp_path, monkeypatch, worker_error):
    settings.VOXHELM_LANE_SCHEDULER_ENABLED = True
    settings.VOXHELM_LANE_SCHEDULER_DIR = tmp_path
    holders_dir = tmp_path / "holders"
    original_unlink = Path.unlink
    release_failure = PermissionError("holder unlink failed")
    primary = worker_error("fake worker failed") if worker_error is not None else None
    release_attempts = []

    def unlink(path, *args, **kwargs):
        if path.parent == holders_dir:
            release_attempts.append(path)
            raise release_failure
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    expected = primary if primary is not None else release_failure
    handle = None
    with pytest.raises(type(expected)) as raised, admit_local_inference(LANE_INTERACTIVE) as ticket:
        handle = ticket._holder_handle
        if primary is not None:
            raise primary

    assert raised.value is expected
    if primary is not None:
        assert getattr(primary, "__notes__", []) == ["Could not release the inference lane slot."]
    assert release_attempts == [holders_dir / f"{ticket.token}.json"]
    assert handle is not None and handle.closed


@pytest.mark.parametrize("legacy", [False, True])
def test_age_warning_tracks_presence_and_ignores_young_holders(tmp_path: Path, caplog, legacy):
    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60)
    scheduler._ensure_layout()
    path = tmp_path / "holder.json" if legacy else None
    young = write_holder(scheduler, token="holder", path=path)
    with scheduler._control_lock():
        assert scheduler._reclaim_holders()[0] == 1
        assert not caplog.records
        write_holder(scheduler, token="holder", age_seconds=120, path=path)
        assert scheduler._reclaim_holders()[0] == 1
        young.unlink()
        assert scheduler._reclaim_holders() == (0, 0)
        write_holder(scheduler, token="holder", age_seconds=120, path=path)
        assert scheduler._reclaim_holders()[0] == 1
    assert sum("retained old live holder" in record.message for record in caplog.records) == 2


def test_cancel_during_holder_publication_retires_pending_ticket(tmp_path, monkeypatch):
    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60)
    cancel_event = threading.Event()
    write_json = scheduler._write_json

    def write_and_cancel(path, payload):
        write_json(path, payload)
        if path.parent == scheduler.holders_dir:
            cancel_event.set()

    with monkeypatch.context() as patch:
        patch.setattr(scheduler, "_write_json", write_and_cancel)
        with pytest.raises(InferenceCancelled):
            scheduler.acquire(lane=LANE_NON_INTERACTIVE, cancel_event=cancel_event)

    assert holder_count(scheduler) == 0
    assert waiter_count(scheduler) == 0
    ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    scheduler.release(ticket)


@pytest.mark.parametrize("failure", ["write", "unlink", "log"])
def test_failed_holder_publication_preserves_capacity(tmp_path, monkeypatch, failure):
    import lane_scheduler

    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60)
    other = write_holder(scheduler, token="other", lane=LANE_INTERACTIVE)
    original_write = scheduler._write_json
    original_unlink = Path.unlink

    def write(path, payload):
        original_write(path, payload)
        if path.parent == scheduler.holders_dir:
            raise OSError("publication interrupted")

    unlink_failed = False

    def unlink(path, *args, **kwargs):
        nonlocal unlink_failed
        if path.parent == scheduler.waiters_dir and not unlink_failed:
            unlink_failed = True
            raise OSError("waiter removal failed")
        return original_unlink(path, *args, **kwargs)

    def log(*args, **kwargs):
        raise RuntimeError("logging handler failed")

    with monkeypatch.context() as patch:
        if failure == "write":
            patch.setattr(scheduler, "_write_json", write)
        elif failure == "unlink":
            patch.setattr(Path, "unlink", unlink)
        else:
            patch.setattr(lane_scheduler._LOGGER, "info", log)
        if failure == "log":
            ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
            scheduler.release(ticket)
        else:
            with pytest.raises(OSError):
                scheduler.acquire(lane=LANE_NON_INTERACTIVE)
        assert sorted(scheduler.holders_dir.glob("*.json")) == [other]
    ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    scheduler.release(ticket)
    # Another process must also be able to reuse the compensated slot.
    script = tmp_path / "child.py"
    script.write_text(CHILD_SCRIPT)
    admitted = tmp_path / "admitted"
    subprocess.run(
        [
            sys.executable,
            str(script),
            str(REPO_ROOT),
            str(tmp_path),
            LANE_NON_INTERACTIVE,
            str(admitted),
            "-",
        ],
        check=True,
        capture_output=True,
        timeout=TIMEOUT,
    )
    assert admitted.exists()
    assert other.exists()


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("error", [PermissionError("private"), OSError(5, "I/O error")])
def test_unreadable_live_holder_refuses_admission(tmp_path, monkeypatch, caplog, legacy, error):
    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60)
    holder = write_holder(
        scheduler, token="live", path=tmp_path / "holder.json" if legacy else None
    )
    before = holder.read_bytes()
    original = os.open

    def open_state(path, flags, *args, **kwargs):
        if path == os.fspath(holder):
            raise error
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_state)
    with pytest.raises(RuntimeError, match="Cannot read lane scheduler state"):
        scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    assert holder.read_bytes() == before
    assert any("cannot read state" in record.message for record in caplog.records)
    assert waiter_count(scheduler) == 0
    assert holder_count(scheduler) == (0 if legacy else 1)


@pytest.mark.parametrize("registered", [False, True])
def test_cancel_while_another_process_holds_control_lock(tmp_path, monkeypatch, registered):
    import lane_scheduler

    scheduler = LaneScheduler(root_dir=tmp_path / "state", stale_seconds=60)
    scheduler._ensure_layout()
    # Keep a registered request queued until the separate process takes control.lock.
    other = write_holder(scheduler, token="other") if registered else None
    cancel = threading.Event()
    finished = threading.Event()
    paused = threading.Event()
    proceed = threading.Event()
    attempted = threading.Event()
    outcomes = []

    def acquire():
        try:
            ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE, cancel_event=cancel)
        except InferenceCancelled:
            outcomes.append("cancelled")
        else:
            outcomes.append("admitted")
            scheduler.release(ticket)
        finally:
            finished.set()

    thread = threading.Thread(target=acquire)
    original_flock = lane_scheduler.fcntl.flock
    acquisitions = 0

    def flock(fd, operation):
        nonlocal acquisitions
        if threading.current_thread() is thread and operation & lane_scheduler.fcntl.LOCK_EX:
            acquisitions += 1
            if acquisitions == (2 if registered else 1):
                paused.set()
                assert proceed.wait(TIMEOUT)
                attempted.set()
        return original_flock(fd, operation)

    monkeypatch.setattr(lane_scheduler.fcntl, "flock", flock)
    ready = tmp_path / "locked"
    release = tmp_path / "unlock"
    if registered:
        thread.start()
        assert paused.wait(TIMEOUT)
        assert waiter_count(scheduler) == 1
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            """
import fcntl, sys, time
from pathlib import Path
with open(sys.argv[1], 'a+') as handle:
    fcntl.flock(handle, fcntl.LOCK_EX)
    Path(sys.argv[2]).touch()
    while not Path(sys.argv[3]).exists():
        time.sleep(0.005)
""",
            str(scheduler.control_lock_path),
            str(ready),
            str(release),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert wait_until(ready.exists)
        if not registered:
            thread.start()
        assert paused.wait(TIMEOUT)
        proceed.set()
        assert attempted.wait(TIMEOUT)
        cancel.set()
        # The control lock remains held throughout cancellation and waiter cleanup.
        assert finished.wait(1.0), "cancellation waited for the external control lock"
        assert outcomes == ["cancelled"]
        assert waiter_count(scheduler) == 0
        assert holder_count(scheduler) == (1 if registered else 0)
    finally:
        proceed.set()
        release.touch()
        try:
            process.communicate(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate(timeout=TIMEOUT)
        if thread.is_alive():
            thread.join(timeout=TIMEOUT)
    assert process.returncode == 0
    if other is not None:
        other.unlink()
    ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    scheduler.release(ticket)


def test_crashed_holder_reclaimed_even_if_its_pid_is_reused(tmp_path):
    state = tmp_path / "state"
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os, sys
from pathlib import Path
from lane_scheduler import LaneScheduler, LANE_NON_INTERACTIVE
scheduler = LaneScheduler(root_dir=Path(sys.argv[1]), stale_seconds=60)
ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
os._exit(0)
""",
            str(state),
        ],
        check=True,
        capture_output=True,
        timeout=TIMEOUT,
    )
    scheduler = LaneScheduler(root_dir=state, stale_seconds=60)
    [abandoned] = scheduler.holders_dir.glob("*.json")
    payload = json.loads(abandoned.read_text())
    # Deterministically model reuse by an unrelated live process, without OS PID assumptions.
    payload["pid"] = os.getpid()
    abandoned.write_text(json.dumps(payload))
    with scheduler._control_lock():
        assert scheduler._reclaim_holders() == (0, 0)
    assert not abandoned.exists()
    ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    scheduler.release(ticket)


def test_live_ticket_lock_protects_old_holder_independently_of_pid(tmp_path, caplog):
    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=1)
    ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    path = scheduler.holders_dir / f"{ticket.token}.json"
    payload = json.loads(path.read_text())
    # PID lookup is deliberately irrelevant for a new, lock-owned ticket.
    payload.update(pid=-1, claimed_at=time.time() - 120)
    path.write_text(json.dumps(payload))
    observer = LaneScheduler(root_dir=tmp_path, stale_seconds=1)
    try:
        with observer._control_lock():
            assert observer._reclaim_holders() == (1, 1)
            assert observer._reclaim_holders() == (1, 1)
        assert sum("retained old live holder" in r.message for r in caplog.records) == 1
    finally:
        scheduler.release(ticket)
    assert not path.exists()


def test_fifo_waiter_refuses_admission_without_blocking(tmp_path):
    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60)
    scheduler._ensure_layout()
    fifo = scheduler.waiters_dir / "fifo.json"
    os.mkfifo(fifo)
    script = tmp_path / "child.py"
    script.write_text(CHILD_SCRIPT)
    admitted = tmp_path / "admitted"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            str(REPO_ROOT),
            str(tmp_path),
            LANE_NON_INTERACTIVE,
            str(admitted),
            "-",
        ],
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
    )
    assert result.returncode != 0
    assert "Cannot read lane scheduler state" in result.stderr
    assert not admitted.exists()
    assert fifo.exists()
    assert waiter_count(scheduler) == 1


@pytest.mark.parametrize("legacy", [False, True])
def test_oversized_holder_refuses_admission(tmp_path, legacy):
    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60)
    holder = write_holder(
        scheduler, token="oversized", path=tmp_path / "holder.json" if legacy else None
    )
    payload = b"{" + b" " * (64 * 1024)
    holder.write_bytes(payload)

    with pytest.raises(RuntimeError, match="Cannot read lane scheduler state"):
        scheduler.acquire(lane=LANE_NON_INTERACTIVE)

    assert holder.read_bytes() == payload
    assert waiter_count(scheduler) == 0


def test_malformed_locked_holder_refuses_admission_until_released(tmp_path):
    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60)
    ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    holder = scheduler.holders_dir / f"{ticket.token}.json"
    holder.write_text("{malformed")
    try:
        with pytest.raises(RuntimeError, match="Cannot read lane scheduler state"):
            scheduler.acquire(lane=LANE_NON_INTERACTIVE)
        assert holder.read_text() == "{malformed"
        assert waiter_count(scheduler) == 0
    finally:
        scheduler.release(ticket)


@pytest.mark.parametrize("total, batch", [(0, 0), (1, 0), (1, 1), (2, 1)])
def test_waiter_selection_matches_sorted_queue(tmp_path, total, batch):
    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60)
    scheduler._ensure_layout()
    waiters = [
        WaiterRecord("batch", LANE_NON_INTERACTIVE, os.getpid(), 1),
        WaiterRecord("z", LANE_INTERACTIVE, os.getpid(), 2),
        WaiterRecord("a", LANE_INTERACTIVE, os.getpid(), 2),
        WaiterRecord("later", LANE_INTERACTIVE, os.getpid(), 3),
    ]
    for waiter in waiters:
        scheduler._write_json(scheduler._waiter_path(waiter.token), waiter.as_dict())
    ordered = sorted(
        waiters,
        key=lambda waiter: (waiter.lane != LANE_INTERACTIVE, waiter.created_at, waiter.token),
    )
    expected = next(
        (
            waiter
            for waiter in ordered
            if total < scheduler.total_slots
            and (waiter.lane == LANE_INTERACTIVE or batch < scheduler.non_interactive_slots)
        ),
        None,
    )
    with scheduler._control_lock():
        actual = scheduler._select_next_waiter(total_holders=total, non_interactive_holders=batch)
    assert actual == expected


def test_detached_live_waiter_does_not_block_admission(tmp_path, monkeypatch):
    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60, interactive_slots=0)
    scheduler._ensure_layout()
    original = scheduler._waiter_path("original")
    detached = scheduler._waiter_path("detached")
    waiter = WaiterRecord("original", LANE_INTERACTIVE, os.getpid(), 1)
    with scheduler._control_lock():
        scheduler._write_json(original, waiter.as_dict())
        detached.write_bytes(original.read_bytes())
        original.unlink()

    def unexpected_poll(_interval):
        pytest.fail("The detached waiter blocked an idle slot")

    monkeypatch.setattr("lane_scheduler.time.sleep", unexpected_poll)
    ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    try:
        assert waiter_count(scheduler) == 0
    finally:
        scheduler.release(ticket)


def test_acquire_skips_waiter_reads_when_all_slots_are_full(tmp_path, monkeypatch):
    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60, interactive_slots=0)
    holder = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    cancel = threading.Event()
    original_select = scheduler._select_next_waiter
    original_read = scheduler._read_waiter
    reads = []

    def select(**counts):
        assert counts == {"total_holders": 1, "non_interactive_holders": 1}
        winner = original_select(**counts)
        cancel.set()
        return winner

    def read(path):
        reads.append(path)
        return original_read(path)

    monkeypatch.setattr(scheduler, "_select_next_waiter", select)
    monkeypatch.setattr(scheduler, "_read_waiter", read)
    try:
        with pytest.raises(InferenceCancelled):
            scheduler.acquire(lane=LANE_INTERACTIVE, cancel_event=cancel)
        assert reads == []
        assert waiter_count(scheduler) == 0
    finally:
        scheduler.release(holder)


def test_unreadable_holder_directory_refuses_admission(tmp_path, monkeypatch):
    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60, interactive_slots=0)
    holder = write_holder(scheduler, token="live")
    original_scandir = os.scandir

    def scandir(path="."):
        if isinstance(path, (str, os.PathLike)) and Path(path) == scheduler.holders_dir:
            raise PermissionError("cannot enumerate holders")
        return original_scandir(path)

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", scandir)
        with (
            scheduler._control_lock(),
            pytest.raises(PermissionError, match="cannot enumerate holders"),
        ):
            scheduler._reclaim_holders()

    assert list(scheduler.holders_dir.iterdir()) == [holder]
    assert waiter_count(scheduler) == 0


def test_unreadable_waiter_directory_refuses_admission(tmp_path, monkeypatch):
    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60, interactive_slots=0)
    scheduler._ensure_layout()
    unrelated = scheduler.waiters_dir / "keep.txt"
    unrelated.write_text("unrelated")
    original_scandir = os.scandir
    scans = []

    def scandir(path="."):
        if isinstance(path, (str, os.PathLike)) and Path(path) == scheduler.waiters_dir:
            with original_scandir(scheduler.waiters_dir) as entries:
                scans.append([entry.name for entry in entries if entry.name.endswith(".json")])
            raise PermissionError("cannot enumerate waiters")
        return original_scandir(path)

    def unexpected_poll(_interval):
        pytest.fail("An unreadable queue was treated as empty")

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", scandir)
        patch.setattr("lane_scheduler.time.sleep", unexpected_poll)
        with pytest.raises(RuntimeError, match="Cannot read lane scheduler state"):
            scheduler.acquire(lane=LANE_NON_INTERACTIVE)

    assert len(scans) == 1
    assert len(scans[0]) == 1
    assert list(scheduler.waiters_dir.iterdir()) == [unrelated]
    assert holder_count(scheduler) == 0

    ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    try:
        assert list(scheduler.waiters_dir.iterdir()) == [unrelated]
    finally:
        scheduler.release(ticket)


def test_contender_refuses_replaced_control_lock_before_registering(tmp_path, monkeypatch):
    import lane_scheduler

    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60)
    scheduler._ensure_layout()
    blocked = threading.Event()
    queue_mutations = []
    errors = []
    original_flock = lane_scheduler.fcntl.flock
    original_write = scheduler._write_json
    original_unlink = Path.unlink

    def acquire():
        try:
            ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
        except RuntimeError as exc:
            errors.append(exc)
        else:
            scheduler.release(ticket)

    contender = threading.Thread(target=acquire, daemon=True)

    def flock(fd, operation):
        try:
            return original_flock(fd, operation)
        except BlockingIOError:
            if threading.current_thread() is contender:
                blocked.set()
            raise

    def write(path, payload):
        queue_mutations.append(path)
        original_write(path, payload)

    def unlink(path, *args, **kwargs):
        if path.parent in (scheduler.waiters_dir, scheduler.holders_dir):
            queue_mutations.append(path)
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(lane_scheduler.fcntl, "flock", flock)
    monkeypatch.setattr(scheduler, "_write_json", write)
    with scheduler.control_lock_path.open("a+") as original:
        original_flock(original.fileno(), lane_scheduler.fcntl.LOCK_EX)
        contender.start()
        assert blocked.wait(TIMEOUT)
        scheduler.control_lock_path.rename(tmp_path / "retired.lock")
        scheduler.control_lock_path.touch()
    contender.join(TIMEOUT)

    assert not contender.is_alive()
    assert queue_mutations == []
    assert len(errors) == 1
    assert "Lane scheduler control lock changed" in str(errors[0])
    assert waiter_count(scheduler) == holder_count(scheduler) == 0
    assert scheduler.control_lock_path.is_file()


def test_control_lock_refuses_symlink_without_touching_target(tmp_path):
    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60)
    target = tmp_path / "target"
    target.touch()
    os.utime(target, (1, 1))
    scheduler.control_lock_path.symlink_to(target)

    with pytest.raises(OSError):
        scheduler.acquire(lane=LANE_NON_INTERACTIVE)

    assert target.stat().st_mtime == 1
    assert scheduler.control_lock_path.is_symlink()
    assert waiter_count(scheduler) == holder_count(scheduler) == 0


@pytest.mark.parametrize(
    ("failure_stage", "failure_type"),
    [("unlock", OSError), ("close", OSError), ("unlock", KeyboardInterrupt)],
)
def test_control_lock_exit_failure_retires_pending_ticket(
    tmp_path, monkeypatch, failure_stage, failure_type
):
    import builtins

    import lane_scheduler

    scheduler = LaneScheduler(root_dir=tmp_path, stale_seconds=60)
    other = write_holder(scheduler, token="other", lane=LANE_INTERACTIVE)
    failure = failure_type("control lock exit failed")
    original_flock = lane_scheduler.fcntl.flock
    original_path_open = Path.open
    original_unlink = Path.unlink
    holder_handles = []

    def open_path(path, mode="r", *args, **kwargs):
        handle = original_path_open(path, mode, *args, **kwargs)
        if mode == "x+" and path.parent == scheduler.holders_dir:
            holder_handles.append(handle)
        return handle

    def unlink(path, *args, **kwargs):
        if path.parent == scheduler.holders_dir:
            assert not holder_handles[0].closed
        return original_unlink(path, *args, **kwargs)

    def flock(fd, operation):
        if (
            failure_stage == "unlock"
            and operation == lane_scheduler.fcntl.LOCK_UN
            and holder_handles
        ):
            raise failure
        return original_flock(fd, operation)

    class ControlHandle:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self.handle

        def __exit__(self, *exc):
            self.handle.close()
            if holder_handles:
                raise failure

    def open_file(path, *args, **kwargs):
        handle = builtins.open(path, *args, **kwargs)
        return ControlHandle(handle) if path == scheduler.control_lock_path else handle

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_path)
        patch.setattr(Path, "unlink", unlink)
        patch.setattr(lane_scheduler.fcntl, "flock", flock)
        if failure_stage == "close":
            patch.setattr(lane_scheduler, "open", open_file, raising=False)
        with pytest.raises(failure_type) as raised:
            scheduler.acquire(lane=LANE_NON_INTERACTIVE)
        assert raised.value is failure
        assert list(scheduler.holders_dir.iterdir()) == [other]
        assert len(holder_handles) == 1
        assert holder_handles[0].closed
        assert waiter_count(scheduler) == 0

    ticket = scheduler.acquire(lane=LANE_NON_INTERACTIVE)
    try:
        with scheduler._control_lock():
            assert scheduler._reclaim_holders() == (2, 1)
    finally:
        scheduler.release(ticket)
    assert list(scheduler.holders_dir.iterdir()) == [other]
