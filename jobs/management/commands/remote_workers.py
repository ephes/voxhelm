from __future__ import annotations

from urllib.parse import quote, unquote

from django.core.management.base import BaseCommand, CommandError

from jobs.worker_admin import (
    LIST_LIMIT_DEFAULT,
    LIST_LIMIT_MAX,
    UnknownWorkerError,
    WorkerRow,
    set_worker_enabled,
    worker_overview,
)

HOSTNAME_DISPLAY_MAX = 64


def display_text(value: str, *, max_length: int | None = None) -> str:
    """Make text safe for a terminal: printable, and cut at ``max_length`` if given."""

    if max_length is not None and len(value) > max_length:
        value = value[:max_length] + "…"
    if not value.isprintable():
        return ascii(value)
    return value or "-"


def format_age(seconds: int | None) -> str:
    if seconds is None:
        return "never"
    if seconds < 120:
        return f"{seconds}s ago"
    if seconds < 7200:
        return f"{seconds // 60}m ago"
    if seconds < 172800:
        return f"{seconds // 3600}h ago"
    return f"{seconds // 86400}d ago"


def format_row(row: WorkerRow) -> str:
    parts = [
        f"{display_text(row.worker_id)}",
        f"status={row.status}",
        f"enabled={'yes' if row.enabled else 'no'}",
        f"host={display_text(row.hostname, max_length=HOSTNAME_DISPLAY_MAX)}",
        f"last_seen={format_age(row.last_seen_age_seconds)}",
        f"running={row.running}/{row.concurrency}",
    ]
    if row.expired_leases:
        parts.append(f"expired_leases={row.expired_leases}")
    parts.extend(
        [
            f"succeeded_24h={row.succeeded_24h}",
            f"failed_24h={row.failed_24h}",
            f"token={'configured' if row.token_configured else 'missing'}",
        ]
    )
    return "  ".join(parts)


class Command(BaseCommand):
    help = (
        "Show remote transcription workers, or enable/disable one. Disabling blocks new "
        "worker heartbeats and claims (HTTP 403); leases the worker already holds stay "
        "valid until the job finishes or the lease expires. Tokens are never printed."
    )

    def add_arguments(self, parser) -> None:
        subcommands = parser.add_subparsers(dest="action", required=True)
        list_parser = subcommands.add_parser(
            "list", help="List workers with status, running leases and 24 h job outcomes."
        )
        list_parser.add_argument(
            "--limit",
            type=int,
            default=LIST_LIMIT_DEFAULT,
            help=f"Maximum workers to show (1-{LIST_LIMIT_MAX}, default {LIST_LIMIT_DEFAULT}).",
        )
        list_parser.add_argument("--after", help="Continue after the percent-encoded worker ID.")
        for action, verb in (("disable", "Disable"), ("enable", "Enable")):
            action_parser = subcommands.add_parser(action, help=f"{verb} one worker.")
            action_parser.add_argument("worker_id")

    def handle(self, *args, **options) -> None:
        del args
        action = options["action"]
        if action == "list":
            limit = options["limit"]
            if not 1 <= limit <= LIST_LIMIT_MAX:
                raise CommandError(f"--limit must be between 1 and {LIST_LIMIT_MAX}.")
            self.handle_list(limit=limit, after=options["after"])
            return
        self.handle_toggle(options["worker_id"], enabled=action == "enable")

    def handle_list(self, *, limit: int, after: str | None) -> None:
        overview = worker_overview(limit=limit, after=unquote(after) if after is not None else None)
        self.stdout.write(
            f"Remote workers: {overview.total} known or configured; stale after "
            f"{overview.stale_after_seconds}s without a worker heartbeat "
            "(busy workers send job heartbeats only). 24 h counts are final outcomes; "
            "retried attempts are not attributed to a worker."
        )
        for row in overview.rows:
            self.stdout.write(format_row(row))
        if not overview.rows:
            self.stdout.write(
                "No workers after this cursor." if after is not None else "No workers."
            )
        if overview.remaining:
            cursor = quote(overview.rows[-1].worker_id, safe="")
            self.stdout.write(
                f"... {overview.remaining} more. Continue with: "
                f"python manage.py remote_workers list --limit {limit} --after={cursor}"
            )

    def handle_toggle(self, worker_id: str, *, enabled: bool) -> None:
        try:
            result = set_worker_enabled(worker_id, enabled=enabled)
        except UnknownWorkerError as exc:
            raise CommandError(
                f"Unknown worker {display_text(worker_id)}: no worker row and no token in "
                "VOXHELM_WORKER_TOKENS."
            ) from exc
        name = display_text(worker_id)
        state = "enabled" if enabled else "disabled"
        if result.changed:
            self.stdout.write(f"Worker {name} {state}.")
        elif result.row_exists:
            self.stdout.write(f"Worker {name} was already {state}; nothing changed.")
        else:
            self.stdout.write(
                f"Worker {name} has not sent a heartbeat yet and is enabled; nothing changed."
            )
        if not result.token_configured:
            self.stdout.write(
                f"VOXHELM_WORKER_TOKENS has no token for {name}: every request of this worker "
                "gets HTTP 401 whatever its enabled flag says, so it can neither heartbeat, "
                "claim nor settle leases."
            )
        elif enabled:
            self.stdout.write("It may send worker heartbeats and claim jobs.")
        else:
            self.stdout.write(
                "Its worker heartbeats and claims get HTTP 403. It may still heartbeat, "
                "complete or fail the jobs it holds; disabling never revokes a lease."
            )
        if not enabled:
            self.stdout.write(f"Running leases kept: {result.running}.")
