from __future__ import annotations

import json

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db.models import F

from jobs.models import RetentionProgress
from jobs.retention import PruneResult, prune_job_artifacts, validate_prune_options


class Command(BaseCommand):
    help = (
        "Delete expired intermediate job artifacts (D-09): non-exposed source media of "
        "finished jobs older than VOXHELM_SOURCE_ARTIFACT_RETENTION_SECONDS and extracted "
        "audio of finished jobs. Transcript and speech artifacts are never touched, except "
        "that jobs of a transcription profile with a backstop (ad-analysis-v1: 7 days) lose "
        "every artifact, the objects of remote attempts and a staged upload they still hold once "
        "they finished longer ago than it. Files that remote attempts of other failed jobs "
        "stored are deleted 24 hours after the job failed. Then delete job rows of "
        "terminal jobs finished more than VOXHELM_JOB_METADATA_RETENTION_SECONDS ago (or "
        "past their profile's backstop) that no longer own any artifact, queued deletion "
        "or claimed staged upload. Also drains expired unclaimed/finished-job staged inputs."
    )

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--format",
            choices=("text", "json"),
            default="text",
            help="Use json for one compact batch receipt on stdout, including on partial failure.",
        )
        parser.add_argument(
            "--batch-size",
            type=int,
            default=100,
            help="Maximum rows per phase (four phases plus job metadata).",
        )
        parser.add_argument(
            "--cursor", help="Override the saved cursor with a JSON object; dry runs start at {}."
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="List what would be deleted without deleting anything.",
        )

    def handle(self, *args, **options) -> None:
        del args
        dry_run = bool(options["dry_run"])
        batch_size = options["batch_size"]
        raw_cursor = options["cursor"]
        progress = None
        try:
            cursor = json.loads(raw_cursor) if raw_cursor is not None else {}
            validate_prune_options(batch_size=batch_size, cursor=cursor)
            if not dry_run:
                progress, _ = RetentionProgress.objects.get_or_create(name="job-artifacts")
                if raw_cursor is None:
                    cursor = progress.cursor
            result = prune_job_artifacts(dry_run=dry_run, batch_size=batch_size, cursor=cursor)
        except (ValueError, TypeError) as exc:
            raise CommandError(str(exc)) from exc
        cursor_status = "preview"
        if not dry_run:
            assert progress is not None
            published = RetentionProgress.objects.filter(
                pk=progress.pk, generation=progress.generation
            ).update(cursor=result.next_cursor, generation=F("generation") + 1)
            cursor_status = "saved" if published else "superseded"
        failed = (
            len(result.failed)
            + result.pending_failed
            + result.attempt_prefixes_failed
            + result.staged_failed
        )
        if options["format"] == "json":
            receipt = {
                "mode": "dry-run" if dry_run else "delete",
                "phases": {
                    "artifacts": {
                        "deleted": len(result.deleted),
                        "bytes": sum(artifact.size_bytes for artifact in result.deleted),
                        "refused": len(result.refused),
                        "failed": len(result.failed),
                    },
                    "pending": {
                        "deleted": result.pending_deleted,
                        "refused": result.pending_refused,
                        "failed": result.pending_failed,
                    },
                    "prefixes": {
                        "deleted": result.attempt_prefixes_deleted,
                        "refused": result.attempt_prefixes_refused,
                        "failed": result.attempt_prefixes_failed,
                    },
                    "staged": {
                        "deleted": result.staged_deleted,
                        "refused": result.staged_refused,
                        "failed": result.staged_failed,
                    },
                    "jobs": {"deleted": len(result.jobs_deleted), "refused": 0, "failed": 0},
                },
                "failed": failed,
                "next_cursor": result.next_cursor,
                "cursor_status": cursor_status,
            }
            self.stdout.write(json.dumps(receipt, separators=(",", ":")))
        else:
            if cursor_status == "superseded":
                self.stdout.write(
                    "Shared cursor changed concurrently; this run's continuation was not saved. "
                    "Retry without --cursor to resume the current sweep."
                )
            self.write_text(result, dry_run)
        if failed:
            raise CommandError(
                f"Could not delete {failed} object(s) or attempt prefix(es); "
                "they stay recorded for the next run."
            )

    def write_text(self, result: PruneResult, dry_run: bool) -> None:
        self.stdout.write("Resume cursor: " + json.dumps(result.next_cursor, sort_keys=True))
        verb = "Would delete" if dry_run else "Deleted"
        for artifact in result.deleted:
            self.stdout.write(
                f"{verb} {artifact.kind} artifact {artifact.storage_key} "
                f"({artifact.size_bytes} bytes) of job {artifact.job_id}"
            )
        total_bytes = sum(artifact.size_bytes for artifact in result.deleted)
        self.stdout.write(
            f"{verb} {len(result.deleted)} artifact(s), {total_bytes} bytes "
            f"(source retention {settings.VOXHELM_SOURCE_ARTIFACT_RETENTION_SECONDS}s)."
        )
        for artifact in result.refused:
            self.stdout.write(
                f"Refused {artifact.kind} artifact {artifact.storage_key} of job "
                f"{artifact.job_id}: not a voxhelm-generated job key; left in place."
            )
        if result.pending_refused:
            self.stdout.write(
                f"Refused {result.pending_refused} queued object(s): not voxhelm-generated "
                "job keys; left in place and kept queued."
            )
        if result.pending_deleted or result.pending_failed:
            self.stdout.write(
                f"{verb} {result.pending_deleted} queued replaced object(s)"
                + (f", {result.pending_failed} still pending" if result.pending_failed else "")
                + "."
            )
        if result.attempt_prefixes_deleted or result.attempt_prefixes_failed:
            self.stdout.write(
                f"{verb} {result.attempt_prefixes_deleted} remote attempt prefix(es) of "
                "failed jobs or profile jobs past their backstop"
                + (
                    f", {result.attempt_prefixes_failed} still pending"
                    if result.attempt_prefixes_failed
                    else ""
                )
                + "."
            )
        if result.attempt_prefixes_refused:
            self.stdout.write(
                f"Refused {result.attempt_prefixes_refused} remote attempt prefix(es): they "
                "hold objects outside the job's generated layout; left in place."
            )
        if result.staged_deleted or result.staged_failed:
            self.stdout.write(
                f"{verb} {result.staged_deleted} expired or profile-backstop staged upload(s)"
                + (f", {result.staged_failed} still pending" if result.staged_failed else "")
                + "."
            )
        if result.staged_refused:
            self.stdout.write(
                f"Refused {result.staged_refused} staged upload(s): not voxhelm staged keys; "
                "left in place."
            )
        for job in result.jobs_deleted:
            self.stdout.write(
                f"{verb} {job.state} {job.job_type} job {job.id} of producer {job.producer} "
                f"(finished {(job.finished_at or job.updated_at).isoformat()})"
            )
        retention = settings.VOXHELM_JOB_METADATA_RETENTION_SECONDS
        self.stdout.write(
            f"{verb} {len(result.jobs_deleted)} job row(s) (job metadata retention "
            + (f"{retention}s" if retention else "disabled")
            + ")."
        )
