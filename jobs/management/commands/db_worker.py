from __future__ import annotations

from typing import Any

from django_tasks_db.management.commands.db_worker import Command as DbWorkerCommand

from jobs.recovery import fail_interrupted_tasks, recover_unless_role_is_alive


class Command(DbWorkerCommand):
    """``django_tasks_db``'s worker, after settling what a killed worker left running.

    Takes precedence because ``jobs`` precedes ``django_tasks_db`` in ``INSTALLED_APPS``.
    """

    def handle(self, *, queue_name: str, backend_name: str, **options: Any) -> None:
        recover_unless_role_is_alive(
            "db_worker",
            lambda: fail_interrupted_tasks(
                backend_name=backend_name, queue_names=queue_name.split(",")
            ),
        )
        super().handle(queue_name=queue_name, backend_name=backend_name, **options)
