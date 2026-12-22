"""ASGI lifespan: settle interrupted direct transcriptions before serving requests."""

from __future__ import annotations

from asgiref.sync import sync_to_async
from django.db import connection

from config.body_limit import ASGIApp, Receive, Scope, Send


def recover_direct_transcriptions() -> None:
    from jobs.recovery import fail_interrupted_direct_transcriptions, recover_unless_role_is_alive

    try:
        recover_unless_role_is_alive("server", fail_interrupted_direct_transcriptions)
    finally:
        connection.close()


class StartupRecoveryMiddleware:
    """Answer the server's lifespan events, which Django's ASGI handler does not know."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "lifespan":
            await self.app(scope, receive, send)
            return
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                await sync_to_async(recover_direct_transcriptions)()
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
