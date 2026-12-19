from __future__ import annotations

import atexit
import asyncio
import logging
import threading
from dataclasses import dataclass

from agent.graph import NutritionAgent
from ai.gateway import AIGateway
from config.settings import Settings, load_settings
from observability.telemetry import configure_telemetry, log_event
from storage.persistence import Persistence, open_persistence


@dataclass
class ApplicationRuntime:
    settings: Settings
    gateway: AIGateway
    persistence: Persistence
    agent: NutritionAgent
    _closed: bool = False

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self.persistence.close()


_runtime: ApplicationRuntime | None = None
_runtime_loop: asyncio.AbstractEventLoop | None = None
_runtime_lock = asyncio.Lock()
_runtime_guard = threading.Lock()


async def get_runtime() -> ApplicationRuntime:
    global _runtime, _runtime_loop

    if _runtime is not None:
        return _runtime
    async with _runtime_lock:
        if _runtime is not None:
            return _runtime
        settings = load_settings()
        configure_telemetry(settings)
        persistence = await open_persistence(settings)
        try:
            gateway = AIGateway(settings)
            agent = NutritionAgent(settings, gateway, persistence.checkpointer)
        except Exception:
            await persistence.close()
            raise
        _runtime = ApplicationRuntime(settings, gateway, persistence, agent)
        _runtime_loop = asyncio.get_running_loop()
        with _runtime_guard:
            atexit.register(_shutdown_runtime)
        log_event(
            logging.INFO,
            "runtime.initialized",
            provider=settings.ai_provider,
            state_backend=settings.state_backend,
            auth_mode=settings.auth_mode,
            tool_count=len(agent.tools),
        )
        return _runtime


async def reset_runtime_for_tests() -> None:
    global _runtime, _runtime_loop

    runtime = _runtime
    _runtime = None
    _runtime_loop = None
    if runtime is not None:
        await runtime.close()


def _shutdown_runtime() -> None:
    runtime = _runtime
    loop = _runtime_loop
    if runtime is None or loop is None or loop.is_closed():
        return
    try:
        if loop.is_running():
            future = asyncio.run_coroutine_threadsafe(runtime.close(), loop)
            future.result(timeout=5)
        else:
            loop.run_until_complete(runtime.close())
    except Exception as exc:
        log_event(
            logging.WARNING,
            "runtime.shutdown_failed",
            error_type=type(exc).__name__,
        )
