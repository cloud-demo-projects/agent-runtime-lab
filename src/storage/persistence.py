from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol
from uuid import uuid4

from config.settings import ConfigurationError, Settings


class SessionAccessDenied(Exception):
    pass


class SessionStore(Protocol):
    async def ensure_session(self, owner_id: str, thread_id: str | None) -> str: ...

    async def get_completed_run(
        self, owner_id: str, thread_id: str, run_id: str
    ) -> dict[str, Any] | None: ...

    async def record_exchange(
        self,
        owner_id: str,
        thread_id: str,
        run_id: str,
        user_text: str,
        assistant_text: str,
        metadata: dict[str, Any],
    ) -> None: ...

    async def list_messages(
        self, owner_id: str, thread_id: str, limit: int
    ) -> list[dict[str, Any]]: ...


class MemorySessionStore:
    def __init__(self) -> None:
        self._owners: dict[str, str] = {}
        self._messages: dict[str, list[dict[str, Any]]] = {}
        self._runs: dict[tuple[str, str], dict[str, Any]] = {}
        self._lock = asyncio.Lock()

    async def ensure_session(self, owner_id: str, thread_id: str | None) -> str:
        session_id = thread_id or str(uuid4())
        async with self._lock:
            owner = self._owners.get(session_id)
            if owner is not None and owner != owner_id:
                raise SessionAccessDenied("Conversation is not available.")
            self._owners[session_id] = owner_id
        return session_id

    async def get_completed_run(
        self, owner_id: str, thread_id: str, run_id: str
    ) -> dict[str, Any] | None:
        self._verify_owner(owner_id, thread_id)
        return self._runs.get((thread_id, run_id))

    async def record_exchange(
        self,
        owner_id: str,
        thread_id: str,
        run_id: str,
        user_text: str,
        assistant_text: str,
        metadata: dict[str, Any],
    ) -> None:
        self._verify_owner(owner_id, thread_id)
        now = _timestamp()
        messages = self._messages.setdefault(thread_id, [])
        for role, content in (("user", user_text), ("assistant", assistant_text)):
            message_id = f"{run_id}:{role}"
            if not any(item["id"] == message_id for item in messages):
                messages.append(
                    {
                        "id": message_id,
                        "thread_id": thread_id,
                        "run_id": run_id,
                        "role": role,
                        "content": content,
                        "created_at": now,
                    }
                )
        self._runs[(thread_id, run_id)] = {
            "thread_id": thread_id,
            "run_id": run_id,
            **metadata,
        }

    async def list_messages(
        self, owner_id: str, thread_id: str, limit: int
    ) -> list[dict[str, Any]]:
        self._verify_owner(owner_id, thread_id)
        messages = self._messages.get(thread_id, [])
        return [dict(message) for message in messages[-limit:]]

    def _verify_owner(self, owner_id: str, thread_id: str) -> None:
        if self._owners.get(thread_id) != owner_id:
            raise SessionAccessDenied("Conversation is not available.")

    async def close(self) -> None:
        return None


class CosmosSessionStore:
    def __init__(
        self,
        container: Any,
        client: Any,
        credential: Any,
        history_ttl_seconds: int,
    ) -> None:
        self._container = container
        self._client = client
        self._credential = credential
        self._history_ttl_seconds = history_ttl_seconds

    async def ensure_session(self, owner_id: str, thread_id: str | None) -> str:
        session_id = thread_id or str(uuid4())
        try:
            session = await self._container.read_item(
                item="_session", partition_key=session_id
            )
        except Exception as exc:
            if not _is_not_found(exc):
                raise
            try:
                await self._container.create_item(
                    {
                        "id": "_session",
                        "threadId": session_id,
                        "ownerId": owner_id,
                        "kind": "session",
                        "createdAt": _timestamp(),
                        "ttl": self._history_ttl_seconds,
                    }
                )
            except Exception as create_exc:
                if not _is_conflict(create_exc):
                    raise
                session = await self._container.read_item(
                    item="_session", partition_key=session_id
                )
            else:
                return session_id

        if session.get("ownerId") != owner_id:
            raise SessionAccessDenied("Conversation is not available.")
        return session_id

    async def get_completed_run(
        self, owner_id: str, thread_id: str, run_id: str
    ) -> dict[str, Any] | None:
        await self._verify_owner(owner_id, thread_id)
        try:
            item = await self._container.read_item(
                item=f"run:{run_id}", partition_key=thread_id
            )
        except Exception as exc:
            if _is_not_found(exc):
                return None
            raise
        return item.get("response")

    async def record_exchange(
        self,
        owner_id: str,
        thread_id: str,
        run_id: str,
        user_text: str,
        assistant_text: str,
        metadata: dict[str, Any],
    ) -> None:
        await self._verify_owner(owner_id, thread_id)
        first_message_time = datetime.now(timezone.utc)
        items = [
            {
                "id": f"message:{run_id}:user",
                "threadId": thread_id,
                "ownerId": owner_id,
                "kind": "message",
                "runId": run_id,
                "role": "user",
                "content": user_text,
                "createdAt": first_message_time.isoformat(),
                "ttl": self._history_ttl_seconds,
            },
            {
                "id": f"message:{run_id}:assistant",
                "threadId": thread_id,
                "ownerId": owner_id,
                "kind": "message",
                "runId": run_id,
                "role": "assistant",
                "content": assistant_text,
                "createdAt": (
                    first_message_time + timedelta(microseconds=1)
                ).isoformat(),
                "ttl": self._history_ttl_seconds,
            },
        ]
        for item in items:
            await self._container.upsert_item(item)
        await self._container.upsert_item(
            {
                "id": f"run:{run_id}",
                "threadId": thread_id,
                "ownerId": owner_id,
                "kind": "run",
                "response": metadata,
                "createdAt": _timestamp(),
                "ttl": self._history_ttl_seconds,
            }
        )

    async def list_messages(
        self, owner_id: str, thread_id: str, limit: int
    ) -> list[dict[str, Any]]:
        await self._verify_owner(owner_id, thread_id)
        bounded_limit = max(1, min(limit, 100))
        query = (
            f"SELECT TOP {bounded_limit} c.id, c.threadId, c.runId, "
            "c.role, c.content, c.createdAt FROM c "
            "WHERE c.kind = @kind ORDER BY c.createdAt DESC"
        )
        items = self._container.query_items(
            query=query,
            parameters=[{"name": "@kind", "value": "message"}],
            partition_key=thread_id,
        )
        messages = [item async for item in items]
        messages.reverse()
        return [
            {
                "id": item["id"],
                "thread_id": item["threadId"],
                "run_id": item["runId"],
                "role": item["role"],
                "content": item["content"],
                "created_at": item["createdAt"],
            }
            for item in messages
        ]

    async def _verify_owner(self, owner_id: str, thread_id: str) -> None:
        try:
            session = await self._container.read_item(
                item="_session", partition_key=thread_id
            )
        except Exception as exc:
            if _is_not_found(exc):
                raise SessionAccessDenied("Conversation is not available.") from exc
            raise
        if session.get("ownerId") != owner_id:
            raise SessionAccessDenied("Conversation is not available.")

    async def close(self) -> None:
        await self._client.close()
        if self._credential is not None:
            await self._credential.close()


@dataclass
class Persistence:
    checkpointer: Any
    sessions: SessionStore
    _checkpointer_context: Any = None

    async def close(self) -> None:
        await self.sessions.close()
        if self._checkpointer_context is not None:
            await self._checkpointer_context.__aexit__(None, None, None)


async def open_persistence(settings: Settings) -> Persistence:
    from langgraph.checkpoint.memory import InMemorySaver

    if settings.state_backend == "memory":
        return Persistence(InMemorySaver(), MemorySessionStore())

    from azure.cosmos.aio import CosmosClient
    from azure.identity.aio import DefaultAzureCredential
    from langchain_azure_cosmosdb import CosmosDBSaver

    credential: Any = settings.cosmos_key
    async_credential = None
    if not credential:
        async_credential = DefaultAzureCredential()
        credential = async_credential
    client = CosmosClient(
        settings.cosmos_endpoint,
        credential=credential,
        retry_total=9,
        retry_on_status_codes=[429],
        retry_backoff_max=30,
    )
    try:
        database = client.get_database_client(settings.cosmos_database)
        checkpoints = database.get_container_client(
            settings.cosmos_checkpoints_container
        )
        history = database.get_container_client(settings.cosmos_history_container)
        checkpoint_properties = await checkpoints.read()
        history_properties = await history.read()
        _require_container_ttl(
            checkpoint_properties,
            settings.cosmos_checkpoints_container,
            settings.history_ttl_seconds,
        )
        _require_container_ttl(
            history_properties,
            settings.cosmos_history_container,
            settings.history_ttl_seconds,
        )
        sessions = CosmosSessionStore(
            history,
            client,
            async_credential,
            settings.history_ttl_seconds,
        )
    except Exception:
        await client.close()
        if async_credential is not None:
            await async_credential.close()
        raise
    return Persistence(CosmosDBSaver(checkpoints), sessions)


def _is_not_found(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 404


def _is_conflict(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 409


def _require_container_ttl(
    properties: dict[str, Any],
    container_name: str,
    expected_ttl: int,
) -> None:
    if properties.get("defaultTtl") != expected_ttl:
        raise ConfigurationError(
            f"Cosmos container {container_name} must have default TTL "
            f"{expected_ttl} seconds."
        )


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()
