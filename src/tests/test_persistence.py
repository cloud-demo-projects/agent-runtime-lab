import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from config.settings import ConfigurationError, load_settings
from tests import OPENAI_ENV
from storage.persistence import (
    CosmosSessionStore,
    MemorySessionStore,
    SessionAccessDenied,
    open_persistence,
    _require_container_ttl,
)


class CosmosFailure(Exception):
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class FakeCosmosContainer:
    def __init__(self) -> None:
        self.items: dict[tuple[str, str], dict] = {}

    async def read_item(self, item: str, partition_key: str) -> dict:
        value = self.items.get((partition_key, item))
        if value is None:
            raise CosmosFailure(404)
        return dict(value)

    async def create_item(self, body: dict) -> dict:
        key = (body["threadId"], body["id"])
        if key in self.items:
            raise CosmosFailure(409)
        self.items[key] = dict(body)
        return dict(body)

    async def upsert_item(self, body: dict) -> dict:
        self.items[(body["threadId"], body["id"])] = dict(body)
        return dict(body)

    def query_items(
        self,
        query: str,
        parameters: list[dict],
        partition_key: str,
    ):
        if "ORDER BY c.createdAt DESC" not in query:
            raise AssertionError("Message history must use chronological ordering.")
        kind = next(
            parameter["value"]
            for parameter in parameters
            if parameter["name"] == "@kind"
        )

        async def generate():
            matches = [
                dict(item)
                for (thread_id, _), item in self.items.items()
                if thread_id == partition_key and item.get("kind") == kind
            ]
            for item in sorted(
                matches,
                key=lambda value: value["createdAt"],
                reverse=True,
            ):
                yield item

        return generate()


class FakeCosmosClient:
    async def close(self) -> None:
        return None


class PersistenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_checkpoint_retention_requires_expected_container_ttl(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "default TTL"):
            _require_container_ttl(
                {"defaultTtl": -1},
                "agent-checkpoints",
                30 * 24 * 60 * 60,
            )

    async def test_memory_store_is_idempotent_and_isolates_owners(self) -> None:
        store = MemorySessionStore()
        thread_id = await store.ensure_session("user-a", None)
        await store.record_exchange(
            "user-a",
            thread_id,
            "run-one",
            "A goal",
            "A plan",
            {"run_id": "run-one", "meal_plan": "A plan"},
        )
        await store.record_exchange(
            "user-a",
            thread_id,
            "run-one",
            "A goal",
            "A plan",
            {"run_id": "run-one", "meal_plan": "A plan"},
        )

        self.assertEqual(len(await store.list_messages("user-a", thread_id, 10)), 2)
        self.assertEqual(
            await store.get_completed_run("user-a", thread_id, "run-one"),
            {"thread_id": thread_id, "run_id": "run-one", "meal_plan": "A plan"},
        )
        with self.assertRaises(SessionAccessDenied):
            await store.list_messages("user-b", thread_id, 10)

    async def test_cosmos_history_uses_session_partition_and_ttl(self) -> None:
        container = FakeCosmosContainer()
        store = CosmosSessionStore(
            container,
            FakeCosmosClient(),
            None,
            history_ttl_seconds=30 * 24 * 60 * 60,
        )
        thread_id = str(uuid4())
        await store.ensure_session("user-a", thread_id)
        await store.record_exchange(
            "user-a",
            thread_id,
            "run-one",
            "A goal",
            "A plan",
            {"run_id": "run-one", "meal_plan": "A plan"},
        )

        messages = await store.list_messages("user-a", thread_id, 10)
        self.assertEqual([item["role"] for item in messages], ["user", "assistant"])
        self.assertEqual(container.items[(thread_id, "_session")]["ttl"], 2_592_000)
        self.assertEqual(
            container.items[(thread_id, "message:run-one:user")]["ttl"],
            2_592_000,
        )
        self.assertEqual(
            await store.get_completed_run("user-a", thread_id, "run-one"),
            {"run_id": "run-one", "meal_plan": "A plan"},
        )
        with self.assertRaises(SessionAccessDenied):
            await store.list_messages("user-b", thread_id, 10)
        with self.assertRaises(SessionAccessDenied):
            await store.list_messages("user-a", str(uuid4()), 10)

    async def test_memory_backend_opens_without_cosmos_resources(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
                **OPENAI_ENV,
                "STATE_BACKEND": "memory",
            },
            clear=True,
        ):
            settings = load_settings()
        persistence = await open_persistence(settings)
        self.assertIsInstance(persistence.sessions, MemorySessionStore)
        await persistence.close()


@unittest.skipUnless(
    os.getenv("RUN_COSMOS_INTEGRATION") == "1",
    "Set RUN_COSMOS_INTEGRATION=1 with existing Cosmos containers to run.",
)
class CosmosIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cosmos_session_round_trip(self) -> None:
        settings = load_settings()
        persistence = await open_persistence(settings)
        thread_id = str(uuid4())
        try:
            await persistence.sessions.ensure_session("integration-user", thread_id)
            await persistence.sessions.record_exchange(
                "integration-user",
                thread_id,
                str(uuid4()),
                "integration goal",
                "integration answer",
                {"meal_plan": "integration answer"},
            )
            messages = await persistence.sessions.list_messages(
                "integration-user", thread_id, 10
            )
            self.assertEqual(len(messages), 2)
        finally:
            await persistence.close()


if __name__ == "__main__":
    unittest.main()
