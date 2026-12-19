import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import azure.functions as func

import function_app
from agent.graph import AgentRunError
from config.settings import load_settings
from tests import OPENAI_ENV
from storage.persistence import SessionAccessDenied


THREAD_ID = "b71a8f48-58d8-4a32-b165-6e9a1fbe1bf3"


def _json_request(body: bytes, headers: dict[str, str] | None = None) -> func.HttpRequest:
    request_headers = {"Content-Type": "application/json"}
    request_headers.update(headers or {})
    return func.HttpRequest(
        method="POST",
        url="/api/generate_meal_plan",
        headers=request_headers,
        body=body,
    )


def _photo_request(
    image: bytes = b"meal-image",
    mimetype: str = "image/png",
) -> func.HttpRequest:
    boundary = "meal-plan-test-boundary"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="meal.png"\r\n'
        f"Content-Type: {mimetype}\r\n\r\n"
    ).encode() + image + f"\r\n--{boundary}--\r\n".encode()
    return func.HttpRequest(
        method="POST",
        url="/api/analyze_photo",
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
        },
        body=body,
    )


def _track_upload_cleanup(test_case: unittest.TestCase, request: func.HttpRequest) -> None:
    uploaded_file = request.files.get("file")
    if uploaded_file:
        test_case.addCleanup(uploaded_file.stream.close)


def _make_runtime() -> SimpleNamespace:
    async def create_session(owner_id: str, thread_id: str | None) -> str:
        if not owner_id:
            raise AssertionError("Session owner must be authenticated.")
        return thread_id or THREAD_ID

    async def run_agent(
        goal: str,
        purpose: str,
        thread_id: str,
        run_id: str,
    ) -> dict:
        return {
            "run_id": run_id,
            "thread_id": thread_id,
            "goal": goal,
            "purpose": purpose,
            "meal_plan": "A balanced meal plan.",
            "model": "test-model",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 20,
                "estimated_cost_usd": 0.0,
                "model_calls": 1,
                "tool_calls": 0,
            },
        }

    sessions = SimpleNamespace(
        ensure_session=AsyncMock(side_effect=create_session),
        get_completed_run=AsyncMock(return_value=None),
        record_exchange=AsyncMock(),
        list_messages=AsyncMock(return_value=[]),
    )
    persistence = SimpleNamespace(sessions=sessions)
    agent = SimpleNamespace(run=AsyncMock(side_effect=run_agent))
    gateway = SimpleNamespace(analyze_image=AsyncMock(return_value="Meal analysis"))
    return SimpleNamespace(
        settings=load_settings(),
        persistence=persistence,
        agent=agent,
        gateway=gateway,
    )


class FunctionAppContractTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.environment = patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
                "AUTH_MODE": "development",
                "LOCAL_USER_ID": "test-user",
                "STATE_BACKEND": "memory",
                **OPENAI_ENV,
                "AI_MODEL": "test-model",
                "ENABLE_WEB_SEARCH": "false",
                "ALLOWED_ORIGINS": "http://localhost:3000",
            },
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.runtime = _make_runtime()
        self.runtime_mock = AsyncMock(return_value=self.runtime)
        self.runtime_patch = patch.object(
            function_app, "get_runtime", new=self.runtime_mock
        )
        self.runtime_patch.start()
        self.addCleanup(self.runtime_patch.stop)

    async def test_missing_key_logs_reason_but_returns_generic_error(self) -> None:
        with patch.dict(os.environ, {"AI_PROVIDER": "openai", "OPENAI_API_KEY": ""}):
            with self.assertLogs(level="ERROR") as logs:
                response = await function_app.generate_meal_plan_fn(_json_request(b"{}"))

        self.assertEqual(response.status_code, 503)
        self.assertIn("OPENAI_API_KEY", logs.output[0])
        self.assertNotIn(b"OPENAI_API_KEY", response.get_body())
        self.runtime_mock.assert_not_awaited()

    async def test_meal_plan_success_preserves_fields_and_records_history(self) -> None:
        run_id = str(uuid4())
        response = await function_app.generate_meal_plan_fn(
            _json_request(
                b'{"goal":"steady energy","purpose":"lunch"}',
                {"X-Request-ID": run_id},
            )
        )

        payload = json.loads(response.get_body())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["goal"], "steady energy")
        self.assertEqual(payload["purpose"], "lunch")
        self.assertEqual(payload["run_id"], run_id)
        self.assertEqual(payload["thread_id"], THREAD_ID)
        self.assertEqual(response.headers["X-Run-ID"], run_id)
        self.assertEqual(
            response.headers["Access-Control-Allow-Origin"],
            "http://localhost:3000",
        )
        self.runtime.agent.run.assert_awaited_once()
        self.runtime.persistence.sessions.record_exchange.assert_awaited_once()

    async def test_completed_run_is_idempotently_returned(self) -> None:
        cached = {"run_id": "cached-run", "meal_plan": "Previously completed"}
        self.runtime.persistence.sessions.get_completed_run = AsyncMock(
            return_value=cached
        )
        response = await function_app.generate_meal_plan_fn(
            _json_request(
                b'{"goal":"steady energy","purpose":"lunch"}',
                {"X-Request-ID": "51b25a5b-1e9e-4e8d-a5a2-62e973ce9452"},
            )
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(json.loads(response.get_body()), cached)
        self.runtime.agent.run.assert_not_awaited()

    async def test_malformed_json_returns_400(self) -> None:
        response = await function_app.generate_meal_plan_fn(_json_request(b"{"))

        self.assertEqual(response.status_code, 400)
        self.assertEqual(json.loads(response.get_body())["error_code"], "invalid_request")
        self.runtime.agent.run.assert_not_awaited()

    async def test_invalid_request_shape_returns_400(self) -> None:
        response = await function_app.generate_meal_plan_fn(
            _json_request(b'{"goal":" ","purpose":"lunch"}')
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(json.loads(response.get_body())["error_code"], "invalid_request")

    async def test_oversized_request_returns_413_without_running_agent(self) -> None:
        with patch.dict(os.environ, {"MAX_JSON_BYTES": "1"}):
            response = await function_app.generate_meal_plan_fn(_json_request(b"{}"))

        self.assertEqual(response.status_code, 413)
        self.assertEqual(json.loads(response.get_body())["error_code"], "request_too_large")
        self.runtime.agent.run.assert_not_awaited()

    async def test_options_returns_204_with_cors_without_authentication(self) -> None:
        request = func.HttpRequest(
            method="OPTIONS",
            url="/api/generate_meal_plan",
            body=b"",
        )
        response = await function_app.generate_meal_plan_fn(request)

        self.assertEqual(response.status_code, 204)
        self.assertIn("Access-Control-Allow-Methods", response.headers)

    async def test_missing_entra_principal_returns_401_before_runtime_start(self) -> None:
        with patch.dict(os.environ, {"AUTH_MODE": "entra_easy_auth"}):
            response = await function_app.generate_meal_plan_fn(
                _json_request(b'{"goal":"steady energy","purpose":"lunch"}')
            )

        self.assertEqual(response.status_code, 401)
        self.runtime_mock.assert_not_awaited()

    async def test_agent_budget_error_maps_to_429(self) -> None:
        self.runtime.agent.run.side_effect = AgentRunError(
            "cost_budget_exceeded",
            "Agent cost budget exceeded.",
        )
        response = await function_app.generate_meal_plan_fn(
            _json_request(b'{"goal":"steady energy","purpose":"lunch"}')
        )

        payload = json.loads(response.get_body())
        self.assertEqual(response.status_code, 429)
        self.assertEqual(payload["error_code"], "cost_budget_exceeded")

    async def test_other_users_cannot_read_or_reuse_a_thread(self) -> None:
        self.runtime.persistence.sessions.ensure_session.side_effect = (
            SessionAccessDenied("Conversation is not available.")
        )
        response = await function_app.generate_meal_plan_fn(
            _json_request(
                b'{"goal":"steady energy","purpose":"lunch",'
                b'"thread_id":"b71a8f48-58d8-4a32-b165-6e9a1fbe1bf3"}'
            )
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            json.loads(response.get_body())["error_code"],
            "conversation_not_found",
        )
        self.runtime.agent.run.assert_not_awaited()

    async def test_history_route_returns_session_messages(self) -> None:
        expected = [
            {"id": "m1", "role": "user", "content": "Goal: energy"},
            {"id": "m2", "role": "assistant", "content": "A plan"},
        ]
        self.runtime.persistence.sessions.list_messages = AsyncMock(
            return_value=expected
        )
        request = func.HttpRequest(
            method="GET",
            url=f"/api/sessions/{THREAD_ID}/messages",
            params={},
            route_params={"thread_id": THREAD_ID},
            body=b"",
        )

        response = await function_app.get_conversation_messages(request)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(json.loads(response.get_body())["messages"], expected)

    async def test_photo_success_passes_bytes_and_mime_to_gateway(self) -> None:
        image = b"meal-image-bytes"
        request = _photo_request(image)
        _track_upload_cleanup(self, request)
        response = await function_app.analyze_photo(request)

        payload = json.loads(response.get_body())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["analysis"], "Meal analysis")
        self.assertEqual(
            self.runtime.gateway.analyze_image.await_args.args,
            (image, "image/png"),
        )

    async def test_photo_rejects_missing_file_and_unsupported_media_type(self) -> None:
        no_file = func.HttpRequest(
            method="POST",
            url="/api/analyze_photo",
            headers={"Content-Type": "application/json"},
            body=b"{}",
        )
        missing_response = await function_app.analyze_photo(no_file)
        self.assertEqual(missing_response.status_code, 400)

        unsupported = _photo_request(b"not an image", "text/plain")
        _track_upload_cleanup(self, unsupported)
        type_response = await function_app.analyze_photo(unsupported)
        self.assertEqual(type_response.status_code, 415)
        self.runtime.gateway.analyze_image.assert_not_awaited()

    async def test_photo_rejects_upload_over_configured_limit(self) -> None:
        request = _photo_request(b"12345")
        _track_upload_cleanup(self, request)
        with patch.dict(os.environ, {"MAX_IMAGE_BYTES": "4"}):
            response = await function_app.analyze_photo(request)

        self.assertEqual(response.status_code, 413)
        self.runtime.gateway.analyze_image.assert_not_awaited()

    async def test_photo_provider_failure_returns_sanitized_502(self) -> None:
        self.runtime.gateway.analyze_image.side_effect = RuntimeError(
            "provider internal details"
        )
        request = _photo_request()
        _track_upload_cleanup(self, request)
        response = await function_app.analyze_photo(request)

        payload = json.loads(response.get_body())
        self.assertEqual(response.status_code, 502)
        self.assertEqual(payload["error_code"], "analysis_failed")
        self.assertNotIn("provider internal details", response.get_body().decode())
