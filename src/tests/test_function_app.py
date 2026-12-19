import base64
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import azure.functions as func

import function_app
from shared import agentic_health


def _json_request(body: bytes) -> func.HttpRequest:
    return func.HttpRequest(
        method="POST",
        url="/api/generate_meal_plan",
        headers={"Content-Type": "application/json"},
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


def _body(response: func.HttpResponse) -> dict:
    return json.loads(response.get_body())


def _track_upload_cleanup(test_case: unittest.TestCase, request: func.HttpRequest) -> None:
    uploaded_file = request.files.get("file")
    if uploaded_file:
        test_case.addCleanup(uploaded_file.stream.close)


class FunctionAppContractTests(unittest.TestCase):
    def test_meal_plan_success_preserves_response_fields(self) -> None:
        expected = {
            "goal": "steady energy",
            "purpose": "lunch",
            "meal_plan": "A balanced meal",
            "model": "TestModel",
        }
        with patch.object(function_app, "generate_meal_plan", return_value=expected):
            response = function_app.generate_meal_plan_fn(
                _json_request(b'{"goal":"steady energy","purpose":"lunch"}')
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(_body(response), expected)
        self.assertEqual(
            response.headers["Access-Control-Allow-Origin"],
            function_app._get_cors_headers()["Access-Control-Allow-Origin"],
        )

    def test_malformed_meal_plan_json_returns_400(self) -> None:
        response = function_app.generate_meal_plan_fn(_json_request(b"{"))

        self.assertEqual(response.status_code, 400)
        self.assertEqual(_body(response), {"error": "Invalid JSON payload"})
        self.assertIn("Access-Control-Allow-Origin", response.headers)

    def test_invalid_meal_plan_request_shape_returns_400(self) -> None:
        invalid_requests = (
            (b"[]", {"error": "Request JSON must be an object"}),
            (
                b'{"goal":"steady energy"}',
                {"error": "goal and purpose must be non-empty strings"},
            ),
            (
                b'{"goal":12,"purpose":"lunch"}',
                {"error": "goal and purpose must be non-empty strings"},
            ),
        )
        for payload, expected_body in invalid_requests:
            with self.subTest(payload=payload):
                with patch.object(function_app, "generate_meal_plan") as generate:
                    response = function_app.generate_meal_plan_fn(_json_request(payload))

                self.assertEqual(response.status_code, 400)
                self.assertEqual(_body(response), expected_body)
                generate.assert_not_called()

    def test_oversized_meal_plan_body_returns_413_without_running_agent(self) -> None:
        with (
            patch.object(function_app, "MAX_JSON_BYTES", 1),
            patch.object(function_app, "generate_meal_plan") as generate,
        ):
            response = function_app.generate_meal_plan_fn(_json_request(b"{}"))

        self.assertEqual(response.status_code, 413)
        self.assertEqual(_body(response), {"error": "Request body too large"})
        generate.assert_not_called()

    def test_options_requests_return_204_with_cors(self) -> None:
        request = func.HttpRequest(
            method="OPTIONS",
            url="/api/generate_meal_plan",
            body=b"",
        )

        response = function_app.generate_meal_plan_fn(request)

        self.assertEqual(response.status_code, 204)
        self.assertIn("Access-Control-Allow-Methods", response.headers)

    def test_agent_failure_is_returned_as_an_error_payload(self) -> None:
        class TestModel:
            pass

        agent = SimpleNamespace(run=Mock(side_effect=RuntimeError("provider unavailable")))
        with (
            patch.object(agentic_health, "get_llm", return_value=TestModel()),
            patch.object(agentic_health, "build_tools", return_value=[object()]),
            patch.object(agentic_health, "_get_agent", return_value=agent),
        ):
            result = agentic_health.generate_meal_plan("steady energy", "lunch")

        self.assertEqual(
            result,
            {
                "goal": "steady energy",
                "purpose": "lunch",
                "error": "provider unavailable",
                "model": "TestModel",
            },
        )

    def test_meal_plan_route_keeps_agent_error_payload_at_http_200(self) -> None:
        result = {
            "goal": "steady energy",
            "purpose": "lunch",
            "error": "provider unavailable",
            "model": "TestModel",
        }
        with patch.object(function_app, "generate_meal_plan", return_value=result):
            response = function_app.generate_meal_plan_fn(
                _json_request(b'{"goal":"steady energy","purpose":"lunch"}')
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(_body(response), result)

    def test_web_search_can_be_disabled_without_constructing_a_search_tool(self) -> None:
        with patch.object(agentic_health, "ENABLE_WEB_SEARCH", False):
            self.assertEqual(agentic_health.build_tools(), [])

    def test_photo_success_sends_uploaded_bytes_and_resolved_model(self) -> None:
        image = b"meal-image-bytes"
        create = Mock(
            return_value=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Meal analysis"))]
            )
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with patch.object(
            function_app,
            "_resolve_image_client",
            return_value=(client, "test-vision-model"),
        ):
            request = _photo_request(image)
            _track_upload_cleanup(self, request)
            response = function_app.analyze_photo(request)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(_body(response), {"analysis": "Meal analysis"})
        create.assert_called_once()
        call = create.call_args.kwargs
        self.assertEqual(call["model"], "test-vision-model")
        image_url = call["messages"][1]["content"][1]["image_url"]
        self.assertEqual(
            image_url,
            f"data:image/png;base64,{base64.b64encode(image).decode()}",
        )

    def test_photo_without_file_returns_400(self) -> None:
        request = func.HttpRequest(
            method="POST",
            url="/api/analyze_photo",
            headers={"Content-Type": "application/json"},
            body=b"{}",
        )

        response = function_app.analyze_photo(request)

        self.assertEqual(response.status_code, 400)
        self.assertEqual(_body(response), {"error": "No file uploaded"})

    def test_photo_rejects_non_image_upload(self) -> None:
        request = _photo_request(b"not-an-image", "text/plain")
        _track_upload_cleanup(self, request)
        response = function_app.analyze_photo(request)

        self.assertEqual(response.status_code, 415)
        self.assertIn("Access-Control-Allow-Origin", response.headers)

    def test_photo_rejects_upload_over_configured_limit(self) -> None:
        with (
            patch.object(function_app, "MAX_IMAGE_BYTES", 4),
            patch.object(function_app, "_resolve_image_client") as resolve_client,
        ):
            request = _photo_request(b"12345")
            _track_upload_cleanup(self, request)
            response = function_app.analyze_photo(request)

        self.assertEqual(response.status_code, 413)
        resolve_client.assert_not_called()

    def test_photo_provider_failure_returns_500_error_payload(self) -> None:
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=Mock(side_effect=RuntimeError("provider unavailable"))
                )
            )
        )
        with patch.object(
            function_app,
            "_resolve_image_client",
            return_value=(client, "test-vision-model"),
        ):
            request = _photo_request()
            _track_upload_cleanup(self, request)
            response = function_app.analyze_photo(request)

        self.assertEqual(response.status_code, 500)
        body = _body(response)
        self.assertEqual(body["error"], "Analysis failed. Check API quota or try offline mode.")
        self.assertEqual(body["details"], "provider unavailable")


if __name__ == "__main__":
    unittest.main()
