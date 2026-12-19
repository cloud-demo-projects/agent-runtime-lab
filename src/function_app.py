from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any
from uuid import UUID, uuid4

import azure.functions as func
from pydantic import ValidationError

from agent.graph import AgentRunError
from api.models import ErrorResponse, MealPlanRequest
from app.runtime import get_runtime
from auth.identity import UnauthenticatedError, authenticated_user_id
from config.settings import ConfigurationError, Settings, load_settings
from observability.telemetry import configure_telemetry, log_event, record_exception, span
from storage.persistence import SessionAccessDenied


app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)


def _get_cors_headers() -> dict[str, str]:
    return {
        "Access-Control-Allow-Origin": os.getenv("ALLOWED_ORIGINS", "*"),
        "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type,Authorization,X-Request-ID",
        "Access-Control-Expose-Headers": "X-Run-ID",
        "Access-Control-Max-Age": "86400",
    }


def _cors_response(
    body: str = "",
    status_code: int = 200,
    mimetype: str = "application/json",
    headers: dict[str, str] | None = None,
) -> func.HttpResponse:
    response_headers = _get_cors_headers()
    if headers:
        response_headers.update(headers)
    return func.HttpResponse(
        body=body,
        status_code=status_code,
        mimetype=mimetype,
        headers=response_headers,
    )


def _error_response(
    error_code: str,
    message: str,
    status_code: int,
    run_id: str | None = None,
    thread_id: str | None = None,
) -> func.HttpResponse:
    body = ErrorResponse(
        error=message,
        error_code=error_code,
        run_id=run_id,
        thread_id=thread_id,
    )
    headers = {"X-Run-ID": run_id} if run_id else None
    return _cors_response(
        body.model_dump_json(exclude_none=True),
        status_code=status_code,
        headers=headers,
    )


def _new_run_id(req: func.HttpRequest) -> str:
    supplied = req.headers.get("x-request-id")
    if supplied is None:
        return str(uuid4())
    return str(UUID(supplied))


def _authenticate(req: func.HttpRequest, settings: Settings) -> str:
    return authenticated_user_id(req.headers, settings)


def _configuration_response(
    error: ConfigurationError, run_id: str | None
) -> func.HttpResponse:
    log_event(logging.ERROR, "api.configuration_failed", reason=str(error), run_id=run_id)
    return _error_response(
        "configuration_error",
        "The service is not configured to handle this request.",
        503,
        run_id,
    )


async def _get_runtime_or_none(run_id: str) -> Any | func.HttpResponse:
    try:
        return await get_runtime()
    except ConfigurationError as exc:
        return _configuration_response(exc, run_id)
    except Exception as exc:
        log_event(
            logging.ERROR,
            "runtime.initialization_failed",
            run_id=run_id,
            error_type=type(exc).__name__,
        )
        return _error_response(
            "state_store_unavailable",
            "The agent runtime is temporarily unavailable.",
            503,
            run_id,
        )


def _auth_response(run_id: str | None = None) -> func.HttpResponse:
    return _error_response(
        "unauthorized",
        "An authenticated Entra ID identity is required.",
        401,
        run_id,
    )


def _http_status_for_agent_error(error_code: str) -> int:
    if error_code == "time_budget_exceeded":
        return 504
    if error_code in {
        "step_budget_exceeded",
        "token_budget_exceeded",
        "cost_budget_exceeded",
        "tool_budget_exceeded",
    }:
        return 429
    if error_code == "agent_disabled":
        return 503
    return 502


@app.function_name(name="generate_meal_plan")
@app.route(route="generate_meal_plan", methods=["POST", "OPTIONS"])
async def generate_meal_plan_fn(req: func.HttpRequest) -> func.HttpResponse:
    if req.method == "OPTIONS":
        return _cors_response(status_code=204)

    run_id = None
    try:
        run_id = _new_run_id(req)
    except (ValueError, TypeError):
        return _error_response("invalid_request_id", "X-Request-ID must be a UUID.", 400)

    try:
        settings = load_settings()
        configure_telemetry(settings)
        owner_id = _authenticate(req, settings)
    except UnauthenticatedError:
        return _auth_response(run_id)
    except ConfigurationError as exc:
        return _configuration_response(exc, run_id)

    with span("http.generate_meal_plan", {"run.id": run_id}):
        raw_body = req.get_body() or b""
        if len(raw_body) > settings.max_json_bytes:
            return _error_response(
                "request_too_large",
                "Request body is too large.",
                413,
                run_id,
            )
        try:
            request = MealPlanRequest.model_validate_json(raw_body)
        except (ValidationError, ValueError):
            return _error_response(
                "invalid_request",
                "Provide non-empty goal and purpose strings and an optional UUID thread_id.",
                400,
                run_id,
            )

        runtime = await _get_runtime_or_none(run_id)
        if isinstance(runtime, func.HttpResponse):
            return runtime

        requested_thread_id = (
            str(request.thread_id) if request.thread_id is not None else None
        )
        thread_id: str | None = None
        try:
            thread_id = await runtime.persistence.sessions.ensure_session(
                owner_id,
                requested_thread_id,
            )
            previous = await runtime.persistence.sessions.get_completed_run(
                owner_id,
                thread_id,
                run_id,
            )
            if previous is not None:
                return _cors_response(
                    json.dumps(previous),
                    headers={"X-Run-ID": run_id},
                )

            result = await runtime.agent.run(
                request.goal,
                request.purpose,
                thread_id,
                run_id,
            )
            await runtime.persistence.sessions.record_exchange(
                owner_id,
                thread_id,
                run_id,
                f"Goal: {request.goal}\nPurpose: {request.purpose}",
                result["meal_plan"],
                result,
            )
            return _cors_response(
                json.dumps(result),
                headers={"X-Run-ID": run_id},
            )
        except SessionAccessDenied:
            return _error_response(
                "conversation_not_found",
                "Conversation is not available.",
                404,
                run_id,
            )
        except AgentRunError as exc:
            log_event(
                logging.WARNING,
                "agent.run.rejected",
                run_id=run_id,
                thread_id=thread_id,
                error_code=exc.code,
            )
            return _error_response(
                exc.code,
                str(exc),
                _http_status_for_agent_error(exc.code),
                run_id,
                thread_id,
            )
        except Exception as exc:
            log_event(
                logging.ERROR,
                "agent.run.failed",
                run_id=run_id,
                error_type=type(exc).__name__,
            )
            return _error_response(
                "agent_unavailable",
                "The agent could not complete this request.",
                503,
                run_id,
                thread_id,
            )


@app.function_name(name="get_conversation_messages")
@app.route(
    route="sessions/{thread_id}/messages",
    methods=["GET", "OPTIONS"],
)
async def get_conversation_messages(req: func.HttpRequest) -> func.HttpResponse:
    if req.method == "OPTIONS":
        return _cors_response(status_code=204)

    run_id = None
    try:
        run_id = _new_run_id(req)
    except (ValueError, TypeError):
        return _error_response("invalid_request_id", "X-Request-ID must be a UUID.", 400)

    try:
        settings = load_settings()
        configure_telemetry(settings)
        owner_id = _authenticate(req, settings)
    except UnauthenticatedError:
        return _auth_response(run_id)
    except ConfigurationError as exc:
        return _configuration_response(exc, run_id)

    try:
        thread_id = str(UUID(req.route_params.get("thread_id", "")))
    except (ValueError, TypeError):
        return _error_response("invalid_thread_id", "thread_id must be a UUID.", 400, run_id)

    runtime = await _get_runtime_or_none(run_id)
    if isinstance(runtime, func.HttpResponse):
        return runtime

    try:
        limit = min(100, max(1, int(req.params.get("limit", "50"))))
        messages = await runtime.persistence.sessions.list_messages(
            owner_id,
            thread_id,
            limit,
        )
        return _cors_response(
            json.dumps({"thread_id": thread_id, "messages": messages}),
            headers={"X-Run-ID": run_id},
        )
    except ValueError:
        return _error_response("invalid_limit", "limit must be an integer.", 400, run_id)
    except SessionAccessDenied:
        return _error_response(
            "conversation_not_found",
            "Conversation is not available.",
            404,
            run_id,
        )
    except Exception as exc:
        log_event(
            logging.ERROR,
            "conversation.read_failed",
            run_id=run_id,
            thread_id=thread_id,
            error_type=type(exc).__name__,
        )
        return _error_response(
            "history_unavailable",
            "Conversation history is temporarily unavailable.",
            503,
            run_id,
        )


@app.function_name(name="analyze_photo")
@app.route(route="analyze_photo", methods=["POST", "OPTIONS"])
async def analyze_photo(req: func.HttpRequest) -> func.HttpResponse:
    if req.method == "OPTIONS":
        return _cors_response(status_code=204)

    try:
        run_id = _new_run_id(req)
    except (ValueError, TypeError):
        return _error_response("invalid_request_id", "X-Request-ID must be a UUID.", 400)

    try:
        settings = load_settings()
        configure_telemetry(settings)
        _authenticate(req, settings)
    except UnauthenticatedError:
        return _auth_response(run_id)
    except ConfigurationError as exc:
        return _configuration_response(exc, run_id)

    file = req.files.get("file")
    if not file:
        return _error_response("missing_file", "Upload an image in the file field.", 400, run_id)

    declared_size = getattr(file, "content_length", None)
    if declared_size and declared_size > settings.max_image_bytes:
        return _error_response("image_too_large", "Image exceeds the upload limit.", 413, run_id)

    image_bytes = file.stream.read(settings.max_image_bytes + 1)
    if len(image_bytes) > settings.max_image_bytes:
        return _error_response("image_too_large", "Image exceeds the upload limit.", 413, run_id)

    mimetype = (getattr(file, "mimetype", "") or "").lower()
    if mimetype not in {"image/jpeg", "image/png", "image/gif", "image/webp"}:
        return _error_response("unsupported_media_type", "Upload a JPEG, PNG, GIF, or WebP image.", 415, run_id)

    runtime = await _get_runtime_or_none(run_id)
    if isinstance(runtime, func.HttpResponse):
        return runtime

    with span("http.analyze_photo", {"run.id": run_id, "image.content_type": mimetype}) as current_span:
        try:
            analysis = await asyncio.wait_for(
                runtime.gateway.analyze_image(image_bytes, mimetype),
                timeout=settings.max_agent_seconds,
            )
        except asyncio.TimeoutError as exc:
            record_exception(current_span, exc, "time_budget_exceeded")
            return _error_response("time_budget_exceeded", "Image analysis timed out.", 504, run_id)
        except Exception as exc:
            record_exception(current_span, exc, "vision_provider_error")
            log_event(
                logging.ERROR,
                "image_analysis.failed",
                run_id=run_id,
                provider=settings.ai_provider,
                error_type=type(exc).__name__,
            )
            return _error_response(
                "analysis_failed",
                "Image analysis could not be completed.",
                502,
                run_id,
            )

    return _cors_response(
        json.dumps({"analysis": analysis, "run_id": run_id}),
        headers={"X-Run-ID": run_id},
    )
