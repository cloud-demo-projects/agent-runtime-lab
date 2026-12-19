# Nutrition Agent

Nutrition Agent is a Python 3.11 Azure Functions API that generates meal plans,
analyzes food photos, and retrieves conversation history. It uses **OpenAI**
(`gpt-4o-mini` by default) or **Azure OpenAI** for inference, including when
you run the Functions host locally.

![alt text](mermaid-diagram1.png)

![alt text](image.png)

## Technical overview

The [HTTP handlers](src/function_app.py) authenticate callers and validate
requests. The [application runtime](src/app/runtime.py) initializes the agent,
model gateway, and storage on first use and reuses them across requests.

```mermaid
flowchart TD
    API[Azure Functions HTTP API] --> Runtime[Application runtime]
    Runtime --> Agent[LangGraph meal planning]
    Runtime --> Photo[Photo analysis]
    Runtime --> History[Conversation history]
    Agent <-->|Optional tool calls| Search[Web search via DDGS]
    Agent --> Gateway[LangChain model gateway]
    Photo --> Gateway
    Gateway --> Provider[OpenAI or Azure OpenAI]
    Agent <-->|Checkpoints| State[In-memory storage or Azure Cosmos DB]
    History --> State
    Runtime --> Traces[OpenTelemetry]
    Traces --> Insights[Application Insights or console]
```

| Request | Execution path |
| --- | --- |
| Generate a meal plan | The API checks thread ownership and looks for a completed run. Otherwise, the [LangGraph agent](src/agent/graph.py) calls the model and any permitted tools, then the API saves the exchange. |
| Analyze a photo | The [model gateway](src/ai/gateway.py) sends the image directly to the configured vision model, bypassing the agent loop. |
| Read conversation history | The [storage adapter](src/storage/persistence.py) returns messages for the caller's thread without calling a model. |

### Meal planning workflow

The model can request web searches when enabled. The agent passes tool results
back to the model until it produces a final answer or reaches a limit on time,
steps, tool calls, tokens, or estimated cost. LangGraph checkpoints preserve
conversation context between requests in the same thread.

![Meal planning loop with tool calls, budget checks, and exit paths](image.png)

## Source layout

```text
src/
  function_app.py       Azure Functions routes and HTTP contracts
  agent/                LangGraph workflow, budgets, and tool loop
  ai/                   OpenAI and Azure OpenAI gateway
  api/                  Request/response models
  app/                  Runtime lifecycle and dependency initialization
  auth/                 EasyAuth principal validation
  config/               Environment settings and validation
  evaluations/           Evaluation cases and offline/live runner
  observability/         Structured logs and OpenTelemetry helpers
  storage/               Memory and Cosmos persistence adapters
  tests/                 Unit and HTTP contract tests
```

## HTTP API

The Azure Functions host uses its default `/api` route prefix. Production
endpoints expect EasyAuth to authenticate the caller; development mode uses a
fixed local identity and in-memory state.

### `POST /api/generate_meal_plan`

Request:

```json
{
  "goal": "steady energy",
  "purpose": "lunch",
  "thread_id": "optional UUID"
}
```

`goal` and `purpose` are required non-empty strings. The response includes
`meal_plan`, `model`, `run_id`, `thread_id`, and token/cost usage estimates.
To retry a completed request without another model call, reuse both the
`thread_id` and the UUID supplied in the original `X-Request-ID` header.
Invalid JSON and request IDs return HTTP 400; oversized bodies return HTTP 413.
Agent budget exhaustion returns HTTP 429 or 504, provider errors return HTTP
502, and unavailable runtime/state returns HTTP 503.

### `GET /api/sessions/{thread_id}/messages`

Returns up to 100 messages from the authenticated user's conversation. An
unknown or other user's thread returns HTTP 404. The optional `limit` query
parameter defaults to 50.

### `POST /api/analyze_photo`

Send `multipart/form-data` with an image in the `file` field. JPEG, PNG, GIF,
and WebP are accepted; the default maximum image size is 4 MiB. The response
contains `analysis` and `run_id`.

All routes support `OPTIONS`. Set `ALLOWED_ORIGINS` to a comma-free allowed
origin value (default `*`).

## Local development

From `src/`, install requirements and start the Functions host. Configure
`local.settings.json` using `sample.local.settings.json` as a template. The
sample uses OpenAI with development authentication, in-memory state, and
web search disabled. Set `OPENAI_API_KEY` and verify the sample's token rates
for your model before starting. For Azure OpenAI, set `AI_PROVIDER` to
`azure_openai` and configure the deployment, credentials, and rates described below.

```powershell
python -m pip install -r requirements.txt
func start
```

If a request returns HTTP 503 with `configuration_error`, check the
`reason` field in the host's `api.configuration_failed` log entry.
The host can report a successful invocation even when the handler returns 503.

Run unit/contract tests and validate the evaluation dataset from `src/`:

```powershell
python -m unittest discover -s tests -v
python -m evaluations.runner
```

The offline evaluation runner validates the versioned dataset. To exercise
configured model output, use `python -m evaluations.runner --live`; it runs at
most 10 cases and enforces `--max-cost-usd` as a per-case ceiling. Live
evaluation requires a working provider and valid cloud-provider pricing
settings.

## Provider and agent configuration

- `AI_PROVIDER`: `openai` (default) or `azure_openai`.
- `AI_MODEL`: optional explicit model/deployment name. Otherwise use
  `OPENAI_MODEL` or `AZURE_OPENAI_DEPLOYMENT`.
- `AI_VISION_MODEL`: optional vision-capable model/deployment for photo
  analysis and defaults to `AI_MODEL`.
- OpenAI: `OPENAI_API_KEY`.
- Azure OpenAI: `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, and
  `AZURE_OPENAI_API_VERSION`.
- For paid providers, set both `AI_INPUT_COST_PER_MILLION_TOKENS` and
  `AI_OUTPUT_COST_PER_MILLION_TOKENS` to the selected model's rates.
- `AI_COST_BUDGET_USD`, `MAX_AGENT_SECONDS`, `MAX_AGENT_STEPS`,
  `MAX_AGENT_TOKENS`, `MAX_COMPLETION_TOKENS`, `MAX_TOOL_CALLS`,
  `MAX_TOOL_TIMEOUT_SECONDS`, and `MAX_CONTEXT_MESSAGES` limit each run.
- Web search is disabled by default. To enable it, set
  `ENABLE_WEB_SEARCH=true` and allow `web_search` in `ALLOWED_TOOLS`.

Token and cost preflight checks use estimated input-token counts; actual
provider usage is checked after each model response and reported when
available. They are operational limits, not exact billing guarantees.

## Production identity, persistence, and telemetry

Set `AUTH_MODE=entra_easy_auth`, enable Microsoft Entra authentication (EasyAuth)
on the Function App, and configure the platform to reject unauthenticated
requests before they reach the Functions host. The application reads the
platform-provided `x-ms-client-principal`; do not expose a bypass path that lets
clients forge this header.

Set `STATE_BACKEND=cosmos` and `COSMOS_ENDPOINT`. `COSMOS_KEY` is optional;
without it the application uses `DefaultAzureCredential` (prefer the Function
App managed identity). The application verifies existing resources and does
not create Azure resources:

- Database `COSMOS_DATABASE` (default `nutrition-agent`).
- Checkpoint container `COSMOS_CHECKPOINTS_CONTAINER` (default
  `agent-checkpoints`), partition key `/partition_key`, default TTL equal to
  `CHAT_HISTORY_TTL_SECONDS`.
- History container `COSMOS_HISTORY_CONTAINER` (default
  `conversation-history`), partition key `/threadId`, default TTL equal to
  `CHAT_HISTORY_TTL_SECONDS`. Checkpoints, history, sessions, and idempotency
  records therefore share the configured retention period (30 days by default).
  Runtime startup validates both container TTL settings and fails fast if they
  do not match.

Grant the managed identity least-privilege Cosmos data-plane access. Configure
`APPLICATIONINSIGHTS_CONNECTION_STRING` to export traces, or enable
`OTEL_CONSOLE_EXPORTER` for local trace output. Structured logs contain run
identifiers, usage, outcomes, and error types; prompts and image bytes are not
included.

## CI

GitHub Actions installs `src/requirements.txt`, runs the unit/contract suite,
and validates the offline evaluation dataset on pushes and pull requests.
Cosmos integration tests are opt-in with `RUN_COSMOS_INTEGRATION=1` and require
pre-created test containers.
