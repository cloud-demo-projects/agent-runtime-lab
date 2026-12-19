# Agent Modernization Plan

> **Implementation status:** All six application-code phases are implemented
> in `src/`. Unit/contract tests and offline evaluation are being validated.
> Production Azure setup remains an operator task: configure EasyAuth, create
> Cosmos containers with the documented partition keys/TTL, assign data-plane
> permissions, and supply provider pricing/credentials. No Azure resources were
> provisioned as part of this work.

## Goal

Modernize the nutrition assistant in `src/` while preserving its existing HTTP API and supporting reliable, observable, and testable agent runs. Keep Azure Functions as the API host; introduce agent infrastructure incrementally rather than replacing the application wholesale.

## Recommended target architecture

- **Orchestration:** Use LangGraph for the single-agent workflow. Its explicit graph state and checkpoint interfaces directly support the requested pause/resume and recovery behavior. Keep the graph small; do not introduce multi-agent routing unless product requirements call for it.
- **AI gateway:** Add an application-owned provider interface and configuration layer for the existing Azure OpenAI, OpenAI, and Ollama providers. Resolve the provider/model explicitly at startup or per request. Report provider failures rather than silently switching providers after arbitrary errors.
- **State:** Identify conversations by an opaque `thread_id`, scoped to an authenticated user. Use Azure Cosmos DB for durable graph checkpoints and a separate history store/container for user-visible messages. Partition session data by `thread_id` to keep session reads targeted. Keep a test/in-memory adapter for unit tests; use Cosmos DB Emulator or a dedicated test account for persistence integration tests.
- **Tools:** Replace ad-hoc LangChain tool wiring with a typed tool registry. Start with nutrition web search; give tools explicit input/output schemas, timeouts, and permissions. Web search should be independently disableable and must not be required for a basic response unless the workflow explicitly needs it.
- **Telemetry and budgets:** Emit structured logs and distributed traces with a request/run ID and spans for model calls, graph nodes, and tool calls. Enforce per-run time, iteration, token, cost, and tool-call budgets before continuing execution.
- **Evaluation:** Maintain a versioned set of representative nutrition prompts and expected criteria. Run deterministic unit tests on every change and model-backed evaluations on demand or in CI where credentials and cost controls permit.

> **Identity prerequisite:** The current Function App allows anonymous requests. Add authentication and enforce ownership checks before exposing persistent per-user conversations; do not treat a client-supplied `thread_id` as authorization.

## Phased implementation

### Phase 1 — Baseline and contracts (implemented)

- Capture existing request/response behavior for `generate_meal_plan` and `analyze_photo`.
- Add focused tests for valid inputs, malformed/oversized requests, disabled web search, provider errors, and image uploads.
- Define stable request/response models, run identifiers, error categories, and configuration names. Keep current endpoint paths and response fields compatible; document any intentional error-response changes.

**Exit criteria:** Tests describe the existing API contract, and baseline tests can run without external model or search calls.

### Phase 2 — Provider gateway and typed tools (implemented)

- Introduce typed configuration and a small provider interface for Azure OpenAI, OpenAI, and Ollama.
- Move provider selection out of agent logic; validate required settings early and make fallback policy explicit.
- Register web search as a typed, permission-controlled tool with bounded execution time and input validation.
- Keep provider construction reusable and lifecycle-managed; avoid creating clients repeatedly for each request.

**Exit criteria:** Provider selection and errors are unit-tested; tool inputs, disabled-tool behavior, and timeout behavior are covered without live network calls.

### Phase 3 — Explicit graph and budgets (implemented)

- Replace `initialize_agent` and `ConversationBufferMemory` with a small LangGraph state graph for the meal-plan workflow.
- Set hard limits for wall-clock time, graph steps, model tokens/cost, and tool invocations; return a clear budget-exhausted outcome.
- Define graph state and checkpoint boundaries so persistence can be added without coupling orchestration to HTTP handlers.

**Exit criteria:** Each budget has a test proving it stops further work, and graph behavior is testable without live provider calls.

### Phase 4 — Identity and durable state (implemented; Cosmos integration opt-in)

- Add authentication and enforce ownership checks before enabling persistent per-user conversations.
- Pass a stable, authenticated `thread_id` through graph configuration.
- Add durable Cosmos DB checkpointing and a separate user-facing conversation-history store. Initialize async Cosmos clients and the checkpointer in the Function App's async lifecycle, not at module import time; close clients during shutdown.
- Add checkpoint/resume tests, state-isolation tests between threads/users, and persistence integration tests.

**Exit criteria:** A run can resume after process restart, different users cannot access each other's state, and each budget has a test proving it stops further work.

### Phase 5 — Tracing and recovery (implemented)

- Add OpenTelemetry-compatible distributed tracing and structured logs across HTTP request, graph, model, and tool boundaries.
- Propagate correlation/run IDs; capture durations, token usage, tool outcomes, and budget consumption.
- Redact prompts, image contents, credentials, and personal nutrition details from default telemetry.
- Define retryable versus terminal failures and recovery behavior; use checkpoints only at safe graph boundaries and prevent duplicate user-visible messages on retry.

**Exit criteria:** A failed/resumed test run can be followed by one correlation ID, and telemetry contains useful operational metrics without sensitive request content.

### Phase 6 — Automated evaluations and rollout (implemented)

- Create a small, reviewed evaluation set covering common goals, ambiguous requests, tool-use decisions, refusals/limitations, and malformed inputs.
- Score output against criteria such as relevance, completeness, safety, and schema validity. Keep a baseline and define regression thresholds before enabling model-backed CI.
- Run unit and contract tests on every change; run a bounded evaluation suite for prompt/model/orchestration changes.
- Roll out behind configuration flags, compare quality, reliability, latency, and cost against the baseline, and retain a rollback path.
- Update `README.md` with provider setup, local Cosmos/emulator instructions, auth configuration, telemetry, tests, and evaluation commands.

**Exit criteria:** CI reports reproducible pass/fail results, evaluation runs have explicit cost limits, and rollout can be disabled without losing access to existing endpoints.

## Cross-cutting safeguards

- Keep secrets in environment/managed secret configuration; never log them.
- Do not persist user-visible history in graph checkpoint documents; keep checkpoint and display-history schemas separate.
- Validate Cosmos partitioning and retention against real access patterns before production provisioning. Use managed identity and least-privilege data access in Azure.
- Preserve `MAX_JSON_BYTES`, `MAX_IMAGE_BYTES`, CORS configuration, and current endpoint semantics with regression tests.
- Keep model-generated nutrition guidance appropriately qualified; evaluations should check for unsupported certainty and unsafe recommendations.

## Suggested delivery order

1. Baseline tests and API contracts.
2. Provider gateway and typed tool boundary.
3. LangGraph workflow and enforceable budgets.
4. Authentication, durable checkpointing, and history persistence.
5. Tracing and recovery hardening.
6. Automated evaluations, staged rollout, and documentation.

Authentication is listed ahead of persistence in the delivery order because the current endpoints are anonymous and durable per-user state requires an identity boundary.
