from __future__ import annotations

import os
import time
import unittest
from dataclasses import replace
from unittest.mock import patch
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver

from agent.graph import AgentRunError, NutritionAgent
from agent.tools import WebSearchInput
from ai.gateway import AIGateway
from config.settings import load_settings
from tests import OPENAI_ENV


class FakeModel:
    def __init__(self, responses: list[AIMessage | Exception]) -> None:
        self.responses = list(responses)
        self.inputs: list[list] = []
        self.bound_tools: list = []
        self.bound_kwargs: dict = {}
        self.configs: list[dict] = []

    def bind_tools(self, tools: list) -> FakeModel:
        self.bound_tools = tools
        return self

    def bind(self, **kwargs) -> FakeModel:
        self.bound_kwargs = kwargs
        return self

    async def ainvoke(self, messages: list, config=None) -> AIMessage:
        self.inputs.append(messages)
        if config is not None:
            self.configs.append(config)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class AgentGraphTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.environment = patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
                "AUTH_MODE": "development",
                "STATE_BACKEND": "memory",
                **OPENAI_ENV,
                "AI_MODEL": "test-model",
                "ENABLE_WEB_SEARCH": "false",
            },
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def _agent(
        self,
        model: FakeModel,
        settings=None,
        tools: dict | None = None,
    ) -> NutritionAgent:
        settings = settings or load_settings()
        gateway = AIGateway(settings)
        gateway_patch = patch.object(gateway, "get_chat_model", return_value=model)
        gateway_patch.start()
        self.addCleanup(gateway_patch.stop)
        with patch("agent.graph.build_tool_registry", return_value=tools or {}):
            return NutritionAgent(settings, gateway, InMemorySaver())

    async def test_graph_returns_usage_and_resumes_thread_history(self) -> None:
        model = FakeModel(
            [
                AIMessage(
                    content="A balanced lunch with lentils and vegetables.",
                    usage_metadata={
                        "input_tokens": 25,
                        "output_tokens": 12,
                        "total_tokens": 37,
                    },
                ),
                AIMessage(
                    content="Add beans and leafy greens for more fiber.",
                    usage_metadata={
                        "input_tokens": 40,
                        "output_tokens": 10,
                        "total_tokens": 50,
                    },
                ),
            ]
        )
        saver = InMemorySaver()
        settings = load_settings()
        gateway = AIGateway(settings)
        with patch.object(gateway, "get_chat_model", return_value=model):
            agent = NutritionAgent(settings, gateway, saver)
            thread_id = str(uuid4())
            first = await agent.run("steady energy", "lunch", thread_id, str(uuid4()))
            second = await agent.run("more fiber", "follow-up", thread_id, str(uuid4()))

        self.assertIn("lentils", first["meal_plan"])
        self.assertEqual(first["usage"]["input_tokens"], 25)
        self.assertIn("leafy greens", second["meal_plan"])
        prior_messages = model.inputs[1]
        self.assertTrue(any(isinstance(message, HumanMessage) for message in prior_messages))
        self.assertGreaterEqual(len(prior_messages), 3)

    async def test_output_limit_uses_only_max_completion_tokens(self) -> None:
        model = FakeModel([AIMessage(content="Lunch")])
        settings = replace(load_settings(), max_completion_tokens=42)
        agent = self._agent(model, settings)
        await agent.run("steady energy", "lunch", str(uuid4()), str(uuid4()))
        self.assertEqual(model.bound_kwargs, {"max_completion_tokens": 42})

    async def test_token_budget_stops_before_provider_call(self) -> None:
        model = FakeModel([AIMessage(content="should not run")])
        settings = replace(load_settings(), max_agent_tokens=5)
        agent = self._agent(model, settings)

        with self.assertRaisesRegex(AgentRunError, "token budget"):
            await agent.run("steady energy", "lunch", str(uuid4()), str(uuid4()))
        self.assertEqual(model.inputs, [])

    async def test_cost_budget_stops_before_provider_call(self) -> None:
        model = FakeModel([AIMessage(content="should not run")])
        settings = replace(
            load_settings(),
            ai_cost_budget_usd=0.000001,
            input_cost_per_million_tokens=1_000_000,
        )
        agent = self._agent(model, settings)

        with self.assertRaisesRegex(AgentRunError, "cost budget"):
            await agent.run("steady energy", "lunch", str(uuid4()), str(uuid4()))
        self.assertEqual(model.inputs, [])

    async def test_deadline_is_checked_before_model_call(self) -> None:
        model = FakeModel([AIMessage(content="should not run")])
        agent = self._agent(model)
        state = {
            "messages": [HumanMessage(content="A request")],
            "budget": {
                "input_tokens": 0,
                "output_tokens": 0,
                "estimated_cost_usd": 0.0,
                "model_calls": 0,
                "tool_calls": 0,
                "started_at": time.time() - 3,
                "deadline": time.time() - 1,
            },
            "run_id": str(uuid4()),
            "status": "running",
        }

        result = await agent._call_model(state)

        self.assertEqual(result["error_code"], "time_budget_exceeded")
        self.assertEqual(model.inputs, [])

    async def test_step_budget_stops_tool_loop(self) -> None:
        calls = 0

        def search(query: str) -> str:
            nonlocal calls
            calls += 1
            return f"Evidence snippet for {query}"

        tool = StructuredTool.from_function(
            func=search,
            name="web_search",
            description="Search evidence",
            args_schema=WebSearchInput,
        )
        tool_response = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "web_search",
                    "args": {"query": "nutrition fiber"},
                    "id": "tool-1",
                    "type": "tool_call",
                }
            ],
        )
        model = FakeModel([tool_response, AIMessage(content="done")])
        settings = replace(load_settings(), max_agent_steps=1, max_tool_calls=3)
        agent = self._agent(model, settings, {"web_search": tool})

        with self.assertRaisesRegex(AgentRunError, "step budget"):
            await agent.run("steady energy", "lunch", str(uuid4()), str(uuid4()))
        self.assertEqual(calls, 1)

    async def test_tool_budget_stops_before_excess_tool_execution(self) -> None:
        calls = 0

        def search(query: str) -> str:
            nonlocal calls
            calls += 1
            return f"Evidence snippet for {query}"

        tool = StructuredTool.from_function(
            func=search,
            name="web_search",
            description="Search evidence",
            args_schema=WebSearchInput,
        )
        response = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "web_search",
                    "args": {"query": "nutrition fiber"},
                    "id": "tool-1",
                    "type": "tool_call",
                },
                {
                    "name": "web_search",
                    "args": {"query": "low glycemic"},
                    "id": "tool-2",
                    "type": "tool_call",
                },
            ],
        )
        settings = replace(load_settings(), max_tool_calls=1)
        agent = self._agent(FakeModel([response]), settings, {"web_search": tool})

        with self.assertRaisesRegex(AgentRunError, "tool-call budget"):
            await agent.run("steady energy", "lunch", str(uuid4()), str(uuid4()))
        self.assertEqual(calls, 1)

    async def test_provider_error_is_not_silently_retried_on_another_provider(self) -> None:
        model = FakeModel([RuntimeError("provider unavailable")])
        agent = self._agent(model)

        with self.assertRaisesRegex(AgentRunError, "selected AI provider failed"):
            await agent.run("steady energy", "lunch", str(uuid4()), str(uuid4()))
        self.assertEqual(len(model.inputs), 1)


if __name__ == "__main__":
    unittest.main()
