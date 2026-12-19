import os
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from agent.tools import WebSearchInput, build_tool_registry
from config.settings import load_settings
from tests import OPENAI_ENV


class ToolRegistryTests(unittest.TestCase):
    def test_search_is_absent_by_default(self) -> None:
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

        self.assertEqual(build_tool_registry(settings), {})

    def test_search_is_typed_and_only_registered_when_allowed(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
                **OPENAI_ENV,
                "STATE_BACKEND": "memory",
                "ENABLE_WEB_SEARCH": "true",
                "ALLOWED_TOOLS": "web_search",
            },
            clear=True,
        ):
            settings = load_settings()

        registry = build_tool_registry(settings)
        self.assertEqual(set(registry), {"web_search"})
        self.assertEqual(
            registry["web_search"].args_schema.model_validate(
                {"query": "  nutrition fiber  "}
            ).query,
            "nutrition fiber",
        )
        with self.assertRaises(ValidationError):
            registry["web_search"].args_schema.model_validate(
                {"query": "ab", "unexpected": True}
            )
        with self.assertRaises(ValidationError):
            WebSearchInput(query="   ")


if __name__ == "__main__":
    unittest.main()
