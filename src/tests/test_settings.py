import os
import unittest
from unittest.mock import patch

from config.settings import ConfigurationError, load_settings
from tests import OPENAI_ENV


class SettingsTests(unittest.TestCase):
    def test_development_defaults_to_local_auth_and_memory_state(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
                **OPENAI_ENV,
            },
            clear=True,
        ):
            settings = load_settings()

        self.assertEqual(settings.ai_provider, "openai")
        self.assertEqual(settings.auth_mode, "development")
        self.assertEqual(settings.state_backend, "memory")
        self.assertFalse(settings.web_search_enabled)
        self.assertEqual(settings.history_ttl_seconds, 30 * 24 * 60 * 60)

    def test_production_defaults_to_entra_and_requires_cosmos(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Production",
                **OPENAI_ENV,
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ConfigurationError, "COSMOS_ENDPOINT"):
                load_settings()

    def test_development_authentication_is_rejected_outside_development(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Production",
                "AUTH_MODE": "development",
                **OPENAI_ENV,
                "STATE_BACKEND": "memory",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ConfigurationError, "only allowed"):
                load_settings()

    def test_openai_requires_explicit_credentials_and_cost_rates(self) -> None:
        base = {
            "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
            "AI_PROVIDER": "openai",
            "AI_MODEL": "test-model",
            "OPENAI_API_KEY": "test-key",
            "STATE_BACKEND": "memory",
        }
        with patch.dict(os.environ, base, clear=True):
            with self.assertRaisesRegex(ConfigurationError, "COST_PER_MILLION"):
                load_settings()

        with patch.dict(
            os.environ,
            {
                **base,
                "AI_INPUT_COST_PER_MILLION_TOKENS": "1.0",
                "AI_OUTPUT_COST_PER_MILLION_TOKENS": "2.0",
            },
            clear=True,
        ):
            settings = load_settings()

        self.assertEqual(settings.ai_provider, "openai")
        self.assertEqual(settings.ai_model, "test-model")

        with patch.dict(
            os.environ,
            {
                **base,
                "AI_INPUT_COST_PER_MILLION_TOKENS": "1.0",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ConfigurationError, "both"):
                load_settings()

    def test_non_finite_budget_and_cost_values_are_rejected(self) -> None:
        for key in ("AI_COST_BUDGET_USD", "AI_INPUT_COST_PER_MILLION_TOKENS"):
            with self.subTest(key=key):
                with patch.dict(
                    os.environ,
                    {
                        "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
                        **OPENAI_ENV,
                        "STATE_BACKEND": "memory",
                        key: "NaN",
                    },
                    clear=True,
                ):
                    with self.assertRaisesRegex(ConfigurationError, "finite"):
                        load_settings()

    def test_unknown_tools_and_invalid_limits_are_rejected(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
                **OPENAI_ENV,
                "STATE_BACKEND": "memory",
                "ENABLE_WEB_SEARCH": "true",
                "ALLOWED_TOOLS": "web_search,admin",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ConfigurationError, "Unsupported ALLOWED_TOOLS"):
                load_settings()

        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
                **OPENAI_ENV,
                "STATE_BACKEND": "memory",
                "MAX_AGENT_STEPS": "0",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ConfigurationError, "greater than zero"):
                load_settings()


if __name__ == "__main__":
    unittest.main()
