import base64
import json
import os
import unittest
from unittest.mock import patch

from auth.identity import UnauthenticatedError, authenticated_user_id
from config.settings import load_settings


def _encoded_principal(principal: dict) -> str:
    return base64.b64encode(json.dumps(principal).encode()).decode()


class IdentityTests(unittest.TestCase):
    def test_entra_principal_uses_tenant_and_object_id(self) -> None:
        principal = {
            "identityProvider": "aad",
            "userId": "untrusted-display-id",
            "claims": [
                {"typ": "http://schemas.microsoft.com/identity/claims/tenantid", "val": "tenant"},
                {"typ": "http://schemas.microsoft.com/identity/claims/objectidentifier", "val": "object"},
            ],
        }
        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Production",
                "AUTH_MODE": "entra_easy_auth",
                "STATE_BACKEND": "cosmos",
                "COSMOS_ENDPOINT": "https://example.documents.azure.com",
                "AI_PROVIDER": "ollama",
            },
            clear=True,
        ):
            settings = load_settings()

        user_id = authenticated_user_id(
            {"x-ms-client-principal": _encoded_principal(principal)},
            settings,
        )
        self.assertEqual(user_id, "tenant:object")

    def test_wrong_provider_and_invalid_principals_are_rejected(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Production",
                "AUTH_MODE": "entra_easy_auth",
                "STATE_BACKEND": "cosmos",
                "COSMOS_ENDPOINT": "https://example.documents.azure.com",
                "AI_PROVIDER": "ollama",
            },
            clear=True,
        ):
            settings = load_settings()

        for header in (
            None,
            "not-base64",
            _encoded_principal({"identityProvider": "github", "userId": "someone"}),
        ):
            with self.subTest(header=header):
                with self.assertRaises(UnauthenticatedError):
                    authenticated_user_id(
                        {"x-ms-client-principal": header} if header else {},
                        settings,
                    )

    def test_development_identity_is_fixed_and_not_client_controlled(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AZURE_FUNCTIONS_ENVIRONMENT": "Development",
                "AUTH_MODE": "development",
                "LOCAL_USER_ID": "local-test-user",
                "STATE_BACKEND": "memory",
                "AI_PROVIDER": "ollama",
            },
            clear=True,
        ):
            settings = load_settings()

        result = authenticated_user_id(
            {"x-ms-client-principal-id": "attacker-controlled"},
            settings,
        )
        self.assertEqual(result, "local-test-user")


if __name__ == "__main__":
    unittest.main()
