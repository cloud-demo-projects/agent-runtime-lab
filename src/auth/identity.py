from __future__ import annotations

import base64
import binascii
import json
from typing import Any

from config.settings import Settings


class UnauthenticatedError(Exception):
    pass


def authenticated_user_id(headers: Any, settings: Settings) -> str:
    if settings.auth_mode == "development":
        return settings.local_user_id

    encoded_principal = headers.get("x-ms-client-principal")
    if not encoded_principal or len(encoded_principal) > 32_768:
        raise UnauthenticatedError("An authenticated Entra ID principal is required.")

    try:
        padded = encoded_principal + "=" * (-len(encoded_principal) % 4)
        principal = json.loads(base64.b64decode(padded, validate=True))
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UnauthenticatedError("The authenticated principal is invalid.") from exc

    if not isinstance(principal, dict):
        raise UnauthenticatedError("The authenticated principal is invalid.")

    identity_provider = principal.get("identityProvider") or principal.get("auth_typ")
    if str(identity_provider).lower() not in {"aad", "azuread"}:
        raise UnauthenticatedError("An Entra ID principal is required.")

    claims = principal.get("claims", [])
    if not isinstance(claims, list):
        claims = []
    tenant_id = _claim_value(claims, {"tid", "tenantid"})
    object_id = _claim_value(claims, {"oid", "objectidentifier"})
    if tenant_id and object_id:
        return f"{tenant_id}:{object_id}"

    user_id = principal.get("userId")
    if isinstance(user_id, str) and user_id.strip():
        return user_id.strip()

    subject = _claim_value(claims, {"sub", "nameidentifier"})
    if subject:
        return subject
    raise UnauthenticatedError("The authenticated principal has no stable user identifier.")


def _claim_value(claims: list[dict[str, Any]], names: set[str]) -> str | None:
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        claim_type = str(claim.get("typ", "")).lower().rsplit("/", 1)[-1]
        if claim_type in names:
            value = claim.get("val")
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None
