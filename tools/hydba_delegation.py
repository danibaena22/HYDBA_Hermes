"""Short-lived HYDBA ONE delegation assertions and MCP gating for hydba-crm."""

from collections.abc import Mapping
from datetime import datetime, timezone
from functools import lru_cache
import os
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
import jwt

from tools.hydba_identity_context import (
    extract_verified_hydba_one_user_id,
    get_hydba_session_id,
    get_verified_hydba_one_user_id,
)

ISSUER = "hydba-hermes"
AUDIENCE = "hydba-mcp-crm"
TTL_SECONDS = 60

HYDBA_CRM_SERVER_NAME = "hydba-crm"
HYDBA_CRM_ALLOWED_TOOLS = frozenset({"create_visit", "search_customer"})
HYDBA_CRM_CREATE_VISIT_TOOL_NAME = "mcp_hydba_crm_create_visit"
HYDBA_CRM_SEARCH_CUSTOMER_TOOL_NAME = "mcp_hydba_crm_search_customer"
HYDBA_CRM_ALLOWED_MCP_TOOL_NAMES = frozenset(
    {
        HYDBA_CRM_CREATE_VISIT_TOOL_NAME,
        HYDBA_CRM_SEARCH_CUSTOMER_TOOL_NAME,
    }
)
_HYDBA_CRM_WIRE_ALLOWED_TOOL_NAMES = frozenset(
    {
        *HYDBA_CRM_ALLOWED_MCP_TOOL_NAMES,
        *(f"mcp__hydba_crm__{tool}" for tool in HYDBA_CRM_ALLOWED_TOOLS),
    }
)

FORBIDDEN_IDENTITY_TOOL_PARAMETERS = frozenset(
    {
        "_meta",
        "acting_user",
        "acting_user_id",
        "auth_token",
        "authentik_sub",
        "authentik_user_pk",
        "authorization",
        "bearer_token",
        "caller_email",
        "caller_id",
        "caller_role",
        "commercial_code",
        "commercial_id",
        "conversation_id",
        "created_by",
        "delegated_user",
        "hydba_delegation",
        "id_token",
        "impersonate_user",
        "owner_user_id",
        "role",
        "roles",
        "sales_rep_id",
        "salesperson_code",
        "slp_code",
        "sub",
        "updated_by",
        "user_email",
        "user_id",
        "user_role",
    }
)


@lru_cache(maxsize=4)
def _load_private_key_cached(resolved_path: str, mtime_ns: int):
    del mtime_ns
    key = serialization.load_pem_private_key(
        Path(resolved_path).read_bytes(),
        password=None,
    )
    if not isinstance(key, rsa.RSAPrivateKey) or key.key_size < 2048:
        raise ValueError("HYDBA_DELEGATION_PRIVATE_KEY_FILE must be an RSA private key >= 2048 bits")
    return key


def _private_key():
    value = (os.environ.get("HYDBA_DELEGATION_PRIVATE_KEY_FILE") or "").strip()
    if not value:
        raise RuntimeError("HYDBA_DELEGATION_PRIVATE_KEY_FILE is not configured")

    path = Path(value).expanduser().resolve(strict=True)
    stat = path.stat()
    return _load_private_key_cached(str(path), stat.st_mtime_ns)


_private_key.cache_clear = _load_private_key_cached.cache_clear  # type: ignore[attr-defined]


def is_hydba_delegation_configured() -> bool:
    """Return True iff the Hermes -> MCP RSA delegation private key is configured and valid."""
    try:
        _private_key()
        return True
    except Exception:
        return False


def is_hydba_crm_authenticated_for_agent(agent: Any) -> bool:
    """Return True iff *agent* belongs to a verified HYDBA ONE session and delegation signing is ready."""
    if agent is None or not is_hydba_delegation_configured():
        return False
    subject = extract_verified_hydba_one_user_id(getattr(agent, "_user_id", None))
    session_id = getattr(agent, "session_id", None)
    return bool(subject and isinstance(session_id, str) and session_id.strip())


def hydba_crm_tool_drops(agent: Any, tool_names: Optional[set[str]] = None) -> frozenset[str]:
    """Return ``mcp_hydba_crm_*`` tool names that must be withheld from *agent*.

    - Non-allowlisted tools from ``hydba-crm`` are always dropped.
    - Allowlisted ``hydba-crm`` tools (``create_visit``, ``search_customer``) are dropped
      unless the session has a verified ``hydba-one:<sub>`` identity and a valid delegation
      signing key.
    """
    candidates = set(tool_names or ())
    candidates.update(HYDBA_CRM_ALLOWED_MCP_TOOL_NAMES)
    authenticated = is_hydba_crm_authenticated_for_agent(agent)
    drops: set[str] = set()
    for name in candidates:
        if not isinstance(name, str) or not name.startswith(("mcp_hydba_crm_", "mcp__hydba_crm__")):
            continue
        if name not in _HYDBA_CRM_WIRE_ALLOWED_TOOL_NAMES or not authenticated:
            drops.add(name)
    return frozenset(drops)


def reject_hydba_identity_parameters(arguments: Optional[Mapping[str, Any]]) -> None:
    """Reject LLM/tool arguments that attempt to supply or override caller identity or roles."""
    if not isinstance(arguments, Mapping):
        return
    offending = sorted(
        str(key)
        for key in arguments
        if str(key).strip().lower().replace("-", "_") in FORBIDDEN_IDENTITY_TOOL_PARAMETERS
    )
    if offending:
        joined = ", ".join(offending)
        raise PermissionError(
            f"Caller identity or delegation parameters cannot be supplied in tool arguments: {joined}"
        )


def issue_hydba_delegation() -> str:
    """Issue a short-lived RS256 assertion from the current trusted execution context."""
    subject = get_verified_hydba_one_user_id()
    session_id = get_hydba_session_id()

    if not subject or not isinstance(session_id, str) or not session_id.strip():
        raise PermissionError("Verified HYDBA identity and session required")

    now_ts = int(datetime.now(timezone.utc).timestamp())

    claims = {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "sub": subject,
        "conversation_id": session_id.strip(),
        "iat": now_ts,
        "nbf": now_ts,
        "exp": now_ts + TTL_SECONDS,
        "jti": str(uuid4()),
    }

    return jwt.encode(
        claims,
        _private_key(),
        algorithm="RS256",
    )
