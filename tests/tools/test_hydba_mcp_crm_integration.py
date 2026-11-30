"""Automated integration and security tests for HYDBA ONE -> Hermes -> HYDBA_MCP -> HYDBA_CRM2."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any
import uuid

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
import httpx
import jwt
import pytest

from tools.hydba_delegation import (
    HYDBA_CRM_ALLOWED_MCP_TOOL_NAMES,
    HYDBA_CRM_ALLOWED_TOOLS,
    HYDBA_CRM_CREATE_VISIT_TOOL_NAME,
    HYDBA_CRM_SEARCH_CUSTOMER_TOOL_NAME,
    HYDBA_CRM_SERVER_NAME,
    _private_key,
    hydba_crm_tool_drops,
    is_hydba_crm_authenticated_for_agent,
    is_hydba_delegation_configured,
    issue_hydba_delegation,
    reject_hydba_identity_parameters,
)
from tools.hydba_identity_context import (
    bind_hydba_identity,
    extract_verified_hydba_one_user_id,
    get_hydba_identity,
    get_hydba_session_id,
    get_verified_hydba_one_user_id,
)
from tools.mcp_tool_handlers import (
    _call_tool_racing_stdio_death,
    _make_check_fn,
    _make_tool_handler,
)
from tools.mcp_tool_registration import _make_tool_filter, _select_utility_schemas

MCP_CRM_SRC = Path(r"C:\Users\HY269\Documents\GitHub\HYDBA_MCP\packages\crm\src")
MCP_COMMON_SRC = Path(r"C:\Users\HY269\Documents\GitHub\HYDBA_MCP\packages\common\src")
for _p in (MCP_CRM_SRC, MCP_COMMON_SRC):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


@pytest.fixture(scope="module")
def dual_rsa_keypairs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Two strictly independent RSA-2048 keypairs:
    - Keypair #1: Hermes signs -> HYDBA_MCP verifies (`_meta.hydba_delegation`)
    - Keypair #2: HYDBA_MCP signs -> HYDBA_CRM2 verifies (`X-HYDBA-Delegation`)
    """
    base_dir = tmp_path_factory.mktemp("hydba_dual_keys")

    hermes_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    hermes_priv_path = base_dir / "hermes_private.pem"
    hermes_pub_path = base_dir / "hermes_public.pem"
    hermes_priv_path.write_bytes(
        hermes_priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    hermes_pub_path.write_bytes(
        hermes_priv.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )

    mcp_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    mcp_priv_path = base_dir / "mcp_crm_private.pem"
    mcp_pub_path = base_dir / "mcp_crm_public.pem"
    mcp_priv_path.write_bytes(
        mcp_priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    mcp_pub_path.write_bytes(
        mcp_priv.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )

    assert (
        hermes_priv.public_key().public_numbers().n
        != mcp_priv.public_key().public_numbers().n
    )
    return {
        "hermes_priv": hermes_priv,
        "hermes_pub": hermes_priv.public_key(),
        "hermes_priv_path": hermes_priv_path,
        "hermes_pub_path": hermes_pub_path,
        "mcp_priv": mcp_priv,
        "mcp_pub": mcp_priv.public_key(),
        "mcp_priv_path": mcp_priv_path,
        "mcp_pub_path": mcp_pub_path,
    }


def test_hydba_crm_only_exposes_create_visit_and_search_customer_and_gates_by_authenticated_session(
    monkeypatch: pytest.MonkeyPatch,
    dual_rsa_keypairs: dict[str, Any],
) -> None:
    """Verify `hydba-crm` exposes only `create_visit` and `search_customer` and only when properly authenticated."""
    _private_key.cache_clear()
    assert HYDBA_CRM_ALLOWED_TOOLS == frozenset({"create_visit", "search_customer"})
    assert HYDBA_CRM_CREATE_VISIT_TOOL_NAME == "mcp_hydba_crm_create_visit"
    assert HYDBA_CRM_SEARCH_CUSTOMER_TOOL_NAME == "mcp_hydba_crm_search_customer"
    assert HYDBA_CRM_ALLOWED_MCP_TOOL_NAMES == frozenset(
        {"mcp_hydba_crm_create_visit", "mcp_hydba_crm_search_customer"}
    )

    # 1. Tool filter on `hydba-crm` restricts to `create_visit` and `search_customer` even if config is unfiltered
    tool_filter = _make_tool_filter(HYDBA_CRM_SERVER_NAME, {})
    assert tool_filter("create_visit") is True
    assert tool_filter("search_customer") is True
    assert tool_filter("search_customers") is False
    assert tool_filter("get_customer") is False
    assert tool_filter("list_visits") is False
    assert tool_filter("delete_customer") is False

    # 2. Resource and prompt utility tools are never exposed for `hydba-crm`
    assert (
        _select_utility_schemas(
            HYDBA_CRM_SERVER_NAME,
            SimpleNamespace(),
            {"tools": {"resources": True, "prompts": True}},
        )
        == []
    )

    # 3. Without valid RSA key configured, delegation is not ready and both tools are dropped
    monkeypatch.delenv("HYDBA_DELEGATION_PRIVATE_KEY_FILE", raising=False)
    assert is_hydba_delegation_configured() is False

    authed_agent = SimpleNamespace(
        _user_id="hydba-one:sub-emp-101",
        session_id="conv-emp-101",
    )
    unauthed_agent = SimpleNamespace(_user_id=None, session_id="conv-anon")
    dashboard_agent = SimpleNamespace(
        _user_id="self-hosted:sub-emp-101",
        session_id="conv-dash",
    )

    assert is_hydba_crm_authenticated_for_agent(authed_agent) is False
    assert hydba_crm_tool_drops(
        authed_agent,
        {"mcp_hydba_crm_create_visit", "mcp_hydba_crm_search_customer", "terminal"},
    ) == frozenset({"mcp_hydba_crm_create_visit", "mcp_hydba_crm_search_customer"})

    # 4. With valid RSA key configured, only `hydba-one:<sub>` session keeps allowed tools
    monkeypatch.setenv(
        "HYDBA_DELEGATION_PRIVATE_KEY_FILE",
        str(dual_rsa_keypairs["hermes_priv_path"]),
    )
    assert is_hydba_delegation_configured() is True
    assert is_hydba_crm_authenticated_for_agent(authed_agent) is True
    assert is_hydba_crm_authenticated_for_agent(unauthed_agent) is False
    assert is_hydba_crm_authenticated_for_agent(dashboard_agent) is False

    assert hydba_crm_tool_drops(
        authed_agent,
        {
            "mcp_hydba_crm_create_visit",
            "mcp_hydba_crm_search_customer",
            "mcp_hydba_crm_search_customers",
            "mcp_hydba_crm_delete_customer",
            "terminal",
        },
    ) == frozenset({"mcp_hydba_crm_search_customers", "mcp_hydba_crm_delete_customer"})
    assert hydba_crm_tool_drops(
        unauthed_agent,
        {"mcp_hydba_crm_create_visit", "mcp_hydba_crm_search_customer", "terminal"},
    ) == frozenset({"mcp_hydba_crm_create_visit", "mcp_hydba_crm_search_customer"})
    assert hydba_crm_tool_drops(
        dashboard_agent,
        {"mcp_hydba_crm_create_visit", "mcp_hydba_crm_search_customer", "terminal"},
    ) == frozenset({"mcp_hydba_crm_create_visit", "mcp_hydba_crm_search_customer"})


def test_hydba_identity_comes_exclusively_from_oidc_session_and_rejects_llm_spoofing(
    monkeypatch: pytest.MonkeyPatch,
    dual_rsa_keypairs: dict[str, Any],
) -> None:
    """Verify LLM-supplied identity fields are rejected and never trip the MCP circuit breaker."""
    _private_key.cache_clear()
    monkeypatch.setenv(
        "HYDBA_DELEGATION_PRIVATE_KEY_FILE",
        str(dual_rsa_keypairs["hermes_priv_path"]),
    )

    for forbidden_arg in (
        {"user_id": "sub-admin", "customer_id": 101},
        {"authentik_sub": "sub-admin", "customer_id": 101},
        {"slp_code": 99, "customer_id": 101},
        {"hydba_delegation": "forged.jwt.token", "customer_id": 101},
        {"_meta": {"hydba_delegation": "forged"}, "customer_id": 101},
        {"slp_code": 99, "query": "Talleres"},
        {"user_id": "sub-admin", "query": "Talleres"},
    ):
        with pytest.raises(PermissionError, match="Caller identity or delegation parameters"):
            reject_hydba_identity_parameters(forbidden_arg)

    create_visit_handler = _make_tool_handler(HYDBA_CRM_SERVER_NAME, "create_visit", 10.0)
    search_customer_handler = _make_tool_handler(HYDBA_CRM_SERVER_NAME, "search_customer", 10.0)

    # 1. Unauthenticated call -> rejected at pre-flight without touching transport
    res_unauthed = json.loads(create_visit_handler({"customer_id": 101}))
    assert "Verified HYDBA ONE identity and active session are required" in res_unauthed["error"]
    res_search_unauthed = json.loads(search_customer_handler({"query": "Talleres"}))
    assert "Verified HYDBA ONE identity and active session are required" in res_search_unauthed["error"]

    # 2. Authenticated session + spoofed identity in LLM args -> rejected at pre-flight for both tools
    with bind_hydba_identity("hydba-one:sub-real-sales-10", "conv-100"):
        res_spoofed = json.loads(
            create_visit_handler({"customer_id": 101, "user_id": "sub-spoofed-other"})
        )
        assert (
            "Caller identity or delegation parameters cannot be supplied"
            in res_spoofed["error"]
        )
        res_search_spoofed = json.loads(
            search_customer_handler({"query": "Talleres", "slp_code": 99})
        )
        assert (
            "Caller identity or delegation parameters cannot be supplied"
            in res_search_spoofed["error"]
        )

        # 3. Disallowed tools on `hydba-crm` -> rejected
        for disallowed_tool in ("search_customers", "get_customer", "delete_visit"):
            disallowed_handler = _make_tool_handler(
                HYDBA_CRM_SERVER_NAME,
                disallowed_tool,
                10.0,
            )
            res_disallowed = json.loads(disallowed_handler({"query": "Acme"}))
            assert "not permitted on server 'hydba-crm'" in res_disallowed["error"]

        # 4. Valid authenticated calls for `search_customer` and `create_visit` -> signs JWT
        captured_calls: list[dict[str, Any]] = []

        class FakeSession:
            async def call_tool(self, tool_name: str, arguments: dict[str, Any], **kwargs: Any):
                captured_calls.append(
                    {"tool_name": tool_name, "arguments": arguments, "kwargs": kwargs}
                )
                return SimpleNamespace(
                    content=[SimpleNamespace(text='{"status": "ok"}')],
                    isError=False,
                )

        fake_server = SimpleNamespace(
            session=FakeSession(),
            _stdio_children_dead=lambda: False,
            _watch_stdio_children=None,
        )

        with pytest.raises(PermissionError, match="not allowed on MCP server 'hydba-crm'"):
            asyncio.run(
                _call_tool_racing_stdio_death(
                    fake_server,
                    HYDBA_CRM_SERVER_NAME,
                    "search_customers",
                    {"query": "Talleres"},
                )
            )

        raw_search_res = asyncio.run(
            _call_tool_racing_stdio_death(
                fake_server,
                HYDBA_CRM_SERVER_NAME,
                "search_customer",
                {"query": "Talleres Hidráulicos", "limit": 5},
            )
        )
        assert raw_search_res.isError is False

        raw_res = asyncio.run(
            _call_tool_racing_stdio_death(
                fake_server,
                HYDBA_CRM_SERVER_NAME,
                "create_visit",
                {"customer_id": 101, "contact_person": "Ana"},
            )
        )
        assert raw_res.isError is False
        assert len(captured_calls) == 2
        assert [c["tool_name"] for c in captured_calls] == ["search_customer", "create_visit"]

        seen_jtis: set[str] = set()
        for call in captured_calls:
            sent_meta = call["kwargs"]["meta"]
            decoded = jwt.decode(
                sent_meta["hydba_delegation"],
                dual_rsa_keypairs["hermes_pub"],
                algorithms=["RS256"],
                audience="hydba-mcp-crm",
                issuer="hydba-hermes",
            )
            assert decoded["sub"] == "sub-real-sales-10"
            assert decoded["conversation_id"] == "conv-100"
            assert isinstance(decoded["jti"], str) and len(decoded["jti"]) >= 16
            seen_jtis.add(decoded["jti"])
        assert len(seen_jtis) == 2


def test_hydba_context_cleanup_between_conversations(
    monkeypatch: pytest.MonkeyPatch,
    dual_rsa_keypairs: dict[str, Any],
) -> None:
    """Verify identity context is strictly isolated and cleaned up across conversations."""
    _private_key.cache_clear()
    monkeypatch.setenv(
        "HYDBA_DELEGATION_PRIVATE_KEY_FILE",
        str(dual_rsa_keypairs["hermes_priv_path"]),
    )

    assert get_hydba_identity() is None
    assert get_hydba_session_id() is None
    assert get_verified_hydba_one_user_id() is None

    with bind_hydba_identity("hydba-one:sub-user-alpha", "conv-alpha"):
        assert get_verified_hydba_one_user_id() == "sub-user-alpha"
        tok_alpha = issue_hydba_delegation()
        claims_alpha = jwt.decode(
            tok_alpha,
            dual_rsa_keypairs["hermes_pub"],
            algorithms=["RS256"],
            audience="hydba-mcp-crm",
            issuer="hydba-hermes",
        )
        assert claims_alpha["sub"] == "sub-user-alpha"
        assert claims_alpha["conversation_id"] == "conv-alpha"

    # Immediately after conversation Alpha ends, context is clean
    assert get_hydba_identity() is None
    assert get_hydba_session_id() is None
    assert get_verified_hydba_one_user_id() is None
    with pytest.raises(PermissionError):
        issue_hydba_delegation()

    # Conversation Beta binds a different user and conversation_id with zero bleed
    with bind_hydba_identity("hydba-one:sub-user-beta", "conv-beta"):
        assert get_verified_hydba_one_user_id() == "sub-user-beta"
        tok_beta = issue_hydba_delegation()
        claims_beta = jwt.decode(
            tok_beta,
            dual_rsa_keypairs["hermes_pub"],
            algorithms=["RS256"],
            audience="hydba-mcp-crm",
            issuer="hydba-hermes",
        )
        assert claims_beta["sub"] == "sub-user-beta"
        assert claims_beta["conversation_id"] == "conv-beta"
        assert claims_beta["jti"] != claims_alpha["jti"]

    assert get_hydba_identity() is None
    assert get_hydba_session_id() is None


@pytest.mark.skipif(not MCP_CRM_SRC.exists(), reason="HYDBA_MCP repository not present")
def test_progressive_e2e_chain_hermes_to_mcp_to_crm2_and_security_controls(
    monkeypatch: pytest.MonkeyPatch,
    dual_rsa_keypairs: dict[str, Any],
) -> None:
    """Validate the full progressive chain:
    Hermes (`_call_tool_racing_stdio_death` + Keypair #1)
      -> HYDBA_MCP (`HermesJwtDelegationVerifier` + `create_visit` + `McpDelegationTokenIssuer` Keypair #2)
      -> HYDBA_CRM2 (`X-API-Key` + `X-HYDBA-Delegation` + JTI registry + Authentik + Portfolio + Idempotency)
    """
    from hydba_mcp_common.auth import (
        RequestAuthorizationContext,
        scoped_authorization_context,
    )
    from hydba_mcp_crm.client import HydbaCrmApiClient
    from hydba_mcp_crm.settings import CrmMcpSettings
    from hydba_mcp_crm.tools.create_visit import create_visit
    from hydba_mcp_crm.tools.search_customer import search_customer

    _private_key.cache_clear()
    monkeypatch.setenv(
        "HYDBA_DELEGATION_PRIVATE_KEY_FILE",
        str(dual_rsa_keypairs["hermes_priv_path"]),
    )

    valid_api_key = "crm_mcpprod01_secretvalue1234567890abcd"
    consumed_crm_jtis: set[str] = set()
    idempotency_ledger: dict[tuple[str, str], dict[str, Any]] = {}
    audit_log_entries: list[dict[str, Any]] = []
    created_visits: list[dict[str, Any]] = []

    # Simulated CRM2 + Authentik state:
    # - `sub-sales-10` is bound to `authentik_user_pk=310`, active in Authentik with `APP_HYDBA_CRM_SALES`,
    #   and owns portfolio `slp_code=10` (customer 101).
    # - Customer 103 belongs to `slp_code=20` (outside `sub-sales-10` portfolio).
    def crm2_transport_handler(request: httpx.Request) -> httpx.Response:
        api_key = request.headers.get("X-API-Key", "")
        delegation_jwt = request.headers.get("X-HYDBA-Delegation", "")
        idem_key = request.headers.get("Idempotency-Key", "")

        if api_key != valid_api_key:
            return httpx.Response(
                401,
                json={"error": {"code": "UNAUTHORIZED", "message": "Invalid API Key."}},
            )

        try:
            claims = jwt.decode(
                delegation_jwt,
                dual_rsa_keypairs["mcp_pub"],
                algorithms=["RS256"],
                audience="hydba-crm-api",
                issuer="hydba-mcp-crm",
                options={"require": ["iss", "aud", "sub", "iat", "nbf", "exp", "jti", "conversation_id"]},
            )
        except jwt.PyJWTError as exc:
            return httpx.Response(
                401,
                json={"error": {"code": "UNAUTHORIZED", "message": f"Invalid delegation JWT: {exc}"}},
            )

        jti = claims["jti"]
        if jti in consumed_crm_jtis:
            return httpx.Response(
                401,
                json={"error": {"code": "UNAUTHORIZED", "message": "Delegation token JTI has already been used."}},
            )
        consumed_crm_jtis.add(jti)

        sub = claims["sub"]
        if sub != "sub-sales-10":
            return httpx.Response(
                403,
                json={"error": {"code": "FORBIDDEN", "message": "Delegated user is not linked to an internal CRM account."}},
            )

        if request.method == "GET" and request.url.path == "/api/v1/customers":
            search_q = (request.url.params.get("search") or "").strip().lower()
            items = []
            if "talleres" in search_q or "c000101" in search_q:
                items.append(
                    {
                        "id": 101,
                        "card_code": "C000101",
                        "name": "Talleres Hidráulicos del Norte S.L.",
                        "slp_code": 10,
                        "customer_type": "END_CUSTOMER",
                        "level": "A",
                        "is_active": True,
                    }
                )
            return httpx.Response(
                200,
                json={
                    "items": items,
                    "total": len(items),
                    "page": 1,
                    "page_size": 25,
                },
            )

        body = json.loads(request.content.decode("utf-8"))
        customer_id = body.get("customer_id")
        if customer_id != 101:
            return httpx.Response(
                403,
                json={"error": {"code": "FORBIDDEN", "message": "Customer is outside sales representative portfolio."}},
            )

        if idem_key:
            ledger_key = (sub, idem_key)
            if ledger_key in idempotency_ledger:
                existing = idempotency_ledger[ledger_key]
                return httpx.Response(
                    201,
                    headers={"X-Idempotent-Replayed": "true"},
                    json=existing,
                )

        visit_id = 5000 + len(created_visits) + 1
        visit_record = {
            "id": visit_id,
            "customer_id": customer_id,
            "customer_name": "Talleres Hidráulicos del Norte S.L.",
            "route_id": body.get("route_id"),
            "activity_type_code": body["activity_type_code"],
            "activity_type_name": "Visita presencial",
            "occurred_at": body["occurred_at"],
            "slp_code": 10,
            "sales_representative_id": 1,
            "created_by": 3,
            "contact_person": body.get("contact_person"),
            "topics_discussed": body.get("topics_discussed"),
            "next_steps": body.get("next_steps"),
            "conclusion": body.get("conclusion"),
            "notes": body.get("notes"),
        }
        created_visits.append(visit_record)
        audit_log_entries.append(
            {
                "activity_id": visit_id,
                "action": "CREATE",
                "changed_by": 3,
                "conversation_id": claims["conversation_id"],
            }
        )
        if idem_key:
            idempotency_ledger[(sub, idem_key)] = visit_record
        return httpx.Response(201, json=visit_record)

    def make_mcp_bridge(api_key_override: str | None = None):
        settings = CrmMcpSettings(
            HYDBA_CRM_ENV="production",
            HYDBA_CRM_BASE_URL="https://crm.hydba.internal",
            HYDBA_CRM_API_PREFIX="/api/v1",
            HYDBA_CRM_API_KEY=api_key_override or valid_api_key,
            HYDBA_CRM_DELEGATION_PRIVATE_KEY_FILE=dual_rsa_keypairs["mcp_priv_path"],
            HYDBA_CRM_DELEGATION_ISSUER="hydba-mcp-crm",
            HYDBA_CRM_DELEGATION_AUDIENCE="hydba-crm-api",
            HYDBA_CRM_DELEGATION_TTL_SECONDS=45,
            HYDBA_CRM_DELEGATION_MODE="hermes_jwt",
            HYDBA_CRM_HERMES_PUBLIC_KEY_FILE=dual_rsa_keypairs["hermes_pub_path"],
            HYDBA_CRM_HERMES_EXPECTED_ISSUER="hydba-hermes",
            HYDBA_CRM_HERMES_EXPECTED_AUDIENCE="hydba-mcp-crm",
            HYDBA_CRM_HERMES_MAX_TOKEN_AGE_SECONDS=60,
        )
        verifier = settings.build_hermes_verifier()
        issuer = settings.build_crm_token_issuer(
            forbidden_public_numbers=verifier.public_numbers,
        )
        service_cred = settings.build_service_credential()

        class InProcessMcpSession:
            async def call_tool(self, tool_name: str, arguments: dict[str, Any], **kwargs: Any):
                assert tool_name in {"create_visit", "search_customer"}
                meta = kwargs.get("meta") or {}
                user_ctx = verifier.verify_token(meta.get("hydba_delegation", ""))
                auth_ctx = RequestAuthorizationContext(
                    request_id=f"req-{uuid.uuid4().hex[:12]}",
                    correlation_id=f"corr-{uuid.uuid4().hex[:12]}",
                    conversation_id=user_ctx.conversation_id,
                    service_credential=service_cred,
                    user_identity=user_ctx,
                )
                async with HydbaCrmApiClient(
                    settings,
                    token_issuer=issuer,
                    transport=httpx.MockTransport(crm2_transport_handler),
                ) as crm_client:
                    with scoped_authorization_context(auth_ctx):
                        if tool_name == "search_customer":
                            result_dict = await search_customer(
                                crm_client=crm_client,
                                **arguments,
                            )
                        else:
                            result_dict = await create_visit(
                                crm_client=crm_client,
                                **arguments,
                            )
                return SimpleNamespace(
                    content=[SimpleNamespace(text=json.dumps(result_dict, ensure_ascii=False))],
                    isError=False,
                )

        return SimpleNamespace(
            session=InProcessMcpSession(),
            _stdio_children_dead=lambda: False,
            _watch_stdio_children=None,
            verifier=verifier,
        )

    bridge = make_mcp_bridge()

    # Step 0: Customer resolution via `search_customer` before registering the visit
    with bind_hydba_identity("hydba-one:sub-sales-10", "conv-visit-flow-01"):
        search_call = asyncio.run(
            _call_tool_racing_stdio_death(
                bridge,
                HYDBA_CRM_SERVER_NAME,
                "search_customer",
                {"query": "Talleres Hidráulicos del Norte"},
            )
        )
        search_payload = json.loads(search_call.content[0].text)
        assert search_payload["status"] == "found"
        assert search_payload["resolved"] is True
        assert search_payload["customer"]["customer_id"] == 101
        assert search_payload["customer"]["card_code"] == "C000101"

    # Step 1: Conversational flow — missing mandatory fields returns `incomplete_data` without hitting CRM2
    with bind_hydba_identity("hydba-one:sub-sales-10", "conv-visit-flow-01"):
        incomplete_call = asyncio.run(
            _call_tool_racing_stdio_death(
                bridge,
                HYDBA_CRM_SERVER_NAME,
                "create_visit",
                {
                    "customer_id": 101,
                    "contact_person": "Iñaki Etxebarria",
                    # Missing occurred_at, topics_discussed, next_steps, conclusion
                },
            )
        )
        incomplete_payload = json.loads(incomplete_call.content[0].text)
        assert incomplete_payload["status"] == "incomplete_data"
        assert set(incomplete_payload["missing_fields"]) == {
            "occurred_at",
            "topics_discussed",
            "next_steps",
            "conclusion",
        }
        assert len(created_visits) == 0

        # Step 2: Complete visit registration for in-portfolio customer 101 -> HTTP 201 + audit + idempotency
        complete_args = {
            "customer_id": 101,
            "occurred_at": "2026-11-15T10:30:00Z",
            "contact_person": "Iñaki Etxebarria",
            "topics_discussed": "Revisión de central hidráulica en línea de prensado.",
            "next_steps": "Enviar propuesta técnica de cilindros serie H.",
            "conclusion": "Visita positiva, cliente solicita oferta esta semana.",
            "idempotency_key": "idem-hermes-mcp-crm-001",
        }
        success_call = asyncio.run(
            _call_tool_racing_stdio_death(
                bridge,
                HYDBA_CRM_SERVER_NAME,
                "create_visit",
                complete_args,
            )
        )
        success_payload = json.loads(success_call.content[0].text)
        assert success_payload["status"] == "created"
        assert success_payload["visit"]["activity_id"] == 5001
        assert success_payload["visit"]["customer_id"] == 101
        assert success_payload["visit"]["slp_code"] == 10
        assert len(created_visits) == 1
        assert len(audit_log_entries) == 1
        assert audit_log_entries[0]["changed_by"] == 3

        # Step 3: Idempotent retry with same `idempotency_key` (fresh JTI) -> no duplicate visit created
        retry_call = asyncio.run(
            _call_tool_racing_stdio_death(
                bridge,
                HYDBA_CRM_SERVER_NAME,
                "create_visit",
                complete_args,
            )
        )
        retry_payload = json.loads(retry_call.content[0].text)
        assert retry_payload["status"] == "created"
        assert retry_payload["idempotent_replay"] is True
        assert retry_payload["visit"]["activity_id"] == 5001
        assert len(created_visits) == 1
        assert len(audit_log_entries) == 1

        # Step 4: Customer outside commercial portfolio (`customer_id=103`, `slp_code=20`) -> 403 rejected
        out_of_portfolio_args = dict(
            complete_args,
            customer_id=103,
            idempotency_key="idem-hermes-mcp-crm-002",
        )
        out_call = asyncio.run(
            _call_tool_racing_stdio_death(
                bridge,
                HYDBA_CRM_SERVER_NAME,
                "create_visit",
                out_of_portfolio_args,
            )
        )
        out_payload = json.loads(out_call.content[0].text)
        assert out_payload["status"] == "error"
        assert out_payload["error_code"] == "CUSTOMER_OUTSIDE_PORTFOLIO"
        assert len(created_visits) == 1

    # Step 5: Unlinked / spoofed OIDC identity (`sub-unlinked-999`) -> 403 rejected by CRM2
    with bind_hydba_identity("hydba-one:sub-unlinked-999", "conv-unlinked"):
        unlinked_call = asyncio.run(
            _call_tool_racing_stdio_death(
                bridge,
                HYDBA_CRM_SERVER_NAME,
                "create_visit",
                dict(complete_args, idempotency_key="idem-unlinked"),
            )
        )
        unlinked_payload = json.loads(unlinked_call.content[0].text)
        assert unlinked_payload["status"] == "error"
        assert unlinked_payload["error_code"] == "PERMISSION_DENIED"

    # Step 6: Invalid API Key between MCP and CRM2 -> 401 rejected
    bad_key_bridge = make_mcp_bridge(
        api_key_override="crm_mcpprod01_invalidsecret000000000000"
    )
    with bind_hydba_identity("hydba-one:sub-sales-10", "conv-bad-key"):
        bad_key_call = asyncio.run(
            _call_tool_racing_stdio_death(
                bad_key_bridge,
                HYDBA_CRM_SERVER_NAME,
                "create_visit",
                dict(complete_args, idempotency_key="idem-bad-key"),
            )
        )
        bad_key_payload = json.loads(bad_key_call.content[0].text)
        assert bad_key_payload["status"] == "error"
        assert bad_key_payload["error_code"] == "AUTHENTICATION_FAILED"

    # Step 7: Expired JWT and `jti` reuse (`jti` replay in CRM2) rejected
    now_ts = int(time.time())
    expired_hermes_jwt = jwt.encode(
        {
            "iss": "hydba-hermes",
            "aud": "hydba-mcp-crm",
            "sub": "sub-sales-10",
            "conversation_id": "conv-expired",
            "iat": now_ts - 50,
            "nbf": now_ts - 50,
            "exp": now_ts - 5,
            "jti": f"jti-exp-{uuid.uuid4().hex}",
        },
        dual_rsa_keypairs["hermes_priv"],
        algorithm="RS256",
    )
    with pytest.raises(Exception, match="expired"):
        bridge.verifier.verify_token(expired_hermes_jwt)

    # Verify JTI replay is rejected at the CRM2 boundary (401 Unauthorized)
    replayed_crm_jti = next(iter(consumed_crm_jtis))
    replayed_mcp_jwt = jwt.encode(
        {
            "iss": "hydba-mcp-crm",
            "aud": "hydba-crm-api",
            "sub": "sub-sales-10",
            "conversation_id": "conv-visit-flow-01",
            "iat": now_ts - 1,
            "nbf": now_ts - 1,
            "exp": now_ts + 40,
            "jti": replayed_crm_jti,
        },
        dual_rsa_keypairs["mcp_priv"],
        algorithm="RS256",
    )
    replay_resp = crm2_transport_handler(
        httpx.Request(
            "POST",
            "https://crm.hydba.internal/api/v1/activities",
            headers={
                "X-API-Key": valid_api_key,
                "X-HYDBA-Delegation": replayed_mcp_jwt,
            },
            content=json.dumps(complete_args).encode("utf-8"),
        )
    )
    assert replay_resp.status_code == 401
    assert "already been used" in replay_resp.json()["error"]["message"]
