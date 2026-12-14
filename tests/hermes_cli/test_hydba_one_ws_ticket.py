"""Automated tests for HYDBA ONE OIDC access-token verification, single-use WS tickets,
CORS/WebSocket origin allowlisting, and compatibility with existing dashboard auth providers.
"""
from __future__ import annotations

import sys
import time
import types
from typing import Any
from urllib.parse import urlencode

try:
    import psutil  # noqa: F401
except ImportError:  # pragma: no cover - test env without native psutil wheel
    sys.modules.setdefault("psutil", types.ModuleType("psutil"))

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from hermes_cli import web_server
from hermes_cli.dashboard_auth import (
    clear_providers,
    get_provider,
    list_providers,
    register_provider,
    ws_tickets,
)
from hermes_cli.dashboard_auth.hydba_one import (
    HydbaOneConfigError,
    HydbaOneForbiddenError,
    HydbaOneInvalidTokenError,
    HydbaOneSettings,
    HydbaOneTokenVerifier,
    clear_hydba_one_verifier_cache,
    normalize_explicit_origin,
)
from hermes_cli.dashboard_auth.routes import _reset_hydba_one_rate_limit
from plugins.dashboard_auth.basic import BasicAuthProvider, hash_password
from plugins.dashboard_auth.self_hosted import SelfHostedOIDCProvider


ISSUER = "https://auth.hydba.com/application/o/hydba-one/"
HERMES_ISSUER = "https://auth.hydba.com/application/o/hermes/"
AUDIENCE = "hydba-one-mobile"
JWKS_URI = "https://auth.hydba.com/application/o/hydba-one/jwks/"


def _generate_rsa_jwk(kid: str = "hydba-key-1") -> tuple[Any, dict[str, Any]]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk_dict = jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key(), as_dict=True)
    jwk_dict["kid"] = kid
    jwk_dict["use"] = "sig"
    jwk_dict["alg"] = "RS256"
    return private_key, jwk_dict


@pytest.fixture
def rsa_keys():
    priv1, jwk1 = _generate_rsa_jwk("hydba-key-1")
    priv2, jwk2 = _generate_rsa_jwk("attacker-key-2")
    return {
        "valid_priv": priv1,
        "valid_jwk": jwk1,
        "wrong_priv": priv2,
        "wrong_jwk": jwk2,
    }


def _mint_authentik_access_token(
    private_key: Any,
    *,
    sub: str = "emp-4f9a2c10",
    iss: str = ISSUER,
    aud: str | list[str] = AUDIENCE,
    azp: str | None = AUDIENCE,
    uid: str | None = "ak-token-uid-001",
    scope: str | None = "openid profile email",
    groups: list[str] | None = None,
    ak_active: bool = True,
    exp_offset: int = 300,
    nbf_offset: int | None = None,
    iat_offset: int = -5,
    alg: str = "RS256",
    kid: str = "hydba-key-1",
    typ: str = "JWT",
    extra_claims: dict[str, Any] | None = None,
) -> str:
    now = int(time.time())
    payload: dict[str, Any] = {
        "iss": iss,
        "sub": sub,
        "aud": aud,
        "exp": now + exp_offset,
        "iat": now + iat_offset,
        "ak_active": ak_active,
        # Authentik copies IDToken base fields into access tokens via to_dict():
        "acr": "goauthentik.io/providers/oauth2/default",
        "amr": ["pwd"],
    }
    if nbf_offset is not None:
        payload["nbf"] = now + nbf_offset
    if azp is not None:
        payload["azp"] = azp
    if uid is not None:
        payload["uid"] = uid
    if scope is not None:
        payload["scope"] = scope
    if groups is not None:
        payload["groups"] = groups
    if extra_claims:
        payload.update(extra_claims)
    headers = {"kid": kid, "typ": typ}
    return jwt.encode(payload, private_key, algorithm=alg, headers=headers)


def _make_verifier(
    rsa_keys,
    *,
    required_groups: tuple[str, ...] = ("hydba-one-users",),
    allowed_subs: tuple[str, ...] = (),
    required_scopes: tuple[str, ...] = ("openid",),
    allowed_origins: tuple[str, ...] = ("https://one.hydba.com", "capacitor://localhost"),
    require_https: bool = True,
) -> HydbaOneTokenVerifier:
    settings = HydbaOneSettings(
        enabled=True,
        issuer=ISSUER,
        audience=AUDIENCE,
        jwks_url=JWKS_URI,
        algorithms=("RS256", "ES256"),
        leeway_seconds=30,
        required_groups=required_groups,
        allowed_subs=allowed_subs,
        required_scopes=required_scopes,
        allowed_origins=allowed_origins,
        require_https=require_https,
    )
    return HydbaOneTokenVerifier(
        settings,
        jwks_fetcher=lambda _url: {"keys": [rsa_keys["valid_jwk"]]},
    )


@pytest.fixture
def hydba_gated_env(monkeypatch, rsa_keys):
    clear_providers()
    clear_hydba_one_verifier_cache()
    _reset_hydba_one_rate_limit()
    ws_tickets._reset_for_tests()

    verifier = _make_verifier(rsa_keys)
    monkeypatch.setattr(
        "hermes_cli.dashboard_auth.routes.get_hydba_one_verifier",
        lambda: verifier,
    )
    monkeypatch.setattr(
        "hermes_cli.dashboard_auth.hydba_one.get_hydba_one_verifier",
        lambda: verifier,
    )

    prev_host = getattr(web_server.app.state, "bound_host", None)
    prev_port = getattr(web_server.app.state, "bound_port", None)
    prev_required = getattr(web_server.app.state, "auth_required", None)
    prev_trusted = getattr(web_server.app.state, "trusted_public_hosts", frozenset())

    web_server.app.state.bound_host = "hermes.hydba.com"
    web_server.app.state.bound_port = 443
    web_server.app.state.auth_required = True
    web_server.app.state.trusted_public_hosts = frozenset({"hermes.hydba.com"})
    monkeypatch.setattr(web_server, "_DASHBOARD_EMBEDDED_CHAT_ENABLED", True)

    client = TestClient(web_server.app, base_url="https://hermes.hydba.com")
    yield client, verifier

    clear_providers()
    clear_hydba_one_verifier_cache()
    _reset_hydba_one_rate_limit()
    ws_tickets._reset_for_tests()
    web_server.app.state.bound_host = prev_host
    web_server.app.state.bound_port = prev_port
    web_server.app.state.auth_required = prev_required
    web_server.app.state.trusted_public_hosts = prev_trusted


# ---------------------------------------------------------------------------
# 1. Valid JWT -> mints single-use ticket bound to hydba-one:{sub}
# ---------------------------------------------------------------------------

def test_valid_jwt_mints_ticket_and_ignores_client_supplied_user_id(hydba_gated_env, rsa_keys):
    client, _verifier = hydba_gated_env
    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        sub="emp-alice-01",
        groups=["hydba-one-users"],
        extra_claims={"email": "alice@hydba.com"},
    )
    resp = client.post(
        "/api/auth/hydba-one/ws-ticket?user_id=spoofed-admin",
        headers={
            "Authorization": f"Bearer {token}",
            "Origin": "https://one.hydba.com",
            "X-User-Id": "spoofed-header",
        },
        json={"user_id": "spoofed-body", "sub": "spoofed-sub"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert isinstance(body.get("ticket"), str) and len(body["ticket"]) >= 32
    assert body["expires_in"] == 30
    assert body["ttl_seconds"] == 30
    assert resp.headers.get("Access-Control-Allow-Origin") == "https://one.hydba.com"
    assert "no-store" in resp.headers.get("Cache-Control", "")

    consumed = ws_tickets.consume_ticket(body["ticket"])
    assert consumed["provider"] == "hydba-one"
    assert consumed["user_id"] == "emp-alice-01"


# ---------------------------------------------------------------------------
# 2-6. Cryptographic & Claim Validation (Expired, Bad Sig, Wrong Iss/Aud/Sub)
# ---------------------------------------------------------------------------

def test_expired_jwt_rejected(hydba_gated_env, rsa_keys):
    client, _ = hydba_gated_env
    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        groups=["hydba-one-users"],
        exp_offset=-60,
        iat_offset=-120,
    )
    resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 401
    assert resp.json()["error"] == "invalid_token"


def test_future_nbf_jwt_rejected(hydba_gated_env, rsa_keys):
    client, _ = hydba_gated_env
    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        groups=["hydba-one-users"],
        nbf_offset=120,
    )
    resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 401
    assert resp.json()["error"] == "invalid_token"


def test_wrong_signature_jwt_rejected(hydba_gated_env, rsa_keys):
    client, _ = hydba_gated_env
    token = _mint_authentik_access_token(
        rsa_keys["wrong_priv"],
        groups=["hydba-one-users"],
    )
    resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 401
    assert resp.json()["error"] == "invalid_token"


def test_symmetric_hs256_jwt_rejected(hydba_gated_env):
    client, _ = hydba_gated_env
    now = int(time.time())
    forged = jwt.encode(
        {
            "iss": ISSUER,
            "sub": "emp-alice",
            "aud": AUDIENCE,
            "azp": AUDIENCE,
            "uid": "uid-1",
            "scope": "openid profile",
            "groups": ["hydba-one-users"],
            "exp": now + 300,
            "iat": now - 5,
        },
        "shared-secret",
        algorithm="HS256",
        headers={"kid": "hydba-key-1"},
    )
    resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {forged}"},
    )
    assert resp.status_code == 401
    assert resp.json()["error"] == "invalid_token"


def test_wrong_issuer_jwt_rejected(hydba_gated_env, rsa_keys):
    client, _ = hydba_gated_env
    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        iss=HERMES_ISSUER,
        groups=["hydba-one-users"],
    )
    resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 401
    assert resp.json()["error"] == "invalid_token"


def test_wrong_audience_jwt_rejected(hydba_gated_env, rsa_keys):
    client, _ = hydba_gated_env
    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        aud="hermes-dashboard",
        azp="hermes-dashboard",
        groups=["hydba-one-users"],
    )
    resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 401
    assert resp.json()["error"] == "invalid_token"


@pytest.mark.parametrize("bad_sub", ["", "   ", "alice:admin", "alice\nadmin"])
def test_missing_or_invalid_sub_rejected(hydba_gated_env, rsa_keys, bad_sub):
    client, _ = hydba_gated_env
    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        sub=bad_sub,
        groups=["hydba-one-users"],
    )
    resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 401
    assert resp.json()["error"] == "invalid_token"


# ---------------------------------------------------------------------------
# Condition 2: Authentik ID Token vs Access Token Structural Distinction
# ---------------------------------------------------------------------------

def test_authentik_id_token_with_at_hash_rejected_even_with_openid_scope(hydba_gated_env, rsa_keys):
    """An Authentik ID token contains at_hash (or c_hash) and must be rejected
    even if scope='openid' is present."""
    client, _ = hydba_gated_env
    id_token_like = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        groups=["hydba-one-users"],
        scope="openid profile",
        extra_claims={"at_hash": "M1234567890abcdef"},
    )
    resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {id_token_like}"},
    )
    assert resp.status_code == 401
    assert resp.json()["error"] == "invalid_token"


@pytest.mark.parametrize(
    "override_kwargs",
    [
        {"uid": None},                     # Authentik ID tokens lack uid
        {"scope": None},                   # Authentik ID tokens lack scope
        {"azp": None},                     # Authentik single-aud ID tokens lack azp
        {"azp": "other-client"},           # azp mismatch with HYDBA ONE client_id
        {"typ": "id_token"},               # Explicit id_token typ header
        {"extra_claims": {"c_hash": "x"}}, # Hybrid-flow ID token c_hash
    ],
)
def test_authentik_id_token_structural_markers_rejected(hydba_gated_env, rsa_keys, override_kwargs):
    client, _ = hydba_gated_env
    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        groups=["hydba-one-users"],
        **override_kwargs,
    )
    resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 401
    assert resp.json()["error"] == "invalid_token"


# ---------------------------------------------------------------------------
# Condition 3 & Test 7: Authorization by verified sub and groups (never email)
# ---------------------------------------------------------------------------

def test_unauthorized_user_missing_required_group_rejected(hydba_gated_env, rsa_keys):
    client, _ = hydba_gated_env
    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        sub="emp-unauthorized",
        groups=["other-department"],
    )
    resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 403
    assert resp.json()["error"] == "insufficient_permissions"


def test_user_authorization_uses_sub_never_email(rsa_keys):
    verifier = _make_verifier(
        rsa_keys,
        required_groups=(),
        allowed_subs=("sub-allowed-employee",),
    )
    # Token with matching email but wrong sub MUST be rejected
    token_wrong_sub = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        sub="sub-impostor",
        extra_claims={"email": "sub-allowed-employee"},
    )
    with pytest.raises(HydbaOneForbiddenError):
        verifier.verify_access_token(token_wrong_sub)

    # Token with matching verified sub is allowed even with different email
    token_right_sub = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        sub="sub-allowed-employee",
        extra_claims={"email": "changed-address@hydba.com"},
    )
    identity = verifier.verify_access_token(token_right_sub)
    assert identity.sub == "sub-allowed-employee"
    assert identity.user_id == "sub-allowed-employee"


def test_inactive_authentik_account_rejected(hydba_gated_env, rsa_keys):
    client, _ = hydba_gated_env
    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        sub="emp-disabled",
        groups=["hydba-one-users"],
        ak_active=False,
    )
    resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 403
    assert resp.json()["error"] == "insufficient_permissions"


# ---------------------------------------------------------------------------
# HTTPS enforcement, Rate Limiting, and Explicit CORS / WS Origin Allowlist
# ---------------------------------------------------------------------------

def test_plain_http_request_rejected_when_https_required(hydba_gated_env, rsa_keys):
    _https_client, _ = hydba_gated_env
    http_client = TestClient(web_server.app, base_url="http://hermes.hydba.com")
    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        groups=["hydba-one-users"],
    )
    resp = http_client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 400
    assert resp.json()["error"] == "https_required"


def test_rate_limiting_blocks_excessive_ticket_requests(hydba_gated_env, rsa_keys, monkeypatch):
    client, _ = hydba_gated_env
    monkeypatch.setattr("hermes_cli.dashboard_auth.routes._HYDBA_ONE_RATE_MAX", 3)
    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        groups=["hydba-one-users"],
    )
    for _ in range(3):
        r = client.post(
            "/api/auth/hydba-one/ws-ticket",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r.status_code == 200
    r4 = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r4.status_code == 429
    assert r4.json()["error"] == "rate_limited"
    assert r4.headers.get("Retry-After") == "60"


def test_cors_and_ws_origin_explicit_allowlist_rejects_wildcards_and_unknown_origins(
    hydba_gated_env, rsa_keys
):
    client, _ = hydba_gated_env
    assert normalize_explicit_origin("*") == ""
    assert normalize_explicit_origin("https://*.hydba.com") == ""

    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        sub="emp-origin-test",
        groups=["hydba-one-users"],
    )

    # 1. Disallowed HTTP Origin on POST -> 403
    bad_post = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={
            "Authorization": f"Bearer {token}",
            "Origin": "https://evil.example.com",
        },
    )
    assert bad_post.status_code == 403
    assert bad_post.json()["error"] == "origin_not_allowed"
    assert "Access-Control-Allow-Origin" not in bad_post.headers

    # 2. Allowed Capacitor Origin on OPTIONS preflight -> 204 with exact origin
    ok_preflight = client.options(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Origin": "capacitor://localhost"},
    )
    assert ok_preflight.status_code == 204
    assert ok_preflight.headers.get("Access-Control-Allow-Origin") == "capacitor://localhost"

    # 3. Mint ticket and test WebSocket upgrade with allowed vs disallowed Origin
    mint_resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={
            "Authorization": f"Bearer {token}",
            "Origin": "capacitor://localhost",
        },
    )
    assert mint_resp.status_code == 200
    ticket_allowed = mint_resp.json()["ticket"]

    with client.websocket_connect(
        f"/api/ws?{urlencode({'ticket': ticket_allowed})}",
        headers={"Host": "hermes.hydba.com", "Origin": "capacitor://localhost"},
    ) as ws:
        ready = ws.receive_json()
        assert ready["params"]["type"] == "gateway.ready"

    # 4. Disallowed Origin on WebSocket upgrade (even non-http capacitor://evil) -> 4403
    mint_resp2 = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {token}"},
    )
    ticket_bad_origin = mint_resp2.json()["ticket"]
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(
            f"/api/ws?{urlencode({'ticket': ticket_bad_origin})}",
            headers={"Host": "hermes.hydba.com", "Origin": "capacitor://evil-app"},
        ):
            pass
    assert exc_info.value.code == 4403


# ---------------------------------------------------------------------------
# 8-11. Ticket Expiry, Single-Use Replay Protection, and Missing Ticket
# ---------------------------------------------------------------------------

def test_expired_ticket_rejected_on_websocket_upgrade(hydba_gated_env, rsa_keys, monkeypatch):
    client, _ = hydba_gated_env
    clock = [time.time()]
    monkeypatch.setattr(ws_tickets.time, "time", lambda: clock[0])

    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        sub="emp-exp-ticket",
        groups=["hydba-one-users"],
    )
    resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    ticket = resp.json()["ticket"]

    # Advance past 30s TTL
    clock[0] += ws_tickets.TTL_SECONDS + 1.0
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(
            f"/api/ws?{urlencode({'ticket': ticket})}",
            headers={"Host": "hermes.hydba.com"},
        ):
            pass
    assert exc_info.value.code == 4401


def test_reused_ticket_rejected_on_second_websocket_upgrade(hydba_gated_env, rsa_keys):
    client, _ = hydba_gated_env
    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        sub="emp-single-use",
        groups=["hydba-one-users"],
    )
    resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {token}"},
    )
    ticket = resp.json()["ticket"]

    with client.websocket_connect(
        f"/api/ws?{urlencode({'ticket': ticket})}",
        headers={"Host": "hermes.hydba.com"},
    ) as ws:
        assert ws.receive_json()["params"]["type"] == "gateway.ready"

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(
            f"/api/ws?{urlencode({'ticket': ticket})}",
            headers={"Host": "hermes.hydba.com"},
        ):
            pass
    assert exc_info.value.code == 4401


def test_websocket_without_ticket_rejected(hydba_gated_env):
    client, _ = hydba_gated_env
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(
            "/api/ws",
            headers={"Host": "hermes.hydba.com"},
        ):
            pass
    assert exc_info.value.code == 4401


def test_hydba_one_bearer_token_does_not_authenticate_dashboard_api_routes(
    hydba_gated_env, rsa_keys
):
    """A HYDBA ONE Bearer token is ONLY accepted at /api/auth/hydba-one/ws-ticket,
    never on general dashboard /api/* routes."""
    client, _ = hydba_gated_env
    token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        sub="emp-scoped",
        groups=["hydba-one-users"],
    )
    resp = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 401


# ---------------------------------------------------------------------------
# 14-15. Compatibility with existing self-hosted OIDC and Basic Auth providers
# ---------------------------------------------------------------------------

def test_compatibility_with_self_hosted_oidc_and_basic_auth_providers(
    hydba_gated_env, rsa_keys
):
    client, _ = hydba_gated_env

    self_hosted = SelfHostedOIDCProvider(
        issuer="https://auth.hydba.com/application/o/hermes/",
        client_id="hermes-dashboard",
    )
    basic = BasicAuthProvider(
        username="admin",
        password_hash=hash_password("correct-horse-battery-staple"),
        secret=b"0123456789abcdef0123456789abcdef",
    )
    register_provider(self_hosted)
    register_provider(basic)

    # 1. /api/auth/providers lists self-hosted and basic unchanged
    providers_resp = client.get("/api/auth/providers")
    assert providers_resp.status_code == 200
    provider_names = [p["name"] for p in providers_resp.json()["providers"]]
    assert provider_names == ["self-hosted", "basic"]
    assert get_provider("self-hosted") is self_hosted
    assert get_provider("basic") is basic
    assert len(list_providers()) == 2

    # 2. Basic Auth login -> cookie session -> /api/auth/me & /api/auth/ws-ticket work
    login_resp = client.post(
        "/auth/password-login",
        json={
            "provider": "basic",
            "username": "admin",
            "password": "correct-horse-battery-staple",
        },
    )
    assert login_resp.status_code == 200
    assert login_resp.json()["ok"] is True

    me_resp = client.get("/api/auth/me")
    assert me_resp.status_code == 200
    assert me_resp.json()["provider"] == "basic"
    assert me_resp.json()["user_id"] == "admin"

    dash_ticket_resp = client.post("/api/auth/ws-ticket")
    assert dash_ticket_resp.status_code == 200
    dash_ticket = dash_ticket_resp.json()["ticket"]
    consumed_dash = ws_tickets.consume_ticket(dash_ticket)
    assert consumed_dash["provider"] == "basic"
    assert consumed_dash["user_id"] == "admin"

    # 3. HYDBA ONE ticket exchange works simultaneously alongside dashboard providers
    hydba_token = _mint_authentik_access_token(
        rsa_keys["valid_priv"],
        sub="emp-coexist-99",
        groups=["hydba-one-users"],
    )
    hydba_ticket_resp = client.post(
        "/api/auth/hydba-one/ws-ticket",
        headers={"Authorization": f"Bearer {hydba_token}"},
    )
    assert hydba_ticket_resp.status_code == 200
    consumed_hydba = ws_tickets.consume_ticket(hydba_ticket_resp.json()["ticket"])
    assert consumed_hydba["provider"] == "hydba-one"
    assert consumed_hydba["user_id"] == "emp-coexist-99"