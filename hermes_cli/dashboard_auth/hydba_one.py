"""HYDBA ONE non-interactive OIDC access-token verification and authorization.

Validates Authentik-issued OAuth2/OIDC access tokens presented to
``POST /api/auth/hydba-one/ws-ticket`` so an employee already signed in to
HYDBA ONE can obtain a single-use WebSocket upgrade ticket without a second
interactive login and without shared administrative credentials.

Security properties:
- Asymmetric JWS algorithms only (``RS256``, ``ES256``, ``RS384``, ``RS512``,
  ``ES384``, ``ES512``); ``HS256`` and ``none`` are unconditionally rejected.
- OIDC discovery and ``jwks_uri`` are origin-pinned to the configured ``issuer``
  and must use ``https://`` (except loopback during local tests).
- Strict Authentik Access-Token vs ID-Token distinction based on Authentik's
  token construction (``IDToken.to_access_token`` vs ``IDToken.to_jwt``):
    1. Rejects JOSE header ``typ`` values denoting ID tokens (``id_token``,
       ``id+jwt``); only ``jwt``, ``at+jwt``, ``application/at+jwt`` allowed.
    2. Rejects tokens carrying ID-token hash claims (``at_hash``, ``c_hash``).
    3. Requires a non-empty token instance identifier ``uid`` (injected by
       Authentik's ``IDToken.to_access_token``) or ``jti`` (RFC 9068).
    4. Requires ``azp`` equal to the configured ``audience`` (``client_id``),
       which Authentik's ``to_access_token`` sets unconditionally.
    5. Requires a non-empty ``scope`` (or ``scp``) claim.
- User identity is derived exclusively from the verified ``sub`` claim
  (canonical gateway identity: ``hydba-one:<sub>``). Authorization uses only
  verified JWT claims (``sub``, ``groups``, ``scope``, ``ak_active``) — never
  ``email`` or client-supplied parameters.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
import jwt

from hermes_cli.dashboard_auth.base import ProviderError
from plugins.dashboard_auth._shared import (
    JWKS_CACHE_SECONDS as _JWKS_CACHE_TTL_SECONDS,
    load_config_section,
    resolve_env_or_cfg,
)

logger = logging.getLogger(__name__)

HYDBA_ONE_PROVIDER_NAME = "hydba-one"
HYDBA_ONE_WS_TICKET_PATH = "/api/auth/hydba-one/ws-ticket"
HYDBA_ONE_AUTH_WS_TICKET_PATH = "/auth/hydba-one/ws-ticket"

# Asymmetric JWS signing algorithms permitted for OIDC JWT verification.
_ALLOWED_ALGS: tuple[str, ...] = ("RS256", "ES256", "RS384", "RS512", "ES384", "ES512")

_DISCOVERY_TTL_SECONDS = 3600
_HTTP_TIMEOUT_SECONDS = 10.0
_CLOCK_SKEW_LEEWAY_SECONDS = 30
_MAX_TOKEN_LENGTH = 16384
_MAX_SUB_LENGTH = 255
_ALLOWED_TYP_HEADERS = frozenset({"jwt", "at+jwt", "application/at+jwt"})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class HydbaOneAuthError(Exception):
    """Base error for HYDBA ONE token verification / authorization failures."""


class HydbaOneConfigError(HydbaOneAuthError):
    """HYDBA ONE integration is not configured or has invalid configuration."""


class HydbaOneInvalidTokenError(HydbaOneAuthError):
    """Token is missing, expired, forged, an ID token, or fails claim validation."""


class HydbaOneForbiddenError(HydbaOneAuthError):
    """Token is cryptographically valid for HYDBA ONE, but the user is not authorized."""


@dataclass(frozen=True)
class VerifiedHydbaOneIdentity:
    """Verified employee identity extracted from an Authentik access token."""

    user_id: str
    provider: str = HYDBA_ONE_PROVIDER_NAME
    scopes: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()
    uid: str = ""

    @property
    def sub(self) -> str:
        return self.user_id

    @property
    def gateway_auth_user_id(self) -> str:
        return f"{self.provider}:{self.user_id}"


@dataclass(frozen=True)
class HydbaOneSettings:
    """Resolved, immutable configuration for HYDBA ONE authentication."""

    issuer: str
    audience: str
    enabled: bool = True
    jwks_url: str = ""
    algorithms: tuple[str, ...] = _ALLOWED_ALGS
    leeway_seconds: int = _CLOCK_SKEW_LEEWAY_SECONDS
    required_scopes: tuple[str, ...] = ("openid",)
    allowed_groups: tuple[str, ...] = ()
    required_groups: tuple[str, ...] = ()
    allowed_subs: tuple[str, ...] = ()
    allowed_origins: tuple[str, ...] = ()
    require_https: bool = True

    def __post_init__(self) -> None:
        if self.required_groups and not self.allowed_groups:
            object.__setattr__(self, "allowed_groups", tuple(self.required_groups))
        elif self.allowed_groups and not self.required_groups:
            object.__setattr__(self, "required_groups", tuple(self.allowed_groups))


def _is_loopback_url(url: str) -> bool:
    hostname = (urlparse(url).hostname or "").lower()
    return hostname in _LOOPBACK_HOSTS


def _require_https_or_loopback(url: str, *, field: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme == "https" or (parsed.scheme == "http" and _is_loopback_url(url)):
        return
    raise ValueError(f"{field} must use https:// (or http://localhost for local testing); got {url!r}")


def _require_same_origin(endpoint: str, issuer: str, *, field: str) -> None:
    _require_https_or_loopback(endpoint, field=field)
    ep, iss = urlparse(endpoint), urlparse(issuer)
    if (ep.scheme, (ep.hostname or "").lower(), ep.port) != (
        iss.scheme,
        (iss.hostname or "").lower(),
        iss.port,
    ):
        raise ProviderError(
            f"HYDBA ONE OIDC discovery {field} origin {ep.scheme}://{ep.netloc} "
            f"does not match issuer origin {iss.scheme}://{iss.netloc}"
        )


def _parse_csv_or_seq(raw: Any) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",")]
    elif isinstance(raw, (list, tuple, set, frozenset)):
        items = [str(part).strip() for part in raw if part is not None]
    else:
        return ()
    return tuple(item for item in items if item)


def _parse_scopes_setting(raw: Any) -> tuple[str, ...]:
    if raw is None or raw == "":
        return ("openid",)
    if isinstance(raw, str):
        # Accept comma- or space-delimited scope lists.
        items = [part.strip() for chunk in raw.split(",") for part in chunk.split()]
    elif isinstance(raw, (list, tuple, set, frozenset)):
        items = [str(part).strip() for part in raw if part is not None]
    else:
        return ("openid",)
    cleaned = tuple(item for item in items if item)
    return cleaned or ("openid",)


def normalize_explicit_origin(origin: str) -> str:
    """Validate and normalize one explicit origin (``<scheme>://<host>[:<port>]``).

    Wildcards (``*``), paths, queries, fragments, credentials, and bare hosts
    are rejected (returning ``""``) so CORS / WebSocket origin checks never weaken.
    """
    raw = (origin or "").strip()
    if not raw or "*" in raw:
        return ""
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    hostname = (parsed.hostname or "").lower()
    if not scheme or not hostname:
        return ""
    if parsed.username or parsed.password or parsed.params or parsed.query or parsed.fragment:
        return ""
    if parsed.path not in ("", "/"):
        return ""
    try:
        port = parsed.port
    except ValueError:
        return ""
    netloc = f"[{hostname}]" if ":" in hostname else hostname
    if port is not None:
        default_port = (scheme == "https" and port == 443) or (scheme == "http" and port == 80)
        if not default_port:
            netloc = f"{netloc}:{port}"
    return f"{scheme}://{netloc}"


def _parse_allowed_origins(raw: Any) -> tuple[str, ...]:
    candidates = _parse_csv_or_seq(raw)
    normalized: list[str] = []
    for candidate in candidates:
        norm = normalize_explicit_origin(candidate)
        if not norm:
            raise ValueError(f"Invalid or wildcard origin is not allowed: {candidate!r}")
        if norm not in normalized:
            normalized.append(norm)
    return tuple(normalized)


def load_hydba_one_settings() -> Optional[HydbaOneSettings]:
    """Load HYDBA ONE settings from ``config.yaml`` (``dashboard.hydba_one``) + env bridge.

    Returns ``None`` when neither ``issuer`` nor ``audience`` is configured, or raises
    :class:`HydbaOneConfigError` if partially/invalidly configured.
    """
    section = load_config_section(logger, "dashboard-auth-hydba-one", "dashboard", "hydba_one")
    if section.get("enabled") is False:
        return None

    issuer = resolve_env_or_cfg("HERMES_HYDBA_ONE_ISSUER", section.get("issuer", "")).strip()
    audience = resolve_env_or_cfg("HERMES_HYDBA_ONE_AUDIENCE", section.get("audience", "")).strip()
    if not issuer and not audience:
        return None
    if not issuer or not audience:
        raise HydbaOneConfigError(
            "Both dashboard.hydba_one.issuer (HERMES_HYDBA_ONE_ISSUER) and "
            "dashboard.hydba_one.audience (HERMES_HYDBA_ONE_AUDIENCE) must be configured."
        )
    try:
        _require_https_or_loopback(issuer, field="dashboard.hydba_one.issuer")
    except ValueError as exc:
        raise HydbaOneConfigError(str(exc)) from exc

    raw_scopes = os.environ.get("HERMES_HYDBA_ONE_REQUIRED_SCOPES", "").strip() or section.get("required_scopes")
    raw_groups = os.environ.get("HERMES_HYDBA_ONE_ALLOWED_GROUPS", "").strip() or section.get("allowed_groups")
    raw_subs = (
        os.environ.get("HERMES_HYDBA_ONE_ALLOWED_SUBS", "").strip()
        or section.get("allowed_subs")
        or section.get("allowed_users")
    )
    raw_origins = os.environ.get("HERMES_HYDBA_ONE_ALLOWED_ORIGINS", "").strip() or section.get("allowed_origins")

    try:
        allowed_origins = _parse_allowed_origins(raw_origins)
    except ValueError as exc:
        raise HydbaOneConfigError(f"Invalid dashboard.hydba_one.allowed_origins: {exc}") from exc

    return HydbaOneSettings(
        issuer=issuer.rstrip("/"),
        audience=audience,
        required_scopes=_parse_scopes_setting(raw_scopes),
        allowed_groups=_parse_csv_or_seq(raw_groups),
        allowed_subs=_parse_csv_or_seq(raw_subs),
        allowed_origins=allowed_origins,
    )


def is_allowed_hydba_one_origin(origin: str, settings: Optional[HydbaOneSettings] = None) -> bool:
    """True when ``origin`` exactly matches an entry in the explicit HYDBA ONE allowlist."""
    if not origin:
        return False
    try:
        if settings is None:
            verifier = get_hydba_one_verifier()
            settings = verifier.settings if verifier is not None else load_hydba_one_settings()
    except HydbaOneConfigError:
        return False
    if settings is None or not settings.allowed_origins:
        return False
    normalized = normalize_explicit_origin(origin)
    if not normalized:
        return False
    return normalized in settings.allowed_origins


def _validate_canonical_sub(raw_sub: Any) -> str:
    """Validate and return the canonical ``sub`` claim (never ``email``)."""
    if not isinstance(raw_sub, str):
        raise HydbaOneInvalidTokenError("Token 'sub' claim must be a string.")
    sub = raw_sub.strip()
    if not sub or len(sub) > _MAX_SUB_LENGTH:
        raise HydbaOneInvalidTokenError("Token 'sub' claim is empty or exceeds maximum length.")
    if ":" in sub or any(ord(ch) <= 32 or ord(ch) == 127 for ch in sub):
        raise HydbaOneInvalidTokenError("Token 'sub' claim contains forbidden characters.")
    return sub


def _extract_verified_scopes(claims: dict[str, Any]) -> tuple[str, ...]:
    """Extract scopes from a verified JWT access token; raises if absent/malformed."""
    raw_scope = claims.get("scope")
    if isinstance(raw_scope, str):
        scopes = tuple(part for part in raw_scope.split() if part)
        if scopes:
            return scopes
    raw_scp = claims.get("scp")
    if isinstance(raw_scp, list) and all(isinstance(item, str) and item.strip() for item in raw_scp):
        scopes = tuple(item.strip() for item in raw_scp)
        if scopes:
            return scopes
    raise HydbaOneInvalidTokenError("Token is missing a valid 'scope' claim (not an access token).")


def _extract_verified_groups(claims: dict[str, Any]) -> tuple[str, ...]:
    """Extract verified groups list from JWT claims."""
    raw_groups = claims.get("groups")
    if raw_groups is None:
        return ()
    if not isinstance(raw_groups, list) or not all(isinstance(g, str) for g in raw_groups):
        raise HydbaOneInvalidTokenError("Token 'groups' claim must be a list of strings.")
    return tuple(g.strip() for g in raw_groups if g.strip())


def _enforce_authentik_access_token_contract(
    header: dict[str, Any],
    claims: dict[str, Any],
    *,
    expected_audience: str,
) -> tuple[str, tuple[str, ...]]:
    """Distinguish an Authentik OAuth2 access token from an OIDC ID token.

    In Authentik (``authentik/providers/oauth2/id_token.py``):
    - ``IDToken.to_access_token()`` builds the access token from ``to_dict()``
      before ``at_hash`` is computed, and unconditionally sets:
        * ``azp = provider.client_id``
        * ``uid = generate_id()`` (unique token instance ID)
        * ``scope = " ".join(token.scope)``
    - ``IDToken.to_jwt()`` serializes the ID token (which carries ``at_hash`` /
      ``c_hash`` and lacks ``uid`` and ``scope``).

    Checking ``scope`` alone is insufficient because custom property mappings
    could inject a ``scope`` attribute. We therefore enforce all four structural
    invariants simultaneously.
    """
    typ = header.get("typ")
    if typ is not None:
        if not isinstance(typ, str) or typ.strip().lower() not in _ALLOWED_TYP_HEADERS:
            raise HydbaOneInvalidTokenError(f"Unsupported JWT 'typ' header: {typ!r}")

    # 1. ID-token hash claims are only present in ID tokens.
    if "at_hash" in claims or "c_hash" in claims:
        raise HydbaOneInvalidTokenError("ID token claims ('at_hash'/'c_hash') are not permitted on access tokens.")

    # 2. Authentik access tokens carry a per-token 'uid' (or RFC 9068 'jti'); ID tokens do not.
    raw_uid = claims.get("uid") if "uid" in claims else claims.get("jti")
    if not isinstance(raw_uid, str) or not raw_uid.strip():
        raise HydbaOneInvalidTokenError("Token is missing access-token identifier ('uid'/'jti'); ID tokens are rejected.")

    # 3. Authentik's to_access_token() unconditionally sets azp = provider.client_id.
    azp = claims.get("azp")
    if not isinstance(azp, str) or azp.strip() != expected_audience:
        raise HydbaOneInvalidTokenError("Token 'azp' claim is missing or does not match expected client_id.")

    # 4. Access tokens carry granted OAuth scopes.
    scopes = _extract_verified_scopes(claims)
    return raw_uid.strip(), scopes


class HydbaOneTokenVerifier:
    """Cryptographic JWT verifier and authorization gate for HYDBA ONE access tokens."""

    def __init__(self, settings: HydbaOneSettings, *, jwks_fetcher: Optional[Any] = None) -> None:
        _require_https_or_loopback(settings.issuer, field="issuer")
        if not settings.audience:
            raise ValueError("audience must be non-empty")
        self._settings = settings
        self._issuer = settings.issuer.rstrip("/")
        self._audience = settings.audience
        self._jwks_fetcher = jwks_fetcher
        self._discovery_cache: Optional[tuple[dict[str, str], float]] = None
        self._jwk_client: Optional[jwt.PyJWKClient] = None
        self._jwk_client_uri: str = ""
        self._lock = threading.Lock()

    @property
    def settings(self) -> HydbaOneSettings:
        return self._settings

    def _discover(self) -> dict[str, str]:
        if self._settings.jwks_url:
            _require_same_origin(self._settings.jwks_url, self._issuer, field="jwks_uri")
            return {
                "issuer": f"{self._issuer}/",
                "jwks_uri": self._settings.jwks_url,
            }
        now = time.monotonic()
        with self._lock:
            if self._discovery_cache and (now - self._discovery_cache[1]) < _DISCOVERY_TTL_SECONDS:
                return self._discovery_cache[0]

        discovery_url = f"{self._issuer}/.well-known/openid-configuration"
        try:
            with httpx.Client(timeout=_HTTP_TIMEOUT_SECONDS) as client:
                resp = client.get(discovery_url)
        except httpx.HTTPError as exc:
            raise ProviderError(f"HYDBA ONE OIDC discovery request to {discovery_url} failed: {exc}") from exc

        if resp.status_code >= 500:
            raise ProviderError(f"HYDBA ONE OIDC discovery returned HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise ProviderError(
                f"HYDBA ONE OIDC discovery returned HTTP {resp.status_code}: {resp.text[:200]}"
            )
        try:
            doc = resp.json()
        except ValueError as exc:
            raise ProviderError(f"HYDBA ONE OIDC discovery returned non-JSON body: {exc}") from exc
        if not isinstance(doc, dict):
            raise ProviderError("HYDBA ONE OIDC discovery document is not a JSON object")

        discovered_issuer = str(doc.get("issuer") or "").strip()
        if not discovered_issuer or discovered_issuer.rstrip("/") != self._issuer:
            raise ProviderError(
                f"HYDBA ONE OIDC discovery issuer mismatch: expected {self._issuer!r}, got {discovered_issuer!r}"
            )

        jwks_uri = str(doc.get("jwks_uri") or "").strip()
        if not jwks_uri:
            raise ProviderError(f"HYDBA ONE OIDC discovery at {discovery_url} is missing 'jwks_uri'")
        _require_same_origin(jwks_uri, self._issuer, field="jwks_uri")

        endpoints = {
            "issuer": discovered_issuer,
            "jwks_uri": jwks_uri,
        }
        with self._lock:
            self._discovery_cache = (endpoints, now)
        return endpoints

    def _get_jwk_client(self, jwks_uri: str) -> jwt.PyJWKClient:
        with self._lock:
            if self._jwk_client is None or self._jwk_client_uri != jwks_uri:
                self._jwk_client = jwt.PyJWKClient(
                    jwks_uri,
                    cache_jwk_set=True,
                    lifespan=_JWKS_CACHE_TTL_SECONDS,
                    headers={"User-Agent": "Hermes-OIDC/1.0"},
                )
                self._jwk_client_uri = jwks_uri
            return self._jwk_client

    def verify_access_token(self, token: str) -> VerifiedHydbaOneIdentity:
        """Verify an Authentik JWT access token and enforce HYDBA ONE authorization."""
        if not isinstance(token, str):
            raise HydbaOneInvalidTokenError("Bearer token must be a string.")
        cleaned = token.strip()
        if not cleaned or len(cleaned) > _MAX_TOKEN_LENGTH:
            raise HydbaOneInvalidTokenError("Bearer token is empty or exceeds maximum length.")

        try:
            header = jwt.get_unverified_header(cleaned)
        except jwt.exceptions.DecodeError as exc:
            raise HydbaOneInvalidTokenError("Malformed JWT header.") from exc

        alg = header.get("alg")
        kid = header.get("kid")
        if alg not in _ALLOWED_ALGS or not isinstance(kid, str) or not kid.strip():
            raise HydbaOneInvalidTokenError("Disallowed JWT algorithm or missing 'kid' header.")

        endpoints = self._discover()
        try:
            if self._jwks_fetcher is not None:
                jwks_data = self._jwks_fetcher(endpoints["jwks_uri"])
                jwk_set = jwt.PyJWKSet.from_dict(jwks_data)
                signing_key = jwk_set[kid]
            else:
                jwk_client = self._get_jwk_client(endpoints["jwks_uri"])
                signing_key = jwk_client.get_signing_key_from_jwt(cleaned)
        except jwt.exceptions.PyJWKClientConnectionError as exc:
            raise ProviderError(f"HYDBA ONE JWKS endpoint unreachable: {exc}") from exc
        except (jwt.PyJWTError, KeyError, ValueError) as exc:
            raise HydbaOneInvalidTokenError("Could not resolve signing key from JWKS.") from exc

        discovered_issuer = endpoints["issuer"]
        allowed_issuers = list(dict.fromkeys((discovered_issuer, self._issuer, f"{self._issuer}/")))
        try:
            claims = jwt.decode(
                cleaned,
                signing_key.key,
                algorithms=list(_ALLOWED_ALGS),
                audience=self._audience,
                issuer=allowed_issuers,
                leeway=_CLOCK_SKEW_LEEWAY_SECONDS,
                options={
                    "require": ["exp", "iat", "iss", "aud", "sub"],
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_nbf": True,
                    "verify_iat": True,
                    "verify_aud": True,
                    "verify_iss": True,
                },
            )
        except jwt.ExpiredSignatureError as exc:
            raise HydbaOneInvalidTokenError("Access token has expired.") from exc
        except jwt.ImmatureSignatureError as exc:
            raise HydbaOneInvalidTokenError("Access token is not yet valid (nbf/iat).") from exc
        except jwt.InvalidIssuerError as exc:
            raise HydbaOneInvalidTokenError("Access token issuer is invalid.") from exc
        except jwt.InvalidAudienceError as exc:
            raise HydbaOneInvalidTokenError("Access token audience is invalid.") from exc
        except jwt.PyJWTError as exc:
            raise HydbaOneInvalidTokenError("Access token signature or claims validation failed.") from exc

        if not isinstance(claims, dict):
            raise HydbaOneInvalidTokenError("Access token payload is not a JSON object.")

        token_uid, scopes = _enforce_authentik_access_token_contract(
            header, claims, expected_audience=self._audience
        )
        sub = _validate_canonical_sub(claims.get("sub"))
        groups = _extract_verified_groups(claims)

        # Account active check if Authentik includes ak_active claim.
        if claims.get("ak_active") is False:
            raise HydbaOneForbiddenError("User account is marked inactive in Authentik.")

        # Required scopes check.
        scope_set = set(scopes)
        if any(req_scope not in scope_set for req_scope in self._settings.required_scopes):
            raise HydbaOneForbiddenError("Access token lacks required HYDBA ONE scopes.")

        # Group-based authorization check (from verified JWT groups claim only).
        if self._settings.allowed_groups:
            if not (set(groups) & set(self._settings.allowed_groups)):
                raise HydbaOneForbiddenError("User is not a member of any authorized HYDBA ONE group.")

        # User-level authorization check (from verified JWT sub claim only — never email).
        if self._settings.allowed_subs:
            if sub not in self._settings.allowed_subs:
                raise HydbaOneForbiddenError("User 'sub' is not authorized to access HYDBA ONE.")

        return VerifiedHydbaOneIdentity(
            user_id=sub,
            provider=HYDBA_ONE_PROVIDER_NAME,
            scopes=scopes,
            groups=groups,
            uid=token_uid,
        )


_verifier_lock = threading.Lock()
_cached_verifier: Optional[tuple[str, HydbaOneSettings, HydbaOneTokenVerifier]] = None


def _current_home_key() -> str:
    try:
        from hermes_constants import get_hermes_home
        return str(get_hermes_home().resolve())
    except Exception:
        return ""


def get_hydba_one_verifier() -> Optional[HydbaOneTokenVerifier]:
    """Return a cached :class:`HydbaOneTokenVerifier` for the active profile/config, or ``None``."""
    global _cached_verifier
    settings = load_hydba_one_settings()
    if settings is None:
        return None
    home_key = _current_home_key()
    with _verifier_lock:
        if _cached_verifier is not None and _cached_verifier[0] == home_key and _cached_verifier[1] == settings:
            return _cached_verifier[2]
        verifier = HydbaOneTokenVerifier(settings)
        _cached_verifier = (home_key, settings, verifier)
        return verifier


def clear_hydba_one_verifier_cache() -> None:
    """Clear the cached verifier instance (for test isolation)."""
    global _cached_verifier
    with _verifier_lock:
        _cached_verifier = None