"""Opt-in structured diagnostics for HYDBA ONE -> Hermes -> hydba-crm (`search_customer`).

Disabled by default; enable via ``HERMES_HYDBA_CRM_DIAGNOSTICS=1``.
Restricted strictly to HYDBA ONE sessions (``hydba-one:*``).

Privacy invariant: never logs tokens, private keys, personal identities (``sub``,
``user_id``, emails), MCP tool arguments, or customer payload fields.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Iterable, Mapping, Optional

from tools.hydba_delegation import (
    HYDBA_CRM_SEARCH_CUSTOMER_TOOL_NAME,
    is_hydba_crm_authenticated_for_agent,
    is_hydba_delegation_configured,
)
from tools.hydba_identity_context import (
    extract_verified_hydba_one_user_id,
    get_hydba_identity,
    get_hydba_session_id,
)

HYDBA_CRM_DIAGNOSTICS_ENV_VAR = "HERMES_HYDBA_CRM_DIAGNOSTICS"

CANONICAL_SEARCH_CUSTOMER_NAME = "mcp__hydba_crm__search_customer"
LEGACY_SEARCH_CUSTOMER_NAME = HYDBA_CRM_SEARCH_CUSTOMER_TOOL_NAME  # "mcp_hydba_crm_search_customer"
SEARCH_CUSTOMER_TOOL_NAMES = frozenset(
    {
        CANONICAL_SEARCH_CUSTOMER_NAME,
        LEGACY_SEARCH_CUSTOMER_NAME,
    }
)

_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})
_TURN_DIAG_ATTR = "_hydba_crm_turn_diag"

# Fixed allowlist of safe result status tokens; raw error text or customer data is never logged.
_SAFE_STATUS_MAP = {
    "found": "found",
    "not_found": "not_found",
    "multiple_matches": "multiple_matches",
    "ok": "ok",
    "error": "error",
}
_SAFE_ERROR_CODE_MAP = {
    "AUTHENTICATION_FAILED": "auth_error",
    "PERMISSION_DENIED": "permission_denied",
    "CUSTOMER_OUTSIDE_PORTFOLIO": "outside_portfolio",
    "CUSTOMER_NOT_FOUND": "not_found",
    "AMBIGUOUS_CUSTOMER": "multiple_matches",
    "INVALID_QUERY": "validation_error",
    "INVALID_LIMIT": "validation_error",
    "UNSUPPORTED_FIELDS": "validation_error",
    "VALIDATION_ERROR": "validation_error",
    "CRM_INTERNAL_ERROR": "upstream_error",
}

logger = logging.getLogger("hydba.crm.diagnostics")


def is_hydba_crm_diagnostics_enabled() -> bool:
    """Return True only when ``HERMES_HYDBA_CRM_DIAGNOSTICS`` is explicitly enabled."""
    raw = os.environ.get(HYDBA_CRM_DIAGNOSTICS_ENV_VAR, "")
    return str(raw).strip().lower() in _TRUTHY_VALUES


def is_hydba_one_identity(identity: Any) -> bool:
    """Return True iff *identity* belongs to the ``hydba-one:`` provider namespace."""
    return isinstance(identity, str) and identity.startswith("hydba-one:")


def is_hydba_one_agent(agent: Any) -> bool:
    """Return True iff *agent* carries a ``hydba-one:`` identity."""
    return agent is not None and is_hydba_one_identity(getattr(agent, "_user_id", None))


def _name_variant(names: Iterable[str]) -> str:
    present = set(names)
    has_double = CANONICAL_SEARCH_CUSTOMER_NAME in present
    has_single = LEGACY_SEARCH_CUSTOMER_NAME in present
    if has_double and has_single:
        return "both"
    if has_double:
        return "double_underscore"
    if has_single:
        return "single_underscore"
    return "none"


def _extract_tool_names(tools_list: Optional[Iterable[Any]]) -> set[str]:
    names: set[str] = set()
    for entry in tools_list or ():
        if isinstance(entry, str):
            if entry:
                names.add(entry)
            continue
        if isinstance(entry, Mapping):
            fn = entry.get("function")
            if isinstance(fn, Mapping) and isinstance(fn.get("name"), str) and fn["name"]:
                names.add(fn["name"])
            elif isinstance(entry.get("name"), str) and entry["name"]:
                names.add(entry["name"])
    return names


def _inspect_registry_registration() -> tuple[bool, str, bool]:
    """Return ``(registered, variant, deferrable_by_tool_search)`` for ``search_customer``."""
    try:
        from tools.registry import registry

        matched: list[str] = []
        for candidate in (CANONICAL_SEARCH_CUSTOMER_NAME, LEGACY_SEARCH_CUSTOMER_NAME):
            if registry.get_entry(candidate) is not None:
                matched.append(candidate)
        variant = _name_variant(matched)
        registered = bool(matched)
        deferrable = False
        if registered:
            try:
                from tools.tool_search import is_deferrable_tool_name, load_config_readonly

                defer_tools = load_config_readonly().effective_defer_tools
                deferrable = any(
                    is_deferrable_tool_name(name, defer_tools) for name in matched
                )
            except Exception:
                # Mirror tools/tool_search.py:160-162 when optional stemmer deps are absent.
                deferrable = any(
                    isinstance(getattr(registry.get_entry(name), "toolset", None), str)
                    and str(getattr(registry.get_entry(name), "toolset", "")).startswith("mcp-")
                    for name in matched
                )
        return registered, variant, deferrable
    except Exception:
        return False, "none", False


def _inspect_tool_search_state(visible_names: set[str], deferrable: bool) -> tuple[bool, bool]:
    """Return ``(tool_search_bridge_present, crm_search_deferred)``."""
    bridge_present = "tool_search" in visible_names or "tool_call" in visible_names
    direct_visible = bool(visible_names & SEARCH_CUSTOMER_TOOL_NAMES)
    deferred = bool(bridge_present and deferrable and not direct_visible)
    return bridge_present, deferred


def inspect_hydba_crm_search_state(
    agent: Any,
    *,
    tools_list: Optional[Iterable[Any]] = None,
) -> dict[str, Any]:
    """Build a privacy-safe diagnostic snapshot for a HYDBA ONE agent."""
    raw_identity = getattr(agent, "_user_id", None) if agent is not None else None
    has_valid_subject = extract_verified_hydba_one_user_id(raw_identity) is not None
    session_id = getattr(agent, "session_id", None) if agent is not None else None
    has_session_id = isinstance(session_id, str) and bool(session_id.strip())
    delegation_configured = is_hydba_delegation_configured()
    crm_identity_verified = is_hydba_crm_authenticated_for_agent(agent)

    registered, registered_variant, deferrable = _inspect_registry_registration()

    effective_tools = (
        tools_list
        if tools_list is not None
        else (getattr(agent, "tools", None) if agent is not None else ())
    )
    visible_names = _extract_tool_names(effective_tools)
    visible_variant = _name_variant(visible_names)
    crm_search_visible = visible_variant != "none"
    bridge_present, crm_search_deferred = _inspect_tool_search_state(visible_names, deferrable)

    return {
        "crm_identity_verified": crm_identity_verified,
        "hydba_identity_format_valid": has_valid_subject,
        "agent_has_session_id": has_session_id,
        "delegation_configured": delegation_configured,
        "crm_search_registered": registered,
        "crm_search_registered_variant": registered_variant,
        "crm_search_deferrable": deferrable,
        "crm_search_deferred": crm_search_deferred,
        "tool_search_bridge_present": bridge_present,
        "crm_search_visible": crm_search_visible,
        "crm_search_visible_variant": visible_variant,
        "effective_tool_count": len(visible_names),
    }


def classify_crm_search_result(raw_result: Any, *, is_error: bool = False) -> str:
    """Map a ``search_customer`` result to a safe status enum with zero customer data."""
    parsed: Any = raw_result
    if isinstance(raw_result, str):
        try:
            parsed = json.loads(raw_result)
        except Exception:
            parsed = None

    if isinstance(parsed, Mapping):
        if "error" in parsed and parsed.get("error"):
            err_text = str(parsed.get("error")).lower()
            if "verified hydba one identity" in err_text or "delegation signing key" in err_text:
                return "auth_error"
            if "not permitted" in err_text or "identity or delegation parameters" in err_text:
                return "permission_denied"
            return "error"

        inner = parsed.get("structuredContent") or parsed.get("result")
        if isinstance(inner, str):
            try:
                inner = json.loads(inner)
            except Exception:
                inner = None
        if isinstance(inner, Mapping):
            parsed = inner

        error_code = parsed.get("error_code")
        if isinstance(error_code, str) and error_code in _SAFE_ERROR_CODE_MAP:
            return _SAFE_ERROR_CODE_MAP[error_code]

        status = parsed.get("status")
        if isinstance(status, str) and status in _SAFE_STATUS_MAP:
            return _SAFE_STATUS_MAP[status]

    return "error" if is_error else "ok"


def _emit(event: str, payload: dict[str, Any]) -> None:
    record = {
        "event": event,
        **payload,
    }
    logger.info(
        "hydba_crm_diag %s",
        json.dumps(record, sort_keys=True, ensure_ascii=True, separators=(",", ":")),
        extra={"hydba_crm_diag": record},
    )


def _turn_state(agent: Any) -> dict[str, Any]:
    state = getattr(agent, _TURN_DIAG_ATTR, None)
    if not isinstance(state, dict):
        state = {
            "crm_search_visible_in_request": False,
            "crm_search_deferred_in_request": False,
            "crm_search_invoked": False,
            "crm_search_result": "not_invoked",
            "invoked_via": None,
        }
        try:
            setattr(agent, _TURN_DIAG_ATTR, state)
        except Exception:
            pass
    return state


def reset_turn_diagnostics(agent: Any) -> None:
    """Clear per-turn HYDBA CRM diagnostic counters at turn start."""
    if not is_hydba_crm_diagnostics_enabled() or not is_hydba_one_agent(agent):
        return
    try:
        setattr(
            agent,
            _TURN_DIAG_ATTR,
            {
                "crm_search_visible_in_request": False,
                "crm_search_deferred_in_request": False,
                "crm_search_invoked": False,
                "crm_search_result": "not_invoked",
                "invoked_via": None,
            },
        )
    except Exception:
        pass


def log_agent_load_tools(
    agent: Any,
    *,
    raw_tool_names: set[str],
    dropped_names: set[str],
) -> None:
    """Emit structured diagnostics inside ``agent_init._load_tools`` for HYDBA ONE sessions."""
    if not is_hydba_crm_diagnostics_enabled() or not is_hydba_one_agent(agent):
        return
    try:
        snapshot = inspect_hydba_crm_search_state(agent)
        snapshot.update(
            {
                "crm_search_in_raw_defs": bool(raw_tool_names & SEARCH_CUSTOMER_TOOL_NAMES),
                "crm_search_raw_variant": _name_variant(raw_tool_names),
                "crm_search_dropped": bool(dropped_names & SEARCH_CUSTOMER_TOOL_NAMES),
                "crm_search_invoked": False,
                "crm_search_result": "not_invoked",
            }
        )
        _emit("agent_init_load_tools", snapshot)
    except Exception:
        pass


def log_agent_post_session_init(agent: Any) -> None:
    """Emit structured diagnostics right after ``_init_session_state`` sets ``agent.session_id``."""
    if not is_hydba_crm_diagnostics_enabled() or not is_hydba_one_agent(agent):
        return
    try:
        snapshot = inspect_hydba_crm_search_state(agent)
        snapshot.update(
            {
                "crm_search_invoked": False,
                "crm_search_result": "not_invoked",
            }
        )
        _emit("agent_init_post_session", snapshot)
    except Exception:
        pass


def log_agent_tools_refresh(
    agent: Any,
    *,
    source: str,
    saved_had_search: Optional[bool] = None,
) -> None:
    """Emit diagnostics after ``refresh_agent_mcp_tools`` or ``restore_agent_tool_prefix``."""
    if not is_hydba_crm_diagnostics_enabled() or not is_hydba_one_agent(agent):
        return
    try:
        snapshot = inspect_hydba_crm_search_state(agent)
        snapshot.update(
            {
                "refresh_source": source,
                "crm_search_invoked": False,
                "crm_search_result": "not_invoked",
            }
        )
        if saved_had_search is not None:
            snapshot["saved_prefix_had_crm_search"] = bool(saved_had_search)
        _emit("mcp_tools_refresh", snapshot)
    except Exception:
        pass


def log_session_lifecycle(
    identity: Any,
    *,
    action: str,
    mode: str,
    agent: Any = None,
) -> None:
    """Emit diagnostics when a HYDBA ONE session is created or resumed."""
    if not is_hydba_crm_diagnostics_enabled() or not is_hydba_one_identity(identity):
        return
    try:
        registered, registered_variant, deferrable = _inspect_registry_registration()
        payload: dict[str, Any] = {
            "session_action": action,
            "session_mode": mode,
            "agent_built": agent is not None,
            "crm_identity_verified": (
                is_hydba_crm_authenticated_for_agent(agent)
                if agent is not None
                else (
                    extract_verified_hydba_one_user_id(identity) is not None
                    and is_hydba_delegation_configured()
                )
            ),
            "crm_search_registered": registered,
            "crm_search_registered_variant": registered_variant,
            "crm_search_deferrable": deferrable,
            "crm_search_visible": False,
            "crm_search_invoked": False,
            "crm_search_result": "not_invoked",
        }
        if agent is not None:
            snapshot = inspect_hydba_crm_search_state(agent)
            payload.update(snapshot)
        _emit("session_lifecycle", payload)
    except Exception:
        pass


def log_api_request(
    agent: Any,
    *,
    api_kwargs: Mapping[str, Any],
    api_call_count: int,
) -> None:
    """Inspect the exact effective ``tools`` sent to the model on each API call."""
    if not is_hydba_crm_diagnostics_enabled() or not is_hydba_one_agent(agent):
        return
    try:
        wire_tools = api_kwargs.get("tools") if isinstance(api_kwargs, Mapping) else None
        snapshot = inspect_hydba_crm_search_state(agent, tools_list=wire_tools or ())
        state = _turn_state(agent)
        if snapshot["crm_search_visible"]:
            state["crm_search_visible_in_request"] = True
        if snapshot["crm_search_deferred"]:
            state["crm_search_deferred_in_request"] = True
        snapshot.update(
            {
                "api_call_count": int(api_call_count or 0),
                "crm_search_invoked": bool(state["crm_search_invoked"]),
                "crm_search_result": str(state["crm_search_result"]),
            }
        )
        _emit("api_request", snapshot)
    except Exception:
        pass


def _detect_search_customer_invocation(tool_calls: Iterable[Any]) -> Optional[tuple[str, str]]:
    """Return ``(matched_name, via)`` if the model requested ``search_customer``, else None.

    Inspects only tool names (and the nested ``calls[].name`` field of ``tool_call``),
    never logging or returning argument values.
    """
    for tc in tool_calls or ():
        fn = getattr(tc, "function", None)
        if fn is None and isinstance(tc, Mapping):
            fn = tc.get("function")
        name = getattr(fn, "name", None) if fn is not None else None
        if name is None and isinstance(fn, Mapping):
            name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        if name in SEARCH_CUSTOMER_TOOL_NAMES:
            return name, "direct"
        if name == "tool_call":
            raw_args = getattr(fn, "arguments", None) if fn is not None else None
            if raw_args is None and isinstance(fn, Mapping):
                raw_args = fn.get("arguments")
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception:
                parsed = None
            if isinstance(parsed, Mapping):
                calls = parsed.get("calls")
                if isinstance(calls, list):
                    for item in calls:
                        if isinstance(item, Mapping):
                            nested_name = item.get("name")
                            if isinstance(nested_name, str) and nested_name in SEARCH_CUSTOMER_TOOL_NAMES:
                                return nested_name, "tool_call_bridge"
                nested_single = parsed.get("name")
                if isinstance(nested_single, str) and nested_single in SEARCH_CUSTOMER_TOOL_NAMES:
                    return nested_single, "tool_call_bridge"
    return None


def log_model_tool_calls(
    agent: Any,
    *,
    tool_calls: Iterable[Any],
    api_call_count: int,
) -> None:
    """Record whether the model requested ``search_customer`` in this tool round."""
    if not is_hydba_crm_diagnostics_enabled() or not is_hydba_one_agent(agent):
        return
    try:
        matched = _detect_search_customer_invocation(tool_calls)
        if matched is None:
            return
        matched_name, via = matched
        state = _turn_state(agent)
        state["crm_search_invoked"] = True
        state["invoked_via"] = via
        snapshot = inspect_hydba_crm_search_state(agent)
        snapshot.update(
            {
                "api_call_count": int(api_call_count or 0),
                "crm_search_invoked": True,
                "invoked_via": via,
                "invoked_tool_name": matched_name,
                "crm_search_result": str(state["crm_search_result"]),
            }
        )
        _emit("tool_invoked", snapshot)
    except Exception:
        pass


def record_mcp_search_result(
    *,
    raw_result: Any,
    is_error: bool = False,
    started_monotonic: Optional[float] = None,
) -> None:
    """Emit a privacy-safe ``tool_result`` event from the ``hydba-crm`` MCP handler."""
    if not is_hydba_crm_diagnostics_enabled():
        return
    identity = get_hydba_identity()
    if not is_hydba_one_identity(identity):
        return
    try:
        session_id = get_hydba_session_id()
        has_valid_subject = extract_verified_hydba_one_user_id(identity) is not None
        has_session_id = isinstance(session_id, str) and bool(session_id.strip())
        crm_identity_verified = bool(
            has_valid_subject and has_session_id and is_hydba_delegation_configured()
        )
        registered, registered_variant, _ = _inspect_registry_registration()
        result_status = classify_crm_search_result(raw_result, is_error=is_error)
        duration_ms = (
            int((time.monotonic() - started_monotonic) * 1000)
            if started_monotonic is not None
            else None
        )
        payload: dict[str, Any] = {
            "crm_identity_verified": crm_identity_verified,
            "crm_search_registered": registered,
            "crm_search_registered_variant": registered_variant,
            "crm_search_visible": True,
            "crm_search_invoked": True,
            "crm_search_result": result_status,
            "is_error": bool(is_error or result_status in {"error", "auth_error", "permission_denied", "upstream_error"}),
        }
        if duration_ms is not None:
            payload["duration_ms"] = duration_ms
        _emit("tool_result", payload)
    except Exception:
        pass


def record_executor_search_result(
    agent: Any,
    *,
    function_name: str,
    function_result: Any,
    is_error: bool = False,
) -> None:
    """Update per-turn ``crm_search_result`` on *agent* without exposing any payload data."""
    if not is_hydba_crm_diagnostics_enabled() or not is_hydba_one_agent(agent):
        return
    try:
        state = _turn_state(agent)
        if function_name in SEARCH_CUSTOMER_TOOL_NAMES or (
            function_name == "tool_call" and state.get("invoked_via") == "tool_call_bridge"
        ):
            state["crm_search_invoked"] = True
            state["crm_search_result"] = classify_crm_search_result(
                function_result,
                is_error=is_error,
            )
    except Exception:
        pass


def log_turn_summary(
    agent: Any,
    *,
    tool_turns: int,
    api_calls: int,
    turn_exit_reason: str,
) -> None:
    """Emit one rollup structured diagnostic line at the end of each HYDBA ONE turn."""
    if not is_hydba_crm_diagnostics_enabled() or not is_hydba_one_agent(agent):
        return
    try:
        snapshot = inspect_hydba_crm_search_state(agent)
        state = _turn_state(agent)
        snapshot.update(
            {
                "crm_search_visible": bool(
                    snapshot["crm_search_visible"] or state["crm_search_visible_in_request"]
                ),
                "crm_search_deferred": bool(
                    snapshot["crm_search_deferred"] or state["crm_search_deferred_in_request"]
                ),
                "crm_search_invoked": bool(state["crm_search_invoked"]),
                "crm_search_result": str(state["crm_search_result"]),
                "tool_turns": int(tool_turns or 0),
                "api_calls": int(api_calls or 0),
                "turn_exit_reason": str(turn_exit_reason or ""),
            }
        )
        _emit("turn_summary", snapshot)
    except Exception:
        pass
