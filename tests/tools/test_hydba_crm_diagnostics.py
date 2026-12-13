"""Automated tests for opt-in HYDBA CRM diagnostic instrumentation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
import pytest

from agent.agent_init import _init_session_state, _load_tools
from tools.hydba_crm_diagnostics import (
    CANONICAL_SEARCH_CUSTOMER_NAME,
    HYDBA_CRM_DIAGNOSTICS_ENV_VAR,
    LEGACY_SEARCH_CUSTOMER_NAME,
    classify_crm_search_result,
    inspect_hydba_crm_search_state,
    is_hydba_crm_diagnostics_enabled,
    log_agent_load_tools,
    log_agent_post_session_init,
    log_agent_tools_refresh,
    log_api_request,
    log_model_tool_calls,
    log_session_lifecycle,
    log_turn_summary,
    record_executor_search_result,
    record_mcp_search_result,
    reset_turn_diagnostics,
)
from tools.hydba_delegation import _private_key
from tools.hydba_identity_context import bind_hydba_identity
from tools.mcp_tool_agent import refresh_agent_mcp_tools, restore_agent_tool_prefix
from tools.mcp_tool_handlers import _make_tool_handler
from tools.registry import registry


@pytest.fixture(scope="module")
def hermes_rsa_key_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("hydba_diag_keys")
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    path = base / "hermes_private.pem"
    path.write_bytes(
        priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    return path


@pytest.fixture()
def registered_hydba_search_tool():
    """Register `mcp__hydba_crm__search_customer` cleanly for the test and deregister after."""
    schema = {
        "name": CANONICAL_SEARCH_CUSTOMER_NAME,
        "description": "Search HYDBA CRM customer by name or code.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }
    registry.register(
        name=CANONICAL_SEARCH_CUSTOMER_NAME,
        toolset="mcp-hydba-crm",
        schema=schema,
        handler=lambda args, **kw: '{"status": "found"}',
        check_fn=lambda: True,
        is_async=False,
        description=schema["description"],
    )
    try:
        yield schema
    finally:
        registry.deregister(CANONICAL_SEARCH_CUSTOMER_NAME)


def _diag_events(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for rec in caplog.records:
        if rec.name == "hydba.crm.diagnostics" and hasattr(rec, "hydba_crm_diag"):
            events.append(rec.hydba_crm_diag)
    return events


def test_diagnostics_disabled_by_default_and_scoped_to_hydba_one_only(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    hermes_rsa_key_path: Path,
) -> None:
    """Diagnostics stay silent when env var is off, and never log for non-HYDBA ONE sessions."""
    _private_key.cache_clear()
    monkeypatch.setenv("HYDBA_DELEGATION_PRIVATE_KEY_FILE", str(hermes_rsa_key_path))
    monkeypatch.delenv(HYDBA_CRM_DIAGNOSTICS_ENV_VAR, raising=False)
    assert is_hydba_crm_diagnostics_enabled() is False

    hydba_agent = SimpleNamespace(_user_id="hydba-one:sub-user-1", session_id="sess-1", tools=[])
    basic_agent = SimpleNamespace(_user_id="basic:admin", session_id="sess-2", tools=[])
    oidc_dash_agent = SimpleNamespace(_user_id="self-hosted:sub-user-1", session_id="sess-3", tools=[])
    anon_agent = SimpleNamespace(_user_id=None, session_id="sess-4", tools=[])

    with caplog.at_level(logging.INFO, logger="hydba.crm.diagnostics"):
        # 1. Disabled by default -> zero events even for HYDBA ONE
        log_agent_load_tools(hydba_agent, raw_tool_names=set(), dropped_names=set())
        log_agent_post_session_init(hydba_agent)
        log_agent_tools_refresh(hydba_agent, source="refresh_agent_mcp_tools")
        log_session_lifecycle("hydba-one:sub-user-1", action="create", mode="deferred")
        log_api_request(hydba_agent, api_kwargs={"tools": []}, api_call_count=1)
        log_turn_summary(hydba_agent, tool_turns=0, api_calls=1, turn_exit_reason="text_response")
        assert _diag_events(caplog) == []

        # 2. Enabled -> still zero events for basic, self-hosted, and anonymous sessions
        monkeypatch.setenv(HYDBA_CRM_DIAGNOSTICS_ENV_VAR, "1")
        assert is_hydba_crm_diagnostics_enabled() is True
        for non_hydba in (basic_agent, oidc_dash_agent, anon_agent):
            log_agent_load_tools(non_hydba, raw_tool_names=set(), dropped_names=set())
            log_agent_post_session_init(non_hydba)
            log_agent_tools_refresh(non_hydba, source="refresh_agent_mcp_tools")
            log_api_request(non_hydba, api_kwargs={"tools": []}, api_call_count=1)
            log_turn_summary(non_hydba, tool_turns=0, api_calls=1, turn_exit_reason="text_response")
        log_session_lifecycle("basic:admin", action="create", mode="deferred")
        log_session_lifecycle("self-hosted:sub-user-1", action="resume", mode="cold")
        log_session_lifecycle(None, action="create", mode="deferred")
        with bind_hydba_identity("self-hosted:sub-user-1", "sess-3"):
            record_mcp_search_result(raw_result='{"status": "found"}')
        assert _diag_events(caplog) == []


def test_agent_init_ordering_drops_search_customer_and_diagnostics_expose_exact_cause(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    hermes_rsa_key_path: Path,
    registered_hydba_search_tool: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Reproduce real `init_agent` order (`_load_tools` before `_init_session_state`) and verify diagnostics."""
    _private_key.cache_clear()
    monkeypatch.setenv("HYDBA_DELEGATION_PRIVATE_KEY_FILE", str(hermes_rsa_key_path))
    monkeypatch.setenv(HYDBA_CRM_DIAGNOSTICS_ENV_VAR, "1")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    # Simulate model_tools.get_tool_definitions returning mcp__hydba_crm__search_customer directly
    # (as happens when tools.tool_search.enabled is "off").
    fake_tool_defs = [
        {"type": "function", "function": registered_hydba_search_tool},
        {"type": "function", "function": {"name": "web_search", "parameters": {"type": "object", "properties": {}}}},
    ]
    import model_tools

    monkeypatch.setattr(model_tools, "get_tool_definitions", lambda **kw: list(fake_tool_defs))

    # Agent state right before `_load_tools` in `init_agent`: `_user_id` is set, `session_id` is NOT YET set.
    agent = SimpleNamespace(
        _user_id="hydba-one:sub-employee-42",
        quiet_mode=True,
        side_agent=False,
        max_iterations=10,
    )

    with caplog.at_level(logging.INFO, logger="hydba.crm.diagnostics"):
        _load_tools(agent, enabled_toolsets=["hydba-crm"], disabled_toolsets=None)
        _init_session_state(
            agent,
            session_id="20261208_120000_hydba01",
            session_db=None,
            parent_session_id=None,
            reasoning_config=None,
            max_tokens=None,
            checkpoints_enabled=False,
            checkpoint_max_snapshots=1,
            checkpoint_max_total_size_mb=1,
            checkpoint_max_file_size_mb=1,
        )
        log_agent_post_session_init(agent)

    events = _diag_events(caplog)
    assert len(events) == 2

    load_ev = events[0]
    assert load_ev["event"] == "agent_init_load_tools"
    assert load_ev["hydba_identity_format_valid"] is True
    assert load_ev["delegation_configured"] is True
    # Smoking gun: session_id has not been set yet during `_load_tools`!
    assert load_ev["agent_has_session_id"] is False
    assert load_ev["crm_identity_verified"] is False
    assert load_ev["crm_search_registered"] is True
    assert load_ev["crm_search_registered_variant"] == "double_underscore"
    assert load_ev["crm_search_in_raw_defs"] is True
    assert load_ev["crm_search_dropped"] is True
    assert load_ev["crm_search_visible"] is False

    post_ev = events[1]
    assert post_ev["event"] == "agent_init_post_session"
    # Immediately after `_init_session_state`, identity IS verified, yet tool remains missing from `agent.tools`.
    assert post_ev["agent_has_session_id"] is True
    assert post_ev["crm_identity_verified"] is True
    assert post_ev["crm_search_visible"] is False
    assert CANONICAL_SEARCH_CUSTOMER_NAME not in agent.valid_tool_names

    # Also verify resumed-session prefix restore logs whether saved prefix had `search_customer`.
    if "snowballstemmer" not in sys.modules:
        monkeypatch.setitem(
            sys.modules,
            "snowballstemmer",
            SimpleNamespace(stemmer=lambda lang: SimpleNamespace(stemWord=lambda w: w)),
        )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="hydba.crm.diagnostics"):
        restore_agent_tool_prefix(agent, ["web_search"])
    resume_events = _diag_events(caplog)
    assert len(resume_events) == 1
    assert resume_events[0]["event"] == "mcp_tools_refresh"
    assert resume_events[0]["refresh_source"] == "restore_agent_tool_prefix"
    assert resume_events[0]["saved_prefix_had_crm_search"] is False
    assert resume_events[0]["crm_search_visible"] is False

    # And verify `refresh_agent_mcp_tools` AFTER `session_id` is set recovers visibility.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="hydba.crm.diagnostics"):
        added = refresh_agent_mcp_tools(agent, quiet_mode=True)
    assert CANONICAL_SEARCH_CUSTOMER_NAME in added
    refresh_events = _diag_events(caplog)
    assert len(refresh_events) == 1
    assert refresh_events[0]["event"] == "mcp_tools_refresh"
    assert refresh_events[0]["refresh_source"] == "refresh_agent_mcp_tools"
    assert refresh_events[0]["crm_identity_verified"] is True
    assert refresh_events[0]["crm_search_visible"] is True
    assert refresh_events[0]["crm_search_visible_variant"] == "double_underscore"


def test_tool_search_deferral_and_naming_variant_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    hermes_rsa_key_path: Path,
    registered_hydba_search_tool: dict[str, Any],
) -> None:
    """Confirm `mcp__hydba_crm__search_customer` is deferrable by Tool Search and both name forms are detected."""
    del registered_hydba_search_tool
    _private_key.cache_clear()
    monkeypatch.setenv("HYDBA_DELEGATION_PRIVATE_KEY_FILE", str(hermes_rsa_key_path))
    monkeypatch.setenv(HYDBA_CRM_DIAGNOSTICS_ENV_VAR, "1")

    # Confirmed code fact: canonical double-underscore name is deferrable (toolset "mcp-hydba-crm"),
    # while unprefixed or single-underscore names are not registered and return False.
    try:
        from tools.tool_search import is_deferrable_tool_name
    except ImportError:
        is_deferrable_tool_name = None
    if is_deferrable_tool_name is not None:
        assert is_deferrable_tool_name(CANONICAL_SEARCH_CUSTOMER_NAME) is True
        assert is_deferrable_tool_name(LEGACY_SEARCH_CUSTOMER_NAME) is False
        assert is_deferrable_tool_name("search_customer") is False

    agent = SimpleNamespace(
        _user_id="hydba-one:sub-employee-77",
        session_id="20261208_120500_hydba02",
        tools=[
            {"type": "function", "function": {"name": "tool_search"}},
            {"type": "function", "function": {"name": "tool_describe"}},
            {"type": "function", "function": {"name": "tool_call"}},
        ],
    )
    with caplog.at_level(logging.INFO, logger="hydba.crm.diagnostics"):
        log_api_request(agent, api_kwargs={"tools": agent.tools}, api_call_count=1)

    events = _diag_events(caplog)
    assert len(events) == 1
    ev = events[0]
    assert ev["event"] == "api_request"
    assert ev["crm_identity_verified"] is True
    assert ev["crm_search_registered"] is True
    assert ev["crm_search_registered_variant"] == "double_underscore"
    assert ev["crm_search_deferrable"] is True
    assert ev["tool_search_bridge_present"] is True
    assert ev["crm_search_deferred"] is True
    assert ev["crm_search_visible"] is False

    # Single-underscore legacy name in effective tools is also recognized and labeled distinctly.
    legacy_snap = inspect_hydba_crm_search_state(
        agent,
        tools_list=[{"type": "function", "function": {"name": LEGACY_SEARCH_CUSTOMER_NAME}}],
    )
    assert legacy_snap["crm_search_visible"] is True
    assert legacy_snap["crm_search_visible_variant"] == "single_underscore"


def test_invocation_result_turn_summary_and_strict_zero_leakage(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    hermes_rsa_key_path: Path,
    registered_hydba_search_tool: dict[str, Any],
) -> None:
    """Verify all 5 indicators across invocation/result/summary and zero leakage of secrets, PII, args, or customer data."""
    del registered_hydba_search_tool
    _private_key.cache_clear()
    monkeypatch.setenv("HYDBA_DELEGATION_PRIVATE_KEY_FILE", str(hermes_rsa_key_path))
    monkeypatch.setenv(HYDBA_CRM_DIAGNOSTICS_ENV_VAR, "1")

    canary_sub = "sub-canary-employee-98765"
    canary_jwt = "eyJhbGciOiJSUzI1NiJ9.canarypayload.canarysig"
    canary_customer = "Abina Industrial Hidraulica S.L."
    canary_code = "C004630"
    canary_query = "Busca Abina secreto"

    agent = SimpleNamespace(
        _user_id=f"hydba-one:{canary_sub}",
        session_id="20261208_121000_hydba03",
        tools=[{"type": "function", "function": {"name": CANONICAL_SEARCH_CUSTOMER_NAME}}],
    )

    reset_turn_diagnostics(agent)
    with caplog.at_level(logging.INFO, logger="hydba.crm.diagnostics"):
        log_session_lifecycle(agent._user_id, action="create", mode="deferred", agent=agent)
        log_api_request(agent, api_kwargs={"tools": agent.tools}, api_call_count=1)

        # Direct model tool call carrying customer query (must never appear in logs)
        direct_tc = SimpleNamespace(
            function=SimpleNamespace(
                name=CANONICAL_SEARCH_CUSTOMER_NAME,
                arguments=json.dumps({"query": canary_query, "limit": 5}),
            )
        )
        log_model_tool_calls(agent, tool_calls=[direct_tc], api_call_count=1)

        # Simulated MCP result containing customer data (must never appear in logs)
        crm_result_json = json.dumps(
            {
                "result": json.dumps(
                    {
                        "status": "found",
                        "resolved": True,
                        "query": canary_query,
                        "customer": {
                            "customer_id": 481,
                            "card_code": canary_code,
                            "name": canary_customer,
                        },
                        "token_echo": canary_jwt,
                    }
                )
            }
        )
        with bind_hydba_identity(agent._user_id, agent.session_id):
            record_mcp_search_result(raw_result=crm_result_json, is_error=False)
        record_executor_search_result(
            agent,
            function_name=CANONICAL_SEARCH_CUSTOMER_NAME,
            function_result=crm_result_json,
            is_error=False,
        )
        log_turn_summary(agent, tool_turns=1, api_calls=2, turn_exit_reason="text_response")

    events = _diag_events(caplog)
    by_event = {ev["event"]: ev for ev in events}
    assert {"session_lifecycle", "api_request", "tool_invoked", "tool_result", "turn_summary"} <= set(by_event)

    assert by_event["tool_invoked"]["crm_search_invoked"] is True
    assert by_event["tool_invoked"]["invoked_via"] == "direct"
    assert by_event["tool_result"]["crm_search_result"] == "found"
    assert by_event["tool_result"]["is_error"] is False

    summary = by_event["turn_summary"]
    assert summary["crm_identity_verified"] is True
    assert summary["crm_search_registered"] is True
    assert summary["crm_search_visible"] is True
    assert summary["crm_search_invoked"] is True
    assert summary["crm_search_result"] == "found"
    assert summary["tool_turns"] == 1

    # Strict privacy/security check: zero canary strings in any emitted log message or structured record.
    full_log_dump = "\n".join(rec.getMessage() for rec in caplog.records) + "\n" + json.dumps(events)
    for canary in (canary_sub, canary_jwt, canary_customer, canary_code, canary_query):
        assert canary not in full_log_dump

    # Also verify pre-flight handler error emits safe status enum without leaking arguments.
    caplog.clear()
    handler = _make_tool_handler("hydba-crm", "search_customer", 10.0)
    with caplog.at_level(logging.INFO, logger="hydba.crm.diagnostics"):
        with bind_hydba_identity(agent._user_id, agent.session_id):
            err_res = handler({"query": canary_query, "user_id": canary_sub})
    assert "Caller identity or delegation parameters" in err_res
    err_events = _diag_events(caplog)
    assert len(err_events) == 1
    assert err_events[0]["event"] == "tool_result"
    assert err_events[0]["crm_search_result"] == "permission_denied"
    assert canary_sub not in caplog.text
    assert canary_query not in caplog.text

    # Safe classification helper checks
    assert classify_crm_search_result('{"status": "not_found", "error_code": "CUSTOMER_NOT_FOUND"}') == "not_found"
    assert classify_crm_search_result('{"status": "multiple_matches", "error_code": "AMBIGUOUS_CUSTOMER"}') == "multiple_matches"
    assert classify_crm_search_result('{"error": "Customer Abina S.L. failed"}', is_error=True) == "error"

    # Also verify `tool_call` bridge invocation detection without leaking query arguments.
    caplog.clear()
    reset_turn_diagnostics(agent)
    bridge_tc = SimpleNamespace(
        function=SimpleNamespace(
            name="tool_call",
            arguments=json.dumps(
                {
                    "calls": [
                        {
                            "name": CANONICAL_SEARCH_CUSTOMER_NAME,
                            "arguments": {"query": canary_query},
                        }
                    ]
                }
            ),
        )
    )
    with caplog.at_level(logging.INFO, logger="hydba.crm.diagnostics"):
        log_model_tool_calls(agent, tool_calls=[bridge_tc], api_call_count=1)
        record_executor_search_result(
            agent,
            function_name="tool_call",
            function_result='{"status": "not_found", "error_code": "CUSTOMER_NOT_FOUND"}',
            is_error=False,
        )
        log_turn_summary(agent, tool_turns=1, api_calls=2, turn_exit_reason="text_response")
    bridge_events = {ev["event"]: ev for ev in _diag_events(caplog)}
    assert bridge_events["tool_invoked"]["invoked_via"] == "tool_call_bridge"
    assert bridge_events["tool_invoked"]["crm_search_invoked"] is True
    assert bridge_events["turn_summary"]["crm_search_invoked"] is True
    assert bridge_events["turn_summary"]["crm_search_result"] == "not_found"
    assert canary_query not in caplog.text


def test_real_aiagent_init_exposes_crm_tools_for_hydba_one_new_and_resumed_sessions_and_blocks_others(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    hermes_rsa_key_path: Path,
    registered_hydba_search_tool: dict[str, Any],
    tmp_path: Path,
) -> None:
    """End-to-end `AIAgent` initialization verifies:
    - `agent.session_id` is set before `_load_tools()` / `hydba_crm_tool_drops()`.
    - New HYDBA ONE sessions (explicit or auto-generated `session_id`, zero duplicate IDs)
      expose `mcp__hydba_crm__search_customer` and `mcp__hydba_crm__create_visit` while
      still dropping non-allowlisted `hydba-crm` tools.
    - Resumed HYDBA ONE sessions preserve the original `session_id` and keep both tools
      across `AIAgent` init and `restore_agent_tool_prefix()`.
    - Unauthenticated and non-HYDBA ONE sessions exclude both CRM tools.
    """
    import agent.agent_init as agent_init_mod
    import model_tools
    from run_agent import AIAgent

    _private_key.cache_clear()
    monkeypatch.setenv("HYDBA_DELEGATION_PRIVATE_KEY_FILE", str(hermes_rsa_key_path))
    monkeypatch.setenv(HYDBA_CRM_DIAGNOSTICS_ENV_VAR, "1")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    create_visit_name = "mcp__hydba_crm__create_visit"
    disallowed_name = "mcp__hydba_crm__delete_customer"
    create_visit_schema = {
        "name": create_visit_name,
        "description": "Register commercial visit in HYDBA CRM.",
        "parameters": {"type": "object", "properties": {}},
    }
    registry.register(
        name=create_visit_name,
        toolset="mcp-hydba-crm",
        schema=create_visit_schema,
        handler=lambda args, **kw: '{"status": "created"}',
        check_fn=lambda: True,
        is_async=False,
        description=create_visit_schema["description"],
    )

    fake_tool_defs = [
        {"type": "function", "function": registered_hydba_search_tool},
        {"type": "function", "function": create_visit_schema},
        {"type": "function", "function": {"name": disallowed_name, "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "web_search", "parameters": {"type": "object", "properties": {}}}},
    ]
    import agent.process_bootstrap as bootstrap_mod

    monkeypatch.setattr(model_tools, "get_tool_definitions", lambda **kw: list(fake_tool_defs))
    monkeypatch.setattr(bootstrap_mod, "OpenAI", lambda **kw: SimpleNamespace(**kw))

    if "snowballstemmer" not in sys.modules:
        monkeypatch.setitem(
            sys.modules,
            "snowballstemmer",
            SimpleNamespace(stemmer=lambda lang: SimpleNamespace(stemWord=lambda w: w)),
        )

    generated_ids: list[str] = []
    real_new_session_id = agent_init_mod.new_session_id

    def _counting_new_session_id(dt=None):
        sid = real_new_session_id(dt)
        generated_ids.append(sid)
        return sid

    monkeypatch.setattr(agent_init_mod, "new_session_id", _counting_new_session_id)

    common_kwargs = dict(
        model="qwen3-30b-instruct",
        provider="custom",
        base_url="http://127.0.0.1:1/v1",
        api_key="test-key",
        quiet_mode=True,
        skip_memory=True,
        skip_context_files=True,
        enabled_toolsets=["hydba-crm"],
    )

    try:
        # 1. New HYDBA ONE session with auto-generated session_id -> generated ONCE, both CRM tools visible
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="hydba.crm.diagnostics"):
            new_auto_agent = AIAgent(
                user_id="hydba-one:sub-emp-new-auto",
                session_id=None,
                **common_kwargs,
            )
        assert len(generated_ids) == 1
        assert new_auto_agent.session_id == generated_ids[0]
        assert CANONICAL_SEARCH_CUSTOMER_NAME in new_auto_agent.valid_tool_names
        assert create_visit_name in new_auto_agent.valid_tool_names
        assert disallowed_name not in new_auto_agent.valid_tool_names

        auto_events = {ev["event"]: ev for ev in _diag_events(caplog)}
        assert auto_events["agent_init_load_tools"]["agent_has_session_id"] is True
        assert auto_events["agent_init_load_tools"]["crm_identity_verified"] is True
        assert auto_events["agent_init_load_tools"]["crm_search_dropped"] is False
        assert auto_events["agent_init_load_tools"]["crm_search_visible"] is True
        assert auto_events["agent_init_post_session"]["crm_search_visible"] is True

        # 2. New HYDBA ONE session with explicit session_id (as in session.create) -> zero new IDs generated
        generated_ids.clear()
        explicit_create_id = "20261208_120000_create01"
        new_explicit_agent = AIAgent(
            user_id="hydba-one:sub-emp-create",
            session_id=explicit_create_id,
            **common_kwargs,
        )
        assert generated_ids == []
        assert new_explicit_agent.session_id == explicit_create_id
        assert CANONICAL_SEARCH_CUSTOMER_NAME in new_explicit_agent.valid_tool_names
        assert create_visit_name in new_explicit_agent.valid_tool_names
        assert disallowed_name not in new_explicit_agent.valid_tool_names

        # 3. Resumed HYDBA ONE session (`session.resume`) -> preserves original session_id, keeps tools
        #    through both `AIAgent` init and `restore_agent_tool_prefix()`
        generated_ids.clear()
        resumed_id = "20261208_090000_resume01"
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="hydba.crm.diagnostics"):
            resumed_agent = AIAgent(
                user_id="hydba-one:sub-emp-resume",
                session_id=resumed_id,
                **common_kwargs,
            )
            restore_agent_tool_prefix(resumed_agent, ["web_search"])
        assert generated_ids == []
        assert resumed_agent.session_id == resumed_id
        assert CANONICAL_SEARCH_CUSTOMER_NAME in resumed_agent.valid_tool_names
        assert create_visit_name in resumed_agent.valid_tool_names
        assert disallowed_name not in resumed_agent.valid_tool_names
        resumed_events = {ev["event"]: ev for ev in _diag_events(caplog)}
        assert resumed_events["agent_init_load_tools"]["crm_search_visible"] is True
        assert resumed_events["mcp_tools_refresh"]["crm_search_visible"] is True

        # 4. Unauthenticated / non-HYDBA ONE sessions -> BOTH CRM tools excluded despite valid session_id
        for non_hydba_user in (None, "basic:admin", "self-hosted:sub-emp-dash"):
            blocked_agent = AIAgent(
                user_id=non_hydba_user,
                session_id="20261208_130000_nonhydba",
                **common_kwargs,
            )
            assert blocked_agent.session_id == "20261208_130000_nonhydba"
            assert CANONICAL_SEARCH_CUSTOMER_NAME not in blocked_agent.valid_tool_names
            assert create_visit_name not in blocked_agent.valid_tool_names
            assert "web_search" in blocked_agent.valid_tool_names

        # 5. HYDBA ONE session without configured delegation key -> BOTH CRM tools excluded
        monkeypatch.delenv("HYDBA_DELEGATION_PRIVATE_KEY_FILE", raising=False)
        no_key_agent = AIAgent(
            user_id="hydba-one:sub-emp-nokey",
            session_id="20261208_130500_nokey",
            **common_kwargs,
        )
        assert CANONICAL_SEARCH_CUSTOMER_NAME not in no_key_agent.valid_tool_names
        assert create_visit_name not in no_key_agent.valid_tool_names
    finally:
        registry.deregister(create_visit_name)
