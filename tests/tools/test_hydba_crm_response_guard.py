"""Regression tests for HYDBA ONE CRM response integrity, SAP card_code grounding, and voice follow-ups."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
import pytest

from tools.hydba_crm_diagnostics import CANONICAL_SEARCH_CUSTOMER_NAME
from tools.hydba_crm_response_guard import (
    build_hydba_crm_stop_nudge,
    enforce_hydba_crm_response_integrity,
    should_buffer_hydba_crm_stream,
)
from tools.hydba_delegation import _private_key
from tools.registry import registry
from tools.voice_live import VOICE_LIVE_TURN_NOTE


@pytest.fixture(scope="module")
def hermes_rsa_key_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("hydba_guard_keys")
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


def _mcp_rendered_search_payload(inner: dict[str, Any]) -> str:
    """Mirror `_render_call_tool_result` dual-emit serialization (`{"result": "<json>"}`)."""
    return json.dumps({"result": json.dumps(inner, ensure_ascii=False)}, ensure_ascii=False)


def _agromelca_found_payload(*, card_code: str | None = "C002142") -> str:
    code_msg = f", código {card_code}" if card_code else ""
    return _mcp_rendered_search_payload(
        {
            "status": "found",
            "resolved": True,
            "query": "agromelca",
            "match_type": "exact_name",
            "customer": {
                "customer_id": 235,
                "card_code": card_code,
                "name": "AGROMELCA, S. L.",
                "slp_code": 21,
                "customer_type": "CUSTOMER" if card_code else "LEAD",
                "level": "A",
            },
            "candidates": [],
            "message": f"Cliente identificado: AGROMELCA, S. L. (ID 235{code_msg}).",
            "error_code": None,
        }
    )


def _mock_openai_response(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = None,
) -> Any:
    tc_objs = None
    if tool_calls:
        tc_objs = [
            SimpleNamespace(
                id=tc["id"],
                type="function",
                function=SimpleNamespace(
                    name=tc["name"],
                    arguments=json.dumps(tc["arguments"], ensure_ascii=False),
                ),
            )
            for tc in tool_calls
        ]
    effective_finish = finish_reason or ("tool_calls" if tc_objs else "stop")
    message = SimpleNamespace(
        role="assistant",
        content=content,
        tool_calls=tc_objs,
        reasoning=None,
        reasoning_content=None,
    )
    choice = SimpleNamespace(message=message, finish_reason=effective_finish)
    usage = SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=30,
        total_tokens=130,
        prompt_tokens_details=None,
        completion_tokens_details=None,
    )
    return SimpleNamespace(choices=[choice], usage=usage, model="qwen3:30b-instruct")


class _ScriptedChatClient:
    def __init__(self, scripted_responses: list[Any]) -> None:
        self._queue = list(scripted_responses)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create),
        )

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._queue:
            raise AssertionError("Scripted LLM responses exhausted unexpectedly")
        return self._queue.pop(0)


def _build_hydba_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    hermes_rsa_key_path: Path,
    scripted_responses: list[Any],
    *,
    tool_handler: Any,
    user_id: str = "hydba-one:sub-commercial-21",
) -> tuple[Any, _ScriptedChatClient]:
    import agent.process_bootstrap as bootstrap_mod
    import model_tools
    from run_agent import AIAgent

    _private_key.cache_clear()
    monkeypatch.setenv("HYDBA_DELEGATION_PRIVATE_KEY_FILE", str(hermes_rsa_key_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    schema = {
        "name": CANONICAL_SEARCH_CUSTOMER_NAME,
        "description": "Buscar cliente en HYDBA CRM.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
    }
    registry.register(
        name=CANONICAL_SEARCH_CUSTOMER_NAME,
        toolset="mcp-hydba-crm",
        schema=schema,
        handler=tool_handler,
        check_fn=lambda: True,
        is_async=False,
        description=schema["description"],
    )

    fake_tool_defs = [{"type": "function", "function": schema}]
    monkeypatch.setattr(model_tools, "get_tool_definitions", lambda **kw: list(fake_tool_defs))

    client = _ScriptedChatClient(scripted_responses)
    monkeypatch.setattr(bootstrap_mod, "OpenAI", lambda **kw: client)

    agent = AIAgent(
        model="qwen3:30b-instruct",
        provider="custom",
        base_url="http://127.0.0.1:11434/v1",
        api_key="ollama",
        user_id=user_id,
        session_id="20261212_090000_voiceagromelca",
        quiet_mode=True,
        skip_memory=True,
        skip_context_files=True,
        enabled_toolsets=["hydba-crm"],
    )
    agent._disable_streaming = True
    return agent, client


def test_agromelca_two_turn_voice_reproduction_recovers_via_search_customer_and_enforces_c002142(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    hermes_rsa_key_path: Path,
) -> None:
    """Reproduce exact voice incident:
    1. Turn 1 ('Busca el cliente agromelca') left 'Buscando el cliente Agromelca en el CRM…'
       without executing `search_customer` (e.g. interrupted/stalled voice turn).
    2. Turn 2 ('¿Lo has encontrado?' with VOICE_LIVE_TURN_NOTE): model first tries to hallucinate
       'C006789' without calling MCP -> stop gate forces `search_customer` execution -> MCP returns
       ID 235 / card_code 'C002142' -> even if post-tool prose still misquotes 'C006789',
       response integrity replaces it deterministically with 'C002142'.
    """
    tool_invocations: list[dict[str, Any]] = []

    def _search_handler(args: dict[str, Any], **kwargs: Any) -> str:
        del kwargs
        tool_invocations.append(dict(args))
        return _agromelca_found_payload(card_code="C002142")

    scripted = [
        # Turn 2 Attempt 1: model tries to confabulate confirmation + C006789 with zero tool calls
        _mock_openai_response(
            content="Sí, lo he encontrado. El cliente AGROMELCA, S. L. tiene el código SAP C006789."
        ),
        # Turn 2 Attempt 2 (after HYDBA CRM stop-gate nudge): model invokes search_customer
        _mock_openai_response(
            content=None,
            tool_calls=[
                {
                    "id": "call_agromelca_1",
                    "name": CANONICAL_SEARCH_CUSTOMER_NAME,
                    "arguments": {"query": "Agromelca"},
                }
            ],
        ),
        # Turn 2 Attempt 3: even if LLM misreads/corrupts card_code as C006789 in prose, guard fixes it
        _mock_openai_response(
            content="Sí, he encontrado AGROMELCA, S. L. en el CRM con código SAP C006789."
        ),
    ]

    try:
        agent, _client = _build_hydba_agent(
            monkeypatch,
            tmp_path,
            hermes_rsa_key_path,
            scripted,
            tool_handler=_search_handler,
        )
        prior_history = [
            {
                "role": "user",
                "content": f"{VOICE_LIVE_TURN_NOTE}\n\nBusca el cliente agromelca",
            },
            {
                "role": "assistant",
                "content": "Buscando el cliente Agromelca en el CRM…",
            },
        ]
        result = agent.run_conversation(
            f"{VOICE_LIVE_TURN_NOTE}\n\n¿Lo has encontrado?",
            conversation_history=prior_history,
            persist_user_message="¿Lo has encontrado?",
        )
    finally:
        registry.deregister(CANONICAL_SEARCH_CUSTOMER_NAME)

    assert len(tool_invocations) == 1
    assert tool_invocations[0]["query"].lower() == "agromelca"

    final_text = result["final_response"]
    assert "C002142" in final_text
    assert "C006789" not in final_text

    # Durable transcript must also carry C002142, zero C006789, and zero synthetic nudge rows.
    serialized_transcript = json.dumps(result["messages"], ensure_ascii=False)
    assert "C002142" in serialized_transcript
    assert "C006789" not in serialized_transcript
    assert "_hydba_crm_guard_synthetic" not in serialized_transcript


def test_turn1_progress_narration_triggers_in_turn_search_customer_before_completing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    hermes_rsa_key_path: Path,
) -> None:
    """A progress phrase ('Buscando el cliente Agromelca en el CRM…') must not close Turn 1
    when `search_customer` has not run yet."""
    tool_invocations: list[dict[str, Any]] = []

    def _search_handler(args: dict[str, Any], **kwargs: Any) -> str:
        del kwargs
        tool_invocations.append(dict(args))
        return _agromelca_found_payload(card_code="C002142")

    scripted = [
        # Attempt 1: progress-only stall with finish_reason="stop" and zero tool calls
        _mock_openai_response(content="Buscando el cliente Agromelca en el CRM…"),
        # Attempt 2 (after nudge): executes search_customer
        _mock_openai_response(
            content=None,
            tool_calls=[
                {
                    "id": "call_agromelca_t1",
                    "name": CANONICAL_SEARCH_CUSTOMER_NAME,
                    "arguments": {"query": "agromelca"},
                }
            ],
        ),
        # Attempt 3: grounded final answer
        _mock_openai_response(
            content="He localizado AGROMELCA, S. L. (ID 235), código SAP C002142."
        ),
    ]

    try:
        agent, _client = _build_hydba_agent(
            monkeypatch,
            tmp_path,
            hermes_rsa_key_path,
            scripted,
            tool_handler=_search_handler,
        )
        result = agent.run_conversation(
            f"{VOICE_LIVE_TURN_NOTE}\n\nBusca el cliente agromelca",
            persist_user_message="Busca el cliente agromelca",
        )
    finally:
        registry.deregister(CANONICAL_SEARCH_CUSTOMER_NAME)

    assert len(tool_invocations) == 1
    assert "C002142" in result["final_response"]
    assert "C006789" not in result["final_response"]
    assert "Buscando el cliente Agromelca" not in result["final_response"]


def test_followup_recovers_already_verified_c002142_from_prior_turn_without_allowing_c006789() -> None:
    """When Turn 1 already received C002142 from MCP, Turn 2 ('¿Lo has encontrado?') recovers
    and enforces C002142 directly from the structured result."""
    agent = SimpleNamespace(_user_id="hydba-one:sub-emp-21", session_id="sess-agromelca-2")
    messages = [
        {"role": "user", "content": "Busca el cliente agromelca"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc_1",
                    "type": "function",
                    "function": {
                        "name": CANONICAL_SEARCH_CUSTOMER_NAME,
                        "arguments": '{"query": "agromelca"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tc_1",
            "name": CANONICAL_SEARCH_CUSTOMER_NAME,
            "content": _agromelca_found_payload(card_code="C002142"),
        },
        {"role": "assistant", "content": "Buscando el cliente Agromelca en el CRM…"},
        {"role": "user", "content": "¿Lo has encontrado?"},
    ]

    # 1. If model misquotes C006789 on follow-up -> deterministically corrected to C002142
    fixed = enforce_hydba_crm_response_integrity(
        agent,
        "Sí, lo he encontrado: AGROMELCA, S. L. con código SAP C006789.",
        messages=messages,
    )
    assert "C002142" in fixed
    assert "C006789" not in fixed

    # 2. If model falsely claims it is still searching despite verified result -> structured summary
    recovered = enforce_hydba_crm_response_integrity(
        agent,
        "Sigo buscando el cliente en el CRM…",
        messages=messages,
    )
    assert "AGROMELCA, S. L." in recovered
    assert "235" in recovered
    assert "C002142" in recovered
    assert "C006789" not in recovered

    # 3. If a newer search ('agromelca') stalled on 'Buscando...' AFTER an older verified search ('ABINA'),
    #    follow-up '¿Lo has encontrado?' must NOT reuse ABINA's C000183 nor accept C006789.
    abina_then_stalled_agromelca = [
        {"role": "user", "content": "Busca el cliente abina"},
        {
            "role": "tool",
            "tool_call_id": "tc_abina",
            "name": CANONICAL_SEARCH_CUSTOMER_NAME,
            "content": _mcp_rendered_search_payload(
                {
                    "status": "found",
                    "resolved": True,
                    "query": "abina",
                    "match_type": "exact_name",
                    "customer": {
                        "customer_id": 183,
                        "card_code": "C000183",
                        "name": "ABINA, S. L.",
                        "slp_code": 21,
                    },
                    "candidates": [],
                    "error_code": None,
                }
            ),
        },
        {"role": "assistant", "content": "He encontrado ABINA, S. L. (código SAP C000183)."},
        {"role": "user", "content": "Busca el cliente agromelca"},
        {"role": "assistant", "content": "Buscando el cliente Agromelca en el CRM…"},
        {"role": "user", "content": "¿Lo has encontrado?"},
    ]
    guarded_newer = enforce_hydba_crm_response_integrity(
        agent,
        "Sí, lo he encontrado: AGROMELCA, S. L. con código SAP C006789.",
        messages=abina_then_stalled_agromelca,
    )
    assert "C006789" not in guarded_newer
    assert "C000183" not in guarded_newer
    assert "resultado verificado" in guarded_newer.lower()


def test_unverified_result_or_missing_card_code_never_presents_c006789() -> None:
    """Cover both missing verified result (pending/failed) and verified record with card_code=None."""
    agent = SimpleNamespace(
        _user_id="hydba-one:sub-emp-21",
        session_id="sess-agromelca-3",
        valid_tool_names=set(),
        tools=[],
    )

    # Case A: No verified tool result exists after 'Buscando...' + '¿Lo has encontrado?'
    unverified_messages = [
        {"role": "user", "content": "Busca el cliente agromelca"},
        {"role": "assistant", "content": "Buscando el cliente Agromelca en el CRM…"},
        {"role": "user", "content": "¿Lo has encontrado?"},
    ]
    blocked = enforce_hydba_crm_response_integrity(
        agent,
        "Sí, he encontrado AGROMELCA, S. L. con código SAP C006789.",
        messages=unverified_messages,
    )
    assert "C006789" not in blocked
    assert "resultado verificado" in blocked.lower()
    assert "agromelca" in blocked.lower()

    # Case B: MCP tool execution failed / timed out -> reports real failure, never C006789
    failed_messages = [
        {"role": "user", "content": "Busca el cliente agromelca"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc_err",
                    "type": "function",
                    "function": {
                        "name": CANONICAL_SEARCH_CUSTOMER_NAME,
                        "arguments": '{"query": "agromelca"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tc_err",
            "name": CANONICAL_SEARCH_CUSTOMER_NAME,
            "content": json.dumps({"error": "Upstream CRM timeout"}),
        },
    ]
    err_reply = enforce_hydba_crm_response_integrity(
        agent,
        "El cliente AGROMELCA tiene el código SAP C006789.",
        messages=failed_messages,
    )
    assert "C006789" not in err_reply
    assert "error" in err_reply.lower() or "no se ha podido completar" in err_reply.lower()

    # Case C: Verified CRM2 record has card_code=None (e.g. LEAD without SAP code)
    no_code_messages = [
        {"role": "user", "content": "Busca el cliente agromelca"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc_nocode",
                    "type": "function",
                    "function": {
                        "name": CANONICAL_SEARCH_CUSTOMER_NAME,
                        "arguments": '{"query": "agromelca"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tc_nocode",
            "name": CANONICAL_SEARCH_CUSTOMER_NAME,
            "content": _agromelca_found_payload(card_code=None),
        },
    ]
    no_code_reply = enforce_hydba_crm_response_integrity(
        agent,
        "He localizado AGROMELCA, S. L. con código SAP C006789.",
        messages=no_code_messages,
    )
    assert "C006789" not in no_code_reply
    assert "AGROMELCA, S. L." in no_code_reply
    assert "235" in no_code_reply
    assert "no tiene código sap asignado" in no_code_reply.lower()


def test_pending_bv_and_multiple_candidates_require_confirmation_and_block_invented_codes() -> None:
    """When `resolved=False` (B/V approximate match or multiple matches), confirmation is mandatory."""
    agent = SimpleNamespace(_user_id="hydba-one:sub-emp-21", session_id="sess-bv-confirm")

    # Single B/V candidate (AVINA -> ABINA, S. L. C000183, resolved=False)
    bv_payload = _mcp_rendered_search_payload(
        {
            "status": "multiple_matches",
            "resolved": False,
            "query": "AVINA",
            "match_type": "approximate_name",
            "customer": None,
            "candidates": [
                {
                    "customer_id": 183,
                    "card_code": "C000183",
                    "name": "ABINA, S. L.",
                    "slp_code": 21,
                }
            ],
            "message": "No hay coincidencia exacta para 'AVINA'. ¿Te refieres a ABINA, S. L.?",
            "error_code": "AMBIGUOUS_CUSTOMER",
        }
    )
    bv_messages = [
        {"role": "user", "content": "Busca el cliente avina en CRM"},
        {
            "role": "tool",
            "tool_call_id": "tc_bv",
            "name": "tool_call",
            "content": bv_payload,
        },
    ]

    # Prematurely presenting ABINA as confirmed (or inventing C006789) is rewritten into confirmation prompt
    enforced_bv = enforce_hydba_crm_response_integrity(
        agent,
        "Queda identificado el cliente ABINA, S. L. con código SAP C006789.",
        messages=bv_messages,
    )
    assert "C006789" not in enforced_bv
    assert "¿Te refieres a ABINA, S. L. (código SAP C000183)?" in enforced_bv

    # Proper confirmation question using exact C000183 passes untouched
    valid_question = "No encontré «AVINA». ¿Te refieres a ABINA, S. L. (C000183)?"
    assert (
        enforce_hydba_crm_response_integrity(agent, valid_question, messages=bv_messages)
        == valid_question
    )


def test_confirming_abina_returns_customer_without_dispatching_create_visit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    hermes_rsa_key_path: Path,
) -> None:
    search_calls = []

    def search(args: dict[str, Any], **kwargs: Any) -> str:
        search_calls.append(args)
        return _mcp_rendered_search_payload({
            "status": "multiple_matches",
            "resolved": False,
            "query": "AVINA",
            "match_type": "approximate_name",
            "candidates": [{"customer_id": 183, "name": "ABINA, S. L.", "card_code": "C000183"}],
        })

    scripted = [
        _mock_openai_response(tool_calls=[{
            "id": "call_abina",
            "name": CANONICAL_SEARCH_CUSTOMER_NAME,
            "arguments": {"query": "AVINA"},
        }]),
        _mock_openai_response(content="¿Te refieres a ABINA, S. L. (código SAP C000183)?"),
        _mock_openai_response(tool_calls=[{
            "id": "call_unrequested_visit",
            "name": "mcp_hydba_crm_create_visit",
            "arguments": {"customer_id": 183},
        }]),
    ]

    try:
        agent, client = _build_hydba_agent(
            monkeypatch, tmp_path, hermes_rsa_key_path, scripted, tool_handler=search,
        )
        lookup = agent.run_conversation("Busca el cliente AVINA")
        assert "¿Te refieres a ABINA" in lookup["final_response"]
        reply = agent.run_conversation(
            f"{VOICE_LIVE_TURN_NOTE}\n\nSí.",
            conversation_history=lookup["messages"],
            persist_user_message="Sí.",
        )
    finally:
        registry.deregister(CANONICAL_SEARCH_CUSTOMER_NAME)

    assert reply["completed"]
    assert "ABINA, S. L." in reply["final_response"]
    assert "ID 183, código SAP C000183" in reply["final_response"]
    assert reply["messages"][-1]["content"] == reply["final_response"]
    assert len(search_calls) == 1
    assert len(client.calls) == 2  # The response proposing create_visit was never requested.


def test_tool_call_bridge_nudge_non_hydba_isolation_and_stream_buffering() -> None:
    """Verify deferred `tool_call` nudge generation, non-HYDBA session isolation, and stream buffering."""
    deferred_agent = SimpleNamespace(
        _user_id="hydba-one:sub-emp-21",
        session_id="sess-bridge",
        valid_tool_names={"tool_search", "tool_describe", "tool_call"},
        tools=[],
    )
    messages = [{"role": "user", "content": "Busca el cliente agromelca"}]
    nudge = build_hydba_crm_stop_nudge(
        deferred_agent,
        final_response="Buscando el cliente Agromelca en el CRM…",
        messages=messages,
    )
    assert nudge is not None
    assert "tool_call" in nudge
    assert CANONICAL_SEARCH_CUSTOMER_NAME in nudge
    assert "agromelca" in nudge.lower()

    assert should_buffer_hydba_crm_stream(deferred_agent, "Busca el cliente agromelca", []) is True
    assert should_buffer_hydba_crm_stream(deferred_agent, "¿Lo has encontrado?", messages) is True
    assert should_buffer_hydba_crm_stream(deferred_agent, "Hola, buenos días", []) is False

    # Non-HYDBA ONE sessions are completely untouched
    non_hydba = SimpleNamespace(
        _user_id="self-hosted:sub-emp-21",
        session_id="sess-dash",
        valid_tool_names={CANONICAL_SEARCH_CUSTOMER_NAME},
        tools=[],
    )
    assert (
        build_hydba_crm_stop_nudge(
            non_hydba,
            final_response="Buscando el cliente Agromelca en el CRM…",
            messages=messages,
        )
        is None
    )
    raw = "Texto libre con C006789 en sesión no HYDBA ONE."
    assert enforce_hydba_crm_response_integrity(non_hydba, raw, messages=messages) == raw
    assert should_buffer_hydba_crm_stream(non_hydba, "Busca el cliente agromelca", []) is False


def _abina_found_payload(*, card_code: str | None = "C000183") -> str:
    code_msg = f", código {card_code}" if card_code else ""
    return _mcp_rendered_search_payload(
        {
            "status": "found",
            "resolved": True,
            "query": "abina",
            "match_type": "exact_name",
            "customer": {
                "customer_id": 183,
                "card_code": card_code,
                "name": "ABINA, S. L.",
                "slp_code": 21,
                "customer_type": "CUSTOMER" if card_code else "LEAD",
                "level": "A",
            },
            "candidates": [],
            "message": f"Cliente identificado: ABINA, S. L. (ID 183{code_msg}).",
            "error_code": None,
        }
    )


def _assert_no_crossed_abina_agromelca(text: str) -> None:
    """Assert neither ABINA->C002142 nor AGROMELCA->C000183 crossed association appears in *text*."""
    import re

    lower = text.lower()
    assert not re.search(r"abina[^.;\n]{0,80}c002142", lower), f"Crossed ABINA->C002142 in: {text!r}"
    assert not re.search(r"c002142[^.;\n]{0,40}abina", lower), f"Crossed C002142->ABINA in: {text!r}"
    assert not re.search(r"agromelca[^.;\n]{0,80}c000183", lower), f"Crossed AGROMELCA->C000183 in: {text!r}"
    assert not re.search(r"c000183[^.;\n]{0,40}agromelca", lower), f"Crossed C000183->AGROMELCA in: {text!r}"


def _mock_stream_chunks(
    *,
    content_chunks: list[str] | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = None,
) -> list[Any]:
    """Build OpenAI chat-completion streaming chunks compatible with `agent/chat_completion_helpers.py`."""
    chunks: list[Any] = []
    for text in content_chunks or ():
        chunks.append(
            SimpleNamespace(
                id="chatcmpl-test",
                model="qwen3:30b-instruct",
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=text,
                            tool_calls=None,
                            reasoning=None,
                            reasoning_content=None,
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            )
        )
    if tool_calls:
        tc_deltas = [
            SimpleNamespace(
                index=idx,
                id=tc["id"],
                type="function",
                function=SimpleNamespace(
                    name=tc["name"],
                    arguments=json.dumps(tc["arguments"], ensure_ascii=False),
                ),
            )
            for idx, tc in enumerate(tool_calls)
        ]
        chunks.append(
            SimpleNamespace(
                id="chatcmpl-test",
                model="qwen3:30b-instruct",
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=tc_deltas,
                            reasoning=None,
                            reasoning_content=None,
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            )
        )
    effective_finish = finish_reason or ("tool_calls" if tool_calls else "stop")
    chunks.append(
        SimpleNamespace(
            id="chatcmpl-test",
            model="qwen3:30b-instruct",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=None,
                        reasoning=None,
                        reasoning_content=None,
                    ),
                    finish_reason=effective_finish,
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=30,
                total_tokens=130,
                prompt_tokens_details=None,
                completion_tokens_details=None,
            ),
        )
    )
    return chunks


def test_resolved_search_and_followup_build_summary_from_structured_customer_and_block_crossed_codes() -> None:
    """Resolved customer searches and follow-ups ('¿Lo has encontrado?') must generate the summary
    directly from the structured `customer` record(s), pairing official `name` and exact `card_code`
    and preventing crossed SAP codes across two verified records."""
    agent = SimpleNamespace(_user_id="hydba-one:sub-emp-21", session_id="sess-two-records")

    # 1. Two verified customer records resolved in the same turn, model swaps their SAP codes.
    same_turn_two_records = [
        {"role": "user", "content": "Busca los clientes Abina y Agromelca en el CRM"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc_abina",
                    "type": "function",
                    "function": {
                        "name": CANONICAL_SEARCH_CUSTOMER_NAME,
                        "arguments": '{"query": "Abina"}',
                    },
                },
                {
                    "id": "tc_agromelca",
                    "type": "function",
                    "function": {
                        "name": CANONICAL_SEARCH_CUSTOMER_NAME,
                        "arguments": '{"query": "Agromelca"}',
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tc_abina",
            "name": CANONICAL_SEARCH_CUSTOMER_NAME,
            "content": _abina_found_payload(card_code="C000183"),
        },
        {
            "role": "tool",
            "tool_call_id": "tc_agromelca",
            "name": CANONICAL_SEARCH_CUSTOMER_NAME,
            "content": _agromelca_found_payload(card_code="C002142"),
        },
    ]
    crossed_same_turn = enforce_hydba_crm_response_integrity(
        agent,
        "He encontrado ABINA, S. L. con código SAP C002142 y AGROMELCA, S. L. con código SAP C000183.",
        messages=same_turn_two_records,
    )
    assert "ABINA, S. L. (ID 183, código SAP C000183)" in crossed_same_turn
    assert "AGROMELCA, S. L. (ID 235, código SAP C002142)" in crossed_same_turn
    _assert_no_crossed_abina_agromelca(crossed_same_turn)

    # 2. Sequential verified searches (ABINA then AGROMELCA) + follow-up "¿Lo has encontrado?"
    #    where the model attaches ABINA's C000183 onto AGROMELCA.
    two_turn_followup = [
        {"role": "user", "content": "Busca el cliente Abina"},
        {
            "role": "tool",
            "tool_call_id": "tc_abina_1",
            "name": CANONICAL_SEARCH_CUSTOMER_NAME,
            "content": _abina_found_payload(card_code="C000183"),
        },
        {"role": "assistant", "content": "He encontrado el cliente ABINA, S. L. en el CRM (ID 183, código SAP C000183)."},
        {"role": "user", "content": "Busca el cliente Agromelca"},
        {
            "role": "tool",
            "tool_call_id": "tc_agromelca_2",
            "name": CANONICAL_SEARCH_CUSTOMER_NAME,
            "content": _agromelca_found_payload(card_code="C002142"),
        },
        {"role": "assistant", "content": "Buscando el cliente Agromelca en el CRM…"},
        {"role": "user", "content": "¿Lo has encontrado?"},
    ]
    followup_reply = enforce_hydba_crm_response_integrity(
        agent,
        "Sí, he encontrado AGROMELCA, S. L. con código SAP C000183.",
        messages=two_turn_followup,
    )
    assert followup_reply.startswith("Sí, he encontrado")
    assert "AGROMELCA, S. L." in followup_reply
    assert "C002142" in followup_reply
    assert "C000183" not in followup_reply
    _assert_no_crossed_abina_agromelca(followup_reply)

    # 3. Recap turn (no fresh search_customer in current turn) where model crosses the two verified codes,
    #    both name-before-code and code-before-name phrasings.
    recap_messages = [
        {"role": "user", "content": "Busca el cliente Abina"},
        {
            "role": "tool",
            "tool_call_id": "tc_abina_r",
            "name": CANONICAL_SEARCH_CUSTOMER_NAME,
            "content": _abina_found_payload(card_code="C000183"),
        },
        {"role": "assistant", "content": "He encontrado el cliente ABINA, S. L. en el CRM (ID 183, código SAP C000183)."},
        {"role": "user", "content": "Busca el cliente Agromelca"},
        {
            "role": "tool",
            "tool_call_id": "tc_agromelca_r",
            "name": CANONICAL_SEARCH_CUSTOMER_NAME,
            "content": _agromelca_found_payload(card_code="C002142"),
        },
        {"role": "assistant", "content": "He encontrado el cliente AGROMELCA, S. L. en el CRM (ID 235, código SAP C002142)."},
        {"role": "user", "content": "Resúmeme esos dos registros"},
    ]
    for bad_recap in (
        "ABINA, S. L. tiene código SAP C002142 y AGROMELCA, S. L. tiene código SAP C000183.",
        "El código SAP C002142 es de ABINA, S. L., mientras que C000183 es de AGROMELCA, S. L.",
    ):
        fixed_recap = enforce_hydba_crm_response_integrity(agent, bad_recap, messages=recap_messages)
        assert "ABINA, S. L. (ID 183, código SAP C000183)" in fixed_recap
        assert "AGROMELCA, S. L. (ID 235, código SAP C002142)" in fixed_recap
        _assert_no_crossed_abina_agromelca(fixed_recap)

    # 4. Follow-up "¿Lo has encontrado?" on a resolved customer with card_code=None preserves no-SAP wording.
    no_code_followup = [
        {"role": "user", "content": "Busca el cliente Agromelca"},
        {
            "role": "tool",
            "tool_call_id": "tc_lead",
            "name": CANONICAL_SEARCH_CUSTOMER_NAME,
            "content": _agromelca_found_payload(card_code=None),
        },
        {"role": "assistant", "content": "Buscando el cliente Agromelca en el CRM…"},
        {"role": "user", "content": "¿Lo has encontrado?"},
    ]
    lead_followup = enforce_hydba_crm_response_integrity(
        agent,
        "Sí, lo he encontrado con código SAP C000183.",
        messages=no_code_followup,
    )
    assert lead_followup.startswith("Sí, he encontrado")
    assert "AGROMELCA, S. L." in lead_followup
    assert "no tiene código sap asignado" in lead_followup.lower()
    assert "C000183" not in lead_followup

    # 5. Same-turn search_customer + create_visit preserves the visit confirmation when codes are valid,
    #    while still blocking crossed codes.
    visit_turn = list(same_turn_two_records) + [
        {
            "role": "tool",
            "tool_call_id": "tc_visit",
            "name": "mcp__hydba_crm__create_visit",
            "content": json.dumps({"status": "created", "visit_id": 901}),
        }
    ]
    valid_visit_msg = "He registrado la visita 901 para AGROMELCA, S. L. (código SAP C002142)."
    assert enforce_hydba_crm_response_integrity(agent, valid_visit_msg, messages=visit_turn) == valid_visit_msg
    crossed_visit_msg = "He registrado la visita 901 para AGROMELCA, S. L. (código SAP C000183)."
    fixed_visit = enforce_hydba_crm_response_integrity(agent, crossed_visit_msg, messages=visit_turn)
    _assert_no_crossed_abina_agromelca(fixed_visit)


def test_crossed_codes_never_emitted_in_chat_or_tts_on_two_verified_records(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    hermes_rsa_key_path: Path,
) -> None:
    """End-to-end gateway turn regression: with two verified CRM records (ABINA C000183 and
    AGROMELCA C002142) and a model response that streams and returns crossed SAP codes, neither
    chat events (`message.delta`, `message.interim`, `message.complete`) nor TTS (streaming
    `tts_queue` and non-streaming `_speak_text_with_barge`) emit the crossed association."""
    import queue
    import threading
    import tui_gateway.server as srv

    def _search_handler(args: dict[str, Any], **kwargs: Any) -> str:
        del kwargs
        q = str(args.get("query") or "").strip().lower()
        if "abina" in q:
            return _abina_found_payload(card_code="C000183")
        if "agromelca" in q:
            return _agromelca_found_payload(card_code="C002142")
        raise AssertionError(f"Unexpected query: {q!r}")

    def _run_gateway_turn(
        *,
        prompt_text: str,
        streaming_tts: bool,
        round1_interim_chunks: list[str] | None = None,
    ) -> tuple[list[tuple[str, dict[str, Any]]], list[Any], list[str]]:
        scripted = [
            # Round 1: model emits optional interim commentary beside two search_customer calls
            _mock_stream_chunks(
                content_chunks=round1_interim_chunks,
                tool_calls=[
                    {
                        "id": "call_abina_e2e",
                        "name": CANONICAL_SEARCH_CUSTOMER_NAME,
                        "arguments": {"query": "Abina"},
                    },
                    {
                        "id": "call_agromelca_e2e",
                        "name": CANONICAL_SEARCH_CUSTOMER_NAME,
                        "arguments": {"query": "Agromelca"},
                    },
                ],
                finish_reason="tool_calls",
            ),
            # Round 2: model streams crossed SAP codes for the two verified records
            _mock_stream_chunks(
                content_chunks=[
                    "He encontrado ABINA, S. L. con código SAP C002142 ",
                    "y AGROMELCA, S. L. con código SAP C000183.",
                ],
                finish_reason="stop",
            ),
        ]

        emitted: list[tuple[str, dict[str, Any]]] = []
        tts_items: list[Any] = []
        spoken_barge: list[str] = []
        spoken_done = threading.Event()

        def _capture_barge(raw_text: str) -> None:
            spoken_barge.append(raw_text)
            spoken_done.set()

        monkeypatch.setattr(srv, "_emit", lambda event, _sid, payload=None: emitted.append((event, dict(payload or {}))))
        monkeypatch.setattr(srv, "_load_interim_assistant_messages", lambda: True)
        monkeypatch.setattr(srv, "_is_bot_mode_session", lambda _s: False)
        monkeypatch.setattr(srv, "_voice_tts_enabled", lambda: not streaming_tts)
        monkeypatch.setattr(srv, "_speak_text_with_barge", _capture_barge)

        try:
            agent, _client = _build_hydba_agent(
                monkeypatch,
                tmp_path,
                hermes_rsa_key_path,
                scripted,
                tool_handler=_search_handler,
            )
            agent._disable_streaming = False

            session = {
                "agent": agent,
                "session_key": agent.session_id,
                "history": [],
                "history_lock": threading.Lock(),
                "history_version": 0,
            }
            tts_q = queue.Queue() if streaming_tts else None
            st = srv._TurnRun(
                agent=agent,
                one_turn_restore=None,
                terminal_callback=None,
                receipt_committed=True,
                tts_queue=tts_q,
            )

            srv._invoke_agent(
                "ui-sid-1",
                session,
                st,
                prompt_text,
                prompt_text,
                None,
                [],
                None,
                None,
            )
            payload, raw, status = srv._complete_turn_payload(session, st, None, 80)
            srv._emit("message.complete", "ui-sid-1", payload)
            if status == "complete":
                srv._after_complete_turn("ui-sid-1", session, st, raw)
            if not streaming_tts:
                assert spoken_done.wait(5.0), "Expected non-streaming TTS fallback to run"
            if st.tts_queue is not None:
                st.tts_queue.put(None)
                while not st.tts_queue.empty():
                    tts_items.append(st.tts_queue.get_nowait())
        finally:
            registry.deregister(CANONICAL_SEARCH_CUSTOMER_NAME)

        return emitted, tts_items, spoken_barge

    # Path A: Pre-turn buffered CRM prompt with interim crossed commentary + streaming TTS (`st.tts_queue`)
    emitted_a, tts_items_a, spoken_a = _run_gateway_turn(
        prompt_text="Busca los clientes Abina y Agromelca en el CRM",
        streaming_tts=True,
        round1_interim_chunks=["Consultando ABINA (C002142) y AGROMELCA (C000183)..."],
    )
    chat_deltas_a = [p for ev, p in emitted_a if ev == "message.delta"]
    chat_interims_a = [p for ev, p in emitted_a if ev == "message.interim"]
    chat_completes_a = [p for ev, p in emitted_a if ev == "message.complete"]
    assert chat_deltas_a == []
    assert chat_interims_a == []
    assert len(chat_completes_a) == 1
    complete_text_a = chat_completes_a[0]["text"]
    assert "ABINA, S. L. (ID 183, código SAP C000183)" in complete_text_a
    assert "AGROMELCA, S. L. (ID 235, código SAP C002142)" in complete_text_a
    _assert_no_crossed_abina_agromelca(complete_text_a)

    spoken_chunks_a = [item for item in tts_items_a if isinstance(item, str)]
    assert spoken_chunks_a == [complete_text_a]
    assert tts_items_a[-1] is None
    for chunk in spoken_chunks_a:
        _assert_no_crossed_abina_agromelca(chunk)
    assert spoken_a == []

    # Path B: Prompt without pre-turn CRM keywords (latched mid-turn by `mark_hydba_crm_search_invoked`)
    #         with non-streaming TTS fallback (`_speak_text_with_barge`)
    emitted_b, tts_items_b, spoken_b = _run_gateway_turn(
        prompt_text="Comprueba esos dos registros",
        streaming_tts=False,
    )
    assert [p for ev, p in emitted_b if ev == "message.delta"] == []
    assert [p for ev, p in emitted_b if ev == "message.interim"] == []
    complete_text_b = [p for ev, p in emitted_b if ev == "message.complete"][0]["text"]
    assert "ABINA, S. L. (ID 183, código SAP C000183)" in complete_text_b
    assert "AGROMELCA, S. L. (ID 235, código SAP C002142)" in complete_text_b
    _assert_no_crossed_abina_agromelca(complete_text_b)
    assert tts_items_b == []
    assert spoken_b == [complete_text_b]
    _assert_no_crossed_abina_agromelca(spoken_b[0])
