"""Response integrity, SAP ``card_code`` grounding, and follow-up verification for HYDBA ONE CRM turns.

Scoped strictly to HYDBA ONE sessions (``hydba-one:*``). Non-HYDBA sessions are never touched.

Responsibilities:
1. Prevent progress-only narration (e.g. "Buscando el cliente Agromelca en el CRM…") from
   completing a turn as if ``search_customer`` had already executed.
2. On follow-up questions (e.g. "¿Lo has encontrado?"), either recover the verified
   ``search_customer`` structured result linked to that search, re-prompt the model to execute
   ``search_customer`` when the prior turn never completed a tool call, or report the real
   unverified/error status if no result can be obtained.
3. Enforce that any SAP customer code (``card_code``, e.g. ``C002142``) shown or spoken comes
   directly from the verified ``search_customer`` structured payload — never allowing
   hallucinated codes (such as ``C006789``) or fabricated codes for records with
   ``card_code=None``.
4. Require explicit user confirmation whenever ``search_customer`` returns ``resolved=False``
   with ``candidates`` (ambiguous multiple matches or B/V phonetic fallback candidates).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import json
import re
from typing import Any, Optional

from tools.hydba_crm_diagnostics import (
    CANONICAL_SEARCH_CUSTOMER_NAME,
    LEGACY_SEARCH_CUSTOMER_NAME,
    SEARCH_CUSTOMER_TOOL_NAMES,
    is_hydba_one_agent,
)

HYDBA_CRM_GUARD_SYNTHETIC_FLAG = "_hydba_crm_guard_synthetic"
_GUARD_NUDGE_COUNTER_ATTR = "_hydba_crm_guard_nudges"
_STREAM_BUFFER_FLAG_ATTR = "_hydba_crm_buffer_stream"
_MAX_GUARD_NUDGES_PER_TURN = 2
_NON_SEARCH_CRM_TOOL_NAMES = frozenset(
    {
        "mcp__hydba_crm__create_visit",
        "mcp_hydba_crm_create_visit",
    }
)
_GENERIC_COMPANY_TOKENS = frozenset(
    {
        "s", "l", "sl", "slu", "sll", "sa", "sau", "sc", "coop", "sociedad", "limitada",
        "anonima", "unipersonal", "de", "del", "la", "las", "el", "los", "y", "e",
        "cliente", "clientes", "ficha", "empresa", "grupo", "hnos", "hermanos",
    }
)

_SYNTHETIC_ROW_FLAGS = (
    HYDBA_CRM_GUARD_SYNTHETIC_FLAG,
    "_todo_snapshot_synthetic",
    "_empty_recovery_synthetic",
    "_empty_terminal_sentinel",
    "_thinking_prefill",
    "_verification_stop_synthetic",
    "_pre_verify_synthetic",
    "_kanban_stop_synthetic",
    "_dropped_toolcall_nudge",
)

# Leading HUD / voice-live / interruption bracketed notes prepended onto user wire messages.
_LEADING_HUD_NOTES_RE = re.compile(r"^(?:\s*\[Note:[^\]]*\]\s*)+", re.IGNORECASE | re.DOTALL)

# SAP Business One customer CardCode tokens (e.g. C002142, C006789, CL00123) and explicit labels.
_SAP_CODE_TOKEN_RE = re.compile(r"\b(?:C|CL|CLI)\d{3,10}\b", re.IGNORECASE)
_EXPLICIT_SAP_LABEL_RE = re.compile(
    r"(?i)\bc[oó]digo\s+sap(?:\s+es)?\s*[:=-]?\s*[«\"'`]?([A-Za-z]{1,5}\d{2,12})[»\"'`]?\b"
)

# Customer search intent in user utterances.
_USER_SEARCH_REQUEST_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:busca|buscar|b[uú]scame|localiza|localizar|encuentra|encontrar|consulta|consultar|revisa|ver|dime|cu[aá]l\s+es)"
    r"[^.?!\n]{0,80}\b(?:cliente|ficha|c[oó]digo\s+sap|card_code|crm)\b"
    r"|(?:cliente|ficha|c[oó]digo\s+sap)\b[^.?!\n]{0,80}\b(?:en\s+(?:el\s+)?crm|de\s+[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9])"
    r"|(?:busca|buscar|b[uú]scame|localiza|encuentra)\s+(?:a|al|el|la)?\s*[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]"
    r")"
)

_QUERY_HINT_PATTERNS = (
    re.compile(
        r"(?i)\b(?:busca(?:r)?|b[uú]scame|localiza(?:r)?|encuentra|consulta(?:r)?)\s+"
        r"(?:el\s+|la\s+|al\s+)?(?:cliente|ficha(?:\s+de)?)\s+"
        r"[«\"'`]?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9][A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9 .,'&_-]{1,80}?)[»\"'`]?"
        r"(?:\s+en\s+(?:el\s+)?crm\b|[.?!]|$)"
    ),
    re.compile(
        r"(?i)\bc[oó]digo\s+sap\s+(?:de|del\s+cliente)\s+"
        r"[«\"'`]?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9][A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9 .,'&_-]{1,80}?)[»\"'`]?"
        r"(?:\s+en\s+(?:el\s+)?crm\b|[.?!]|$)"
    ),
    re.compile(
        r"(?i)\bbuscando\s+(?:el\s+|la\s+|al\s+)?(?:cliente|ficha(?:\s+de)?)\s+"
        r"[«\"'`]?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9][A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9 .,'&_-]{1,80}?)[»\"'`]?"
        r"(?:\s+en\s+(?:el\s+)?crm\b|[.?!…]|$)"
    ),
)

# Follow-up questions checking on a preceding search ("¿Lo has encontrado?", "¿Cuál es su código SAP?").
_SEARCH_FOLLOWUP_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:lo|la|los|las)\s+has\s+(?:encontrado|localizado|visto|buscado|hallado)\b"
    r"|\b(?:lo|la|los|las)\s+(?:encontraste|localizaste|tienes)\b"
    r"|\bhas\s+(?:encontrado|localizado)\s+(?:el\s+cliente|los\s+clientes|la\s+ficha|las\s+fichas|algo)\b"
    r"|\b(?:hay|tienes)\s+(?:alg[uú]n\s+)?resultado(?:s)?\b"
    r"|\b(?:qu[eé]|cu[aá]l(?:es)?)\s+(?:c[oó]digo(?:s)?(?:\s+sap)?|id|ficha(?:s)?)\s+(?:tiene(?:n)?|es|son|le(?:s)?\s+corresponde(?:n)?)\b"
    r"|\bcu[aá]l(?:es)?\s+(?:es|son)\s+(?:su|sus|el|los)\s+c[oó]digo(?:s)?(?:\s+sap)?\b"
    r"|\bya\s+(?:est[aá]|termin[oó]|(?:lo|la|los|las)\s+tienes)\b"
    r")"
)

# Assistant replies that narrate an in-progress or imminent CRM lookup without actual results.
_PROGRESS_NARRATION_RE = re.compile(
    r"(?i)(?:^|[.?!]\s*)(?:"
    r"(?:estoy\s+|sigo\s+|continuo\s+|contin[uú]o\s+)?(?:buscando|consultando|localizando|verificando|comprobando)\b"
    r"|(?:voy\s+a|procedo\s+a|d[eé]jame|perm[ií]teme)\s+(?:buscar|consultar|localizar|verificar|comprobar)\b"
    r"|un\s+momento[^.!?\n]{0,60}\b(?:busc|consult|localiz|crm)\w*"
    r")"
)

_TERMINAL_RESULT_INDICATOR_RE = re.compile(
    r"(?i)\b(?:"
    r"he\s+(?:encontrado|localizado)"
    r"|no\s+he\s+(?:encontrado|localizado|podido)"
    r"|no\s+(?:se\s+ha\s+encontrado|dispongo|existe|aparece|figura|puedo\s+confirmar)"
    r"|todav[ií]a\s+no\s+dispongo"
    r"|te\s+refieres\s+a"
    r"|varias\s+(?:coincidencias|fichas|candidatas)"
    r")\b"
)

_CLAIMS_CUSTOMER_FOUND_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:s[ií]\s*,?\s*)?(?:lo\s+|la\s+)?he\s+(?:encontrado|localizado|hallado|identificado)\b"
    r"|(?:s[ií]\s*,?\s*)?(?:lo\s+|la\s+)?encontr[eé]\b"
    r"|el\s+cliente\s+(?:es|encontrado|localizado)\b"
    r"|la\s+ficha\s+(?:es|corresponde)\b"
    r"|(?:su\s+|con\s+)?c[oó]digo\s+sap\s+(?:es\s+)?[A-Za-z0-9]"
    r"|registrad[oa]\s+en\s+(?:el\s+)?crm\s+con\b"
    r")"
)

_CLAIMS_NOT_FOUND_OR_PENDING_RE = re.compile(
    r"(?i)\b(?:"
    r"no\s+(?:lo\s+|la\s+)?he\s+(?:encontrado|localizado)"
    r"|no\s+(?:se\s+ha\s+encontrado|existe|aparece|figura|dispongo)"
    r"|todav[ií]a\s+no\s+(?:lo\s+he\s+encontrado|dispongo|tengo)"
    r"|sigo\s+buscando"
    r")\b"
)

_NEGATED_SAP_CODE_RE = re.compile(
    r"(?i)\b(?:"
    r"sin\s+c[oó]digo\s+sap"
    r"|no\s+(?:tiene|dispone\s+de|cuenta\s+con|trae|presenta)\s+(?:un\s+)?c[oó]digo\s+sap"
    r"|c[oó]digo\s+sap\s+(?:no\s+asignado|pendiente|vac[ií]o|nulo)"
    r")\b"
)

_CONFIRMATION_PROMPT_RE = re.compile(
    r"(?i)(?:\?|¿|\b(?:te\s+refieres|confirma(?:r|s)?|confirmaci[oó]n|elige|indica(?:me)?\s+cu[aá]l|selecciona|cu[aá]l\s+de\s+ell[oa]s)\b)"
)

_PREMATURE_RESOLUTION_RE = re.compile(
    r"(?i)\b(?:queda\s+identificad[oa]|he\s+seleccionado|usaremos\s+la\s+ficha|registrando\s+visita)\b"
)


@dataclass(frozen=True)
class CrmSearchObservation:
    """Parsed structured outcome of a single ``search_customer`` execution in transcript order."""

    msg_idx: int
    turn_user_idx: int
    status: str
    resolved: bool
    query: str = ""
    match_type: Optional[str] = None
    customer: Optional[dict[str, Any]] = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    message: Optional[str] = None
    error_code: Optional[str] = None


@dataclass(frozen=True)
class HydbaCrmTurnState:
    """Resolved CRM lookup context for the active HYDBA ONE turn."""

    current_user_idx: int
    current_user_text: str
    active_observation: Optional[CrmSearchObservation]
    turn_observations: list[CrmSearchObservation]
    all_observations: list[CrmSearchObservation]
    has_unverified_pending_search: bool
    pending_query: str = ""
    is_followup_turn: bool = False


def reset_hydba_crm_turn_guard(agent: Any) -> None:
    """Reset per-turn guard nudge counter and mid-turn stream buffer flag at turn start."""
    if not is_hydba_one_agent(agent):
        return
    try:
        setattr(agent, _GUARD_NUDGE_COUNTER_ATTR, 0)
        setattr(agent, _STREAM_BUFFER_FLAG_ATTR, False)
    except Exception:
        pass


def mark_hydba_crm_search_invoked(agent: Any, tool_calls: Sequence[Any]) -> None:
    """Latch mid-turn stream buffering whenever a HYDBA ONE turn invokes ``search_customer``."""
    if not is_hydba_one_agent(agent):
        return
    for tc in tool_calls or ():
        if _extract_tool_call_search_query(tc) is not None:
            try:
                setattr(agent, _STREAM_BUFFER_FLAG_ATTR, True)
            except Exception:
                pass
            return


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def clean_user_utterance(raw_content: Any) -> str:
    """Return user text stripped of leading runtime/HUD ``[Note: ...]`` blocks."""
    text = _flatten_content(raw_content).strip()
    if not text:
        return ""
    return _LEADING_HUD_NOTES_RE.sub("", text).strip()


def _is_synthetic_row(msg: Any) -> bool:
    return isinstance(msg, Mapping) and any(bool(msg.get(flag)) for flag in _SYNTHETIC_ROW_FLAGS)


def is_customer_search_request(user_text: str) -> bool:
    clean = clean_user_utterance(user_text)
    if not clean:
        return False
    return bool(_USER_SEARCH_REQUEST_RE.search(clean))


def extract_customer_query_hint(text: str) -> str:
    clean = clean_user_utterance(text)
    for pattern in _QUERY_HINT_PATTERNS:
        match = pattern.search(clean)
        if match:
            candidate = match.group(1).strip(" \t\r\n.,;:?!«»\"'`…")
            candidate = re.sub(r"(?i)\s+en\s+(?:el\s+)?crm$", "", candidate).strip()
            if candidate:
                return candidate
    return ""


def is_search_status_followup(user_text: str) -> bool:
    clean = clean_user_utterance(user_text)
    if not clean or len(clean) > 200:
        return False
    return bool(_SEARCH_FOLLOWUP_RE.search(clean))


def is_unverified_search_progress_reply(assistant_text: str) -> bool:
    """True when the assistant reply is only a progress/intent announcement ('Buscando...')
    rather than an actual lookup outcome."""
    text = (assistant_text or "").strip()
    if not text or len(text) > 360:
        return False
    if extract_mentioned_sap_codes(text):
        return False
    if _TERMINAL_RESULT_INDICATOR_RE.search(text):
        return False
    return bool(_PROGRESS_NARRATION_RE.search(text))


def extract_mentioned_sap_codes(text: str) -> list[str]:
    """Extract unique SAP customer codes mentioned in *text* in uppercase order of appearance."""
    if not isinstance(text, str) or not text:
        return []
    seen: list[str] = []
    for match in _SAP_CODE_TOKEN_RE.finditer(text):
        token = match.group(0).strip().upper()
        if token and token not in seen:
            seen.append(token)
    for match in _EXPLICIT_SAP_LABEL_RE.finditer(text):
        token = match.group(1).strip().upper()
        if token and token not in seen:
            seen.append(token)
    return seen


def _replace_sap_codes(text: str, exact_card_code: str, allowed_upper: set[str]) -> str:
    """Replace any unverified SAP code tokens in *text* with *exact_card_code*."""

    def _sub_token(match: re.Match[str]) -> str:
        raw = match.group(0)
        return raw if raw.strip().upper() in allowed_upper else exact_card_code

    updated = _SAP_CODE_TOKEN_RE.sub(_sub_token, text)

    def _sub_labeled(match: re.Match[str]) -> str:
        code = match.group(1)
        if code.strip().upper() in allowed_upper:
            return match.group(0)
        full = match.group(0)
        start, end = match.span(1)
        rel_start = start - match.start(0)
        rel_end = end - match.start(0)
        return full[:rel_start] + exact_card_code + full[rel_end:]

    return _EXPLICIT_SAP_LABEL_RE.sub(_sub_labeled, updated)


def _extract_tool_call_search_query(tc: Any) -> Optional[str]:
    """If *tc* invokes ``search_customer`` (directly or via ``tool_call``), return its query string."""
    fn = getattr(tc, "function", None)
    if fn is None and isinstance(tc, Mapping):
        fn = tc.get("function")
    name = getattr(fn, "name", None) if fn is not None else None
    if name is None and isinstance(fn, Mapping):
        name = fn.get("name")
    if not isinstance(name, str) or not name:
        return None

    raw_args = getattr(fn, "arguments", None) if fn is not None else None
    if raw_args is None and isinstance(fn, Mapping):
        raw_args = fn.get("arguments")
    try:
        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except Exception:
        parsed_args = {}
    if not isinstance(parsed_args, Mapping):
        parsed_args = {}

    if name in SEARCH_CUSTOMER_TOOL_NAMES:
        return str(parsed_args.get("query") or "").strip()

    if name == "tool_call":
        calls = parsed_args.get("calls")
        if isinstance(calls, list):
            for entry in calls:
                if isinstance(entry, Mapping) and entry.get("name") in SEARCH_CUSTOMER_TOOL_NAMES:
                    nested_args = entry.get("arguments")
                    if isinstance(nested_args, Mapping):
                        return str(nested_args.get("query") or "").strip()
                    return ""
        if parsed_args.get("name") in SEARCH_CUSTOMER_TOOL_NAMES:
            nested_args = parsed_args.get("arguments")
            if isinstance(nested_args, Mapping):
                return str(nested_args.get("query") or "").strip()
            return ""
    return None


def _tool_call_id(tc: Any) -> Optional[str]:
    if isinstance(tc, Mapping):
        cid = tc.get("id") or tc.get("call_id") or tc.get("tool_call_id")
    else:
        cid = getattr(tc, "id", None) or getattr(tc, "call_id", None)
    return str(cid).strip() if isinstance(cid, str) and cid.strip() else None


_UNTRUSTED_WRAPPER_RE = re.compile(
    r"^<untrusted_tool_result\b[^>]*>\s*(?:.*?\n\n)?(.*?)\s*</untrusted_tool_result>\s*$",
    re.DOTALL | re.IGNORECASE,
)


def _decode_tool_json_payload(raw_text: str) -> Any:
    """Decode the JSON object inside a Hermes ``role == 'tool'`` message, unwrapping
    ``<untrusted_tool_result>`` delimiters and ignoring trailing runtime/guardrail notes."""
    candidate = raw_text.strip()
    if not candidate:
        return None
    wrapper_match = _UNTRUSTED_WRAPPER_RE.match(candidate)
    if wrapper_match:
        candidate = wrapper_match.group(1).strip()
    try:
        return json.loads(candidate)
    except Exception:
        pass
    brace_idx = candidate.find("{")
    if brace_idx >= 0:
        try:
            obj, _end = json.JSONDecoder().raw_decode(candidate, brace_idx)
            return obj
        except Exception:
            return None
    return None


def _parse_search_customer_payload(
    raw_content: Any,
    *,
    msg_idx: int,
    turn_user_idx: int,
    fallback_query: str = "",
    require_crm_shape: bool = False,
) -> Optional[CrmSearchObservation]:
    """Parse a ``role == 'tool'`` payload rendered by MCP / FastMCP into a ``CrmSearchObservation``."""
    parsed: Any = raw_content
    if isinstance(raw_content, list):
        raw_content = _flatten_content(raw_content)
    if isinstance(raw_content, str):
        stripped = raw_content.strip()
        if not stripped:
            return None
        parsed = _decode_tool_json_payload(stripped)
        if parsed is None:
            if require_crm_shape:
                return None
            return CrmSearchObservation(
                msg_idx=msg_idx,
                turn_user_idx=turn_user_idx,
                status="error",
                resolved=False,
                query=fallback_query,
                error_code="TOOL_PARSE_ERROR",
            )

    if not isinstance(parsed, Mapping):
        return None

    if parsed.get("error") and "status" not in parsed and "structuredContent" not in parsed:
        if require_crm_shape:
            return None
        err_lower = str(parsed.get("error") or "").lower()
        err_code = "CRM_TOOL_ERROR"
        if "identity" in err_lower or "delegation" in err_lower:
            err_code = "AUTHENTICATION_FAILED"
        elif "not permitted" in err_lower or "permission" in err_lower:
            err_code = "PERMISSION_DENIED"
        return CrmSearchObservation(
            msg_idx=msg_idx,
            turn_user_idx=turn_user_idx,
            status="error",
            resolved=False,
            query=fallback_query,
            error_code=err_code,
        )

    inner: Any = parsed.get("structuredContent")
    if not isinstance(inner, Mapping):
        candidate_inner = parsed.get("result")
        if isinstance(candidate_inner, str):
            try:
                candidate_inner = json.loads(candidate_inner)
            except Exception:
                candidate_inner = None
        inner = candidate_inner if isinstance(candidate_inner, Mapping) else parsed

    if not isinstance(inner, Mapping):
        return None

    has_crm_keys = (
        isinstance(inner.get("status"), str)
        and inner.get("status") in {"found", "multiple_matches", "not_found", "error"}
        and ("resolved" in inner or "customer" in inner or "candidates" in inner)
    )
    if not has_crm_keys:
        if require_crm_shape:
            return None
        return CrmSearchObservation(
            msg_idx=msg_idx,
            turn_user_idx=turn_user_idx,
            status="error",
            resolved=False,
            query=fallback_query,
            error_code="UNEXPECTED_CRM_PAYLOAD",
        )

    status = str(inner.get("status") or "error").strip()
    resolved = bool(inner.get("resolved") is True)
    query = str(inner.get("query") or fallback_query or "").strip()
    match_type = str(inner["match_type"]).strip() if isinstance(inner.get("match_type"), str) else None
    raw_customer = inner.get("customer")
    customer = dict(raw_customer) if isinstance(raw_customer, Mapping) else None
    raw_candidates = inner.get("candidates")
    candidates = (
        [dict(item) for item in raw_candidates if isinstance(item, Mapping)]
        if isinstance(raw_candidates, list)
        else []
    )
    msg_text = str(inner["message"]).strip() if isinstance(inner.get("message"), str) and inner["message"].strip() else None
    error_code = str(inner["error_code"]).strip() if isinstance(inner.get("error_code"), str) and inner["error_code"].strip() else None

    return CrmSearchObservation(
        msg_idx=msg_idx,
        turn_user_idx=turn_user_idx,
        status=status,
        resolved=resolved,
        query=query,
        match_type=match_type,
        customer=customer,
        candidates=candidates,
        message=msg_text,
        error_code=error_code,
    )


def extract_search_customer_observations(
    messages: Sequence[Mapping[str, Any]],
) -> list[CrmSearchObservation]:
    """Extract all ``search_customer`` tool observations from *messages* in chronological order."""
    observations: list[CrmSearchObservation] = []
    tracked_calls: dict[str, str] = {}
    last_real_user_idx = -1

    for idx, msg in enumerate(messages or ()):
        if not isinstance(msg, Mapping) or _is_synthetic_row(msg):
            continue
        role = msg.get("role")
        if role == "user":
            if msg.get("display_kind") not in {"personality_switch", "model_switch"}:
                last_real_user_idx = idx
            continue
        if role == "assistant":
            for tc in msg.get("tool_calls") or ():
                query_arg = _extract_tool_call_search_query(tc)
                if query_arg is not None:
                    cid = _tool_call_id(tc)
                    if cid:
                        tracked_calls[cid] = query_arg
            continue
        if role == "tool":
            t_cid = str(msg.get("tool_call_id") or "").strip()
            t_name = str(msg.get("name") or "").strip()
            is_tracked = bool(t_cid and t_cid in tracked_calls)
            is_direct_name = t_name in SEARCH_CUSTOMER_TOOL_NAMES
            is_bridge_name = t_name == "tool_call"
            if not (is_tracked or is_direct_name or is_bridge_name):
                continue
            fallback_query = tracked_calls.get(t_cid, "")
            obs = _parse_search_customer_payload(
                msg.get("content"),
                msg_idx=idx,
                turn_user_idx=last_real_user_idx,
                fallback_query=fallback_query,
                require_crm_shape=not (is_tracked or is_direct_name),
            )
            if obs is not None:
                observations.append(obs)
    return observations


def resolve_hydba_crm_turn_state(
    messages: Sequence[Mapping[str, Any]],
) -> HydbaCrmTurnState:
    """Resolve the active ``CrmSearchObservation`` (or pending unverified search) for this turn."""
    real_user_rows: list[tuple[int, str]] = []
    for idx, msg in enumerate(messages or ()):
        if not isinstance(msg, Mapping) or _is_synthetic_row(msg):
            continue
        if msg.get("role") == "user" and msg.get("display_kind") not in {"personality_switch", "model_switch"}:
            real_user_rows.append((idx, clean_user_utterance(msg.get("content"))))

    current_user_idx = real_user_rows[-1][0] if real_user_rows else -1
    current_user_text = real_user_rows[-1][1] if real_user_rows else ""

    all_obs = extract_search_customer_observations(messages)
    turn_obs = [obs for obs in all_obs if obs.turn_user_idx == current_user_idx and current_user_idx >= 0]

    if turn_obs:
        return HydbaCrmTurnState(
            current_user_idx=current_user_idx,
            current_user_text=current_user_text,
            active_observation=turn_obs[-1],
            turn_observations=turn_obs,
            all_observations=all_obs,
            has_unverified_pending_search=False,
            pending_query=turn_obs[-1].query,
            is_followup_turn=is_search_status_followup(current_user_text),
        )

    # No search_customer executed yet in the current turn.
    if is_customer_search_request(current_user_text):
        return HydbaCrmTurnState(
            current_user_idx=current_user_idx,
            current_user_text=current_user_text,
            active_observation=None,
            turn_observations=[],
            all_observations=all_obs,
            has_unverified_pending_search=True,
            pending_query=extract_customer_query_hint(current_user_text),
            is_followup_turn=False,
        )

    # Check prior turns when the current message is a follow-up ("¿Lo has encontrado?").
    prior_obs = [obs for obs in all_obs if obs.msg_idx < current_user_idx]
    latest_prior_obs = prior_obs[-1] if prior_obs else None
    latest_obs_turn_user_idx = (
        latest_prior_obs.turn_user_idx if latest_prior_obs is not None else -1
    )

    unexecuted_prior_search = False
    unexecuted_query_hint = ""
    if current_user_idx > 0:
        scan_turn_user_idx = -1
        for idx in range(0, current_user_idx):
            msg = messages[idx]
            if not isinstance(msg, Mapping) or _is_synthetic_row(msg):
                continue
            role = msg.get("role")
            if role == "user" and msg.get("display_kind") not in {"personality_switch", "model_switch"}:
                scan_turn_user_idx = idx
            if scan_turn_user_idx <= latest_obs_turn_user_idx:
                continue
            text = (
                clean_user_utterance(msg.get("content"))
                if role == "user"
                else _flatten_content(msg.get("content")).strip()
            )
            if role == "user" and is_customer_search_request(text):
                unexecuted_prior_search = True
                hint = extract_customer_query_hint(text)
                if hint:
                    unexecuted_query_hint = hint
            elif (
                role == "assistant"
                and not msg.get("tool_calls")
                and is_unverified_search_progress_reply(text)
            ):
                unexecuted_prior_search = True
                hint = extract_customer_query_hint(text)
                if hint and not unexecuted_query_hint:
                    unexecuted_query_hint = hint

    followup = is_search_status_followup(current_user_text)
    if followup:
        if unexecuted_prior_search:
            return HydbaCrmTurnState(
                current_user_idx=current_user_idx,
                current_user_text=current_user_text,
                active_observation=None,
                turn_observations=[],
                all_observations=all_obs,
                has_unverified_pending_search=True,
                pending_query=unexecuted_query_hint,
                is_followup_turn=True,
            )
        if latest_prior_obs is not None:
            return HydbaCrmTurnState(
                current_user_idx=current_user_idx,
                current_user_text=current_user_text,
                active_observation=latest_prior_obs,
                turn_observations=[],
                all_observations=all_obs,
                has_unverified_pending_search=False,
                pending_query=latest_prior_obs.query,
                is_followup_turn=True,
            )

    return HydbaCrmTurnState(
        current_user_idx=current_user_idx,
        current_user_text=current_user_text,
        active_observation=None,
        turn_observations=[],
        all_observations=all_obs,
        has_unverified_pending_search=unexecuted_prior_search,
        pending_query=unexecuted_query_hint,
        is_followup_turn=followup,
    )


def _available_crm_invocation_mode(agent: Any) -> Optional[str]:
    """Return ``'direct:<tool_name>'`` or ``'bridge'`` when the agent can invoke ``search_customer``."""
    names: set[str] = set()
    valid = getattr(agent, "valid_tool_names", None)
    if isinstance(valid, (set, frozenset, list, tuple)):
        names.update(str(n) for n in valid if n)
    for td in getattr(agent, "tools", None) or ():
        if isinstance(td, Mapping):
            fn = td.get("function")
            if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
                names.add(fn["name"])
    if CANONICAL_SEARCH_CUSTOMER_NAME in names:
        return f"direct:{CANONICAL_SEARCH_CUSTOMER_NAME}"
    if LEGACY_SEARCH_CUSTOMER_NAME in names:
        return f"direct:{LEGACY_SEARCH_CUSTOMER_NAME}"
    if "tool_call" in names:
        return "bridge"
    return None


def _all_verified_session_codes(observations: Sequence[CrmSearchObservation]) -> set[str]:
    codes: set[str] = set()
    for obs in observations:
        if obs.customer and isinstance(obs.customer.get("card_code"), str):
            code = obs.customer["card_code"].strip().upper()
            if code:
                codes.add(code)
        for cand in obs.candidates:
            if isinstance(cand.get("card_code"), str):
                code = cand["card_code"].strip().upper()
                if code:
                    codes.add(code)
    return codes


def build_hydba_crm_stop_nudge(
    agent: Any,
    *,
    final_response: Any,
    messages: Sequence[Mapping[str, Any]],
) -> Optional[str]:
    """Return an in-turn continuation nudge if a HYDBA ONE turn stopped on unverified CRM progress or hallucination."""
    if not is_hydba_one_agent(agent) or not isinstance(final_response, str):
        return None
    attempts = int(getattr(agent, _GUARD_NUDGE_COUNTER_ATTR, 0) or 0)
    if attempts >= _MAX_GUARD_NUDGES_PER_TURN:
        return None
    mode = _available_crm_invocation_mode(agent)
    if mode is None:
        return None

    text = final_response.strip()
    if not text:
        return None

    state = resolve_hydba_crm_turn_state(messages)
    if state.active_observation is not None:
        # A structured MCP result already exists; deterministic post-processing handles grounding.
        return None

    mentioned_codes = extract_mentioned_sap_codes(text)
    verified_codes = _all_verified_session_codes(state.all_observations)
    has_unverified_code = any(code not in verified_codes for code in mentioned_codes)
    progress_only = is_unverified_search_progress_reply(text)
    unverified_found_claim = state.has_unverified_pending_search and bool(
        _CLAIMS_CUSTOMER_FOUND_RE.search(text)
    )

    if not (progress_only or has_unverified_code or unverified_found_claim):
        return None

    query_example = state.pending_query or "nombre del cliente"
    query_json = json.dumps(query_example, ensure_ascii=False)
    if mode.startswith("direct:"):
        tool_name = mode.split(":", 1)[1]
        call_instruction = (
            f"Invoca AHORA la herramienta `{tool_name}` con `{{\"query\": {query_json}}}`."
        )
    else:
        call_instruction = (
            f"Invoca AHORA `tool_call` con "
            f"`{{\"calls\": [{{\"name\": \"{CANONICAL_SEARCH_CUSTOMER_NAME}\", "
            f"\"arguments\": {{\"query\": {query_json}}}}}]}}`."
        )

    return (
        "[VERIFICACIÓN CRM OBLIGATORIA] No existe un resultado verificado de `search_customer` "
        "para esta búsqueda. Una frase de progreso como «Estoy buscando…» no acredita una "
        "consulta completada y está estrictamente prohibido inventar o suponer códigos SAP. "
        f"{call_instruction} Responde después únicamente con los datos exactos devueltos por MCP."
    )


def _customer_identity_key(obs: CrmSearchObservation) -> tuple[Any, str, str]:
    customer = obs.customer or {}
    cid = customer.get("customer_id") if customer.get("customer_id") is not None else customer.get("id")
    raw_code = customer.get("card_code")
    code = str(raw_code).strip().upper() if isinstance(raw_code, str) and raw_code.strip() else ""
    name = str(customer.get("name") or obs.query or "").strip().lower()
    return (cid, code, name)


def _dedupe_resolved_observations(
    observations: Sequence[CrmSearchObservation],
) -> list[CrmSearchObservation]:
    """Return unique resolved customer observations in order of first appearance, keeping latest data."""
    latest_by_key: dict[tuple[Any, str, str], CrmSearchObservation] = {}
    ordered_keys: list[tuple[Any, str, str]] = []
    for obs in observations:
        if not (obs.status == "found" and obs.resolved and obs.customer):
            continue
        key = _customer_identity_key(obs)
        if key not in latest_by_key:
            ordered_keys.append(key)
        latest_by_key[key] = obs
    return [latest_by_key[key] for key in ordered_keys]


def _turn_has_non_search_crm_tool(
    messages: Sequence[Mapping[str, Any]],
    current_user_idx: int,
) -> bool:
    """True when a non-search CRM mutation tool (e.g. ``create_visit``) ran in the active turn."""
    if current_user_idx < 0:
        return False
    for idx in range(current_user_idx + 1, len(messages or ())):
        msg = messages[idx]
        if not isinstance(msg, Mapping) or _is_synthetic_row(msg):
            continue
        role = msg.get("role")
        if role == "tool" and str(msg.get("name") or "").strip() in _NON_SEARCH_CRM_TOOL_NAMES:
            return True
        if role == "assistant":
            for tc in msg.get("tool_calls") or ():
                fn = getattr(tc, "function", None)
                if fn is None and isinstance(tc, Mapping):
                    fn = tc.get("function")
                name = getattr(fn, "name", None) if fn is not None else None
                if name is None and isinstance(fn, Mapping):
                    name = fn.get("name")
                if isinstance(name, str) and name in _NON_SEARCH_CRM_TOOL_NAMES:
                    return True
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
                        if isinstance(calls, list) and any(
                            isinstance(item, Mapping) and item.get("name") in _NON_SEARCH_CRM_TOOL_NAMES
                            for item in calls
                        ):
                            return True
                        if parsed.get("name") in _NON_SEARCH_CRM_TOOL_NAMES:
                            return True
    return False


def _distinctive_customer_tokens(obs: CrmSearchObservation) -> set[str]:
    customer = obs.customer or {}
    raw_name = str(customer.get("name") or obs.query or "").strip().lower()
    tokens = {
        tok
        for tok in re.findall(r"[a-z0-9áéíóúüñ]{3,}", raw_name)
        if tok not in _GENERIC_COMPANY_TOKENS
    }
    return tokens


def _has_crossed_customer_code_association(
    text: str,
    resolved_observations: Sequence[CrmSearchObservation],
) -> list[CrmSearchObservation]:
    """Return the involved verified observations when *text* pairs one verified customer's name
    with another verified customer's ``card_code``; otherwise empty list."""
    deduped = _dedupe_resolved_observations(resolved_observations)
    if len(deduped) < 2:
        return []

    code_to_obs: dict[str, CrmSearchObservation] = {}
    tokens_by_code: dict[str, set[str]] = {}
    for obs in deduped:
        raw_code = (obs.customer or {}).get("card_code")
        if isinstance(raw_code, str) and raw_code.strip():
            code = raw_code.strip().upper()
            code_to_obs[code] = obs
            tokens_by_code[code] = _distinctive_customer_tokens(obs)

    if len(code_to_obs) < 2:
        return []

    clauses = [
        part.strip()
        for part in re.split(
            r"[;\n]+|(?<!\b[A-Za-z])\.(?:\s+|$)|\s+y\s+"
            r"|,\s+(?:mientras\s+que|pero|en\s+cambio|sin\s+embargo)\b"
            r"|,\s+(?=(?:(?:el|la|los|las)\s+)?(?:c[oó]digo\s+sap\s+)?(?:C|CL|CLI)\d{3,10}\b)",
            text,
            flags=re.IGNORECASE,
        )
        if part.strip()
    ]
    for clause in clauses:
        clause_codes = [c for c in extract_mentioned_sap_codes(clause) if c in code_to_obs]
        if not clause_codes:
            continue
        clause_tokens = set(re.findall(r"[a-z0-9áéíóúüñ]{3,}", clause.lower()))
        for code in clause_codes:
            own_tokens = tokens_by_code.get(code, set())
            matched_own = bool(own_tokens and (clause_tokens & own_tokens))
            matched_others = [
                other_obs
                for other_code, other_obs in code_to_obs.items()
                if other_code != code
                and tokens_by_code.get(other_code)
                and (clause_tokens & tokens_by_code[other_code])
            ]
            if matched_others and not matched_own:
                return deduped
            if matched_others and matched_own:
                # Both names appear in the same clause; check nearest name token before (or after) the code.
                code_match = re.search(rf"\b{re.escape(code)}\b", clause, re.IGNORECASE)
                if code_match:
                    prefix = clause[: code_match.start()].lower()
                    own_pos = max(
                        (m.end() for tok in own_tokens for m in re.finditer(rf"\b{re.escape(tok)}\b", prefix)),
                        default=-1,
                    )
                    other_pos = max(
                        (
                            m.end()
                            for other_code in code_to_obs
                            if other_code != code
                            for tok in tokens_by_code.get(other_code, set())
                            for m in re.finditer(rf"\b{re.escape(tok)}\b", prefix)
                        ),
                        default=-1,
                    )
                    if other_pos > own_pos:
                        return deduped
                    if own_pos == -1 and other_pos == -1:
                        suffix = clause[code_match.end() :].lower()
                        own_first = min(
                            (m.start() for tok in own_tokens for m in re.finditer(rf"\b{re.escape(tok)}\b", suffix)),
                            default=len(suffix) + 1,
                        )
                        other_first = min(
                            (
                                m.start()
                                for other_code in code_to_obs
                                if other_code != code
                                for tok in tokens_by_code.get(other_code, set())
                                for m in re.finditer(rf"\b{re.escape(tok)}\b", suffix)
                            ),
                            default=len(suffix) + 1,
                        )
                        if other_first < own_first:
                            return deduped
    return []


def _format_customer_record_clause(obs: CrmSearchObservation) -> str:
    """Format one verified customer strictly from its structured ``customer`` dict."""
    customer = obs.customer or {}
    name = str(customer.get("name") or obs.query or "el cliente").strip()
    cid = customer.get("customer_id") if customer.get("customer_id") is not None else customer.get("id")
    raw_code = customer.get("card_code")
    card_code = str(raw_code).strip() if isinstance(raw_code, str) and raw_code.strip() else None

    if card_code:
        details = f"ID {cid}, código SAP {card_code}" if cid is not None else f"código SAP {card_code}"
        return f"{name} ({details})"
    if cid is not None:
        return f"{name} (ID {cid}, sin código SAP asignado)"
    return f"{name} (sin código SAP asignado)"


def _format_resolved_customer_summary(obs: CrmSearchObservation, *, affirmative_prefix: bool = False) -> str:
    customer = obs.customer or {}
    name = str(customer.get("name") or obs.query or "el cliente").strip()
    cid = customer.get("customer_id") if customer.get("customer_id") is not None else customer.get("id")
    raw_code = customer.get("card_code")
    card_code = str(raw_code).strip() if isinstance(raw_code, str) and raw_code.strip() else None
    prefix = "Sí, he encontrado" if affirmative_prefix else "He encontrado"

    if card_code:
        details = f"ID {cid}, código SAP {card_code}" if cid is not None else f"código SAP {card_code}"
        return f"{prefix} el cliente {name} en el CRM ({details})."

    id_part = f" (ID {cid})" if cid is not None else ""
    return f"{prefix} la ficha de {name} en el CRM{id_part}, pero actualmente no tiene código SAP asignado."


def _format_resolved_customers_summary(
    observations: Sequence[CrmSearchObservation],
    *,
    affirmative_prefix: bool = False,
) -> str:
    deduped = _dedupe_resolved_observations(observations)
    if len(deduped) == 1:
        return _format_resolved_customer_summary(deduped[0], affirmative_prefix=affirmative_prefix)
    prefix = "Sí, he encontrado" if affirmative_prefix else "He encontrado"
    entries = "; ".join(_format_customer_record_clause(obs) for obs in deduped)
    return f"{prefix} las siguientes fichas en el CRM: {entries}."


def _format_pending_confirmation_prompt(obs: CrmSearchObservation) -> str:
    candidates = obs.candidates
    query_label = f" para «{obs.query}»" if obs.query else ""
    if len(candidates) == 1:
        cand = candidates[0]
        cname = str(cand.get("name") or "el cliente candidato").strip()
        raw_code = cand.get("card_code")
        ccode = str(raw_code).strip() if isinstance(raw_code, str) and raw_code.strip() else ""
        code_part = f" (código SAP {ccode})" if ccode else ""
        return f"No he encontrado una coincidencia exacta{query_label}. ¿Te refieres a {cname}{code_part}?"

    formatted: list[str] = []
    for cand in candidates[:5]:
        cname = str(cand.get("name") or "").strip()
        if not cname:
            continue
        raw_code = cand.get("card_code")
        ccode = str(raw_code).strip() if isinstance(raw_code, str) and raw_code.strip() else ""
        formatted.append(f"{cname} (código SAP {ccode})" if ccode else cname)
    joined = "; ".join(formatted)
    return (
        f"He encontrado varias fichas candidatas en el CRM{query_label}: {joined}. "
        "¿Puedes confirmar a cuál de ellas te refieres?"
    )


def _asks_about_candidate(text: str, customer: Mapping[str, Any]) -> bool:
    name = str(customer.get("name") or "").strip()
    card_code = customer.get("card_code")
    code = ""
    if isinstance(card_code, str) and card_code.strip():
        code = rf"(?:\s*\((?:código SAP\s+)?{re.escape(card_code.strip())}\))?"
    question = text.replace("**", "").strip()
    return bool(name and re.search(rf"\bTe refieres a {re.escape(name)}{code}\?$", question, re.I))


def confirmed_hydba_customer_reply(
    agent: Any, messages: Sequence[Mapping[str, Any]],
) -> Optional[str]:
    """Answer a standalone yes to the preceding CRM candidate question."""
    if not is_hydba_one_agent(agent):
        return None

    turns = [
        (idx, msg) for idx, msg in enumerate(messages)
        if not _is_synthetic_row(msg)
        and msg.get("role") in {"user", "assistant"}
        and not msg.get("tool_calls")
        and msg.get("display_kind") not in {"personality_switch", "model_switch"}
    ]
    if turns and turns[-1][1].get("role") == "assistant":
        turns.pop()  # The response guard can also run after the reply was appended.
    if len(turns) < 3:
        return None
    (prior_user_idx, prior_user), (prompt_idx, prompt), (_, user) = turns[-3:]
    if (
        prior_user.get("role") != "user"
        or prompt.get("role") != "assistant"
        or user.get("role") != "user"
        or not re.fullmatch(r"[¡!]?s[ií][.!…]*", clean_user_utterance(user.get("content")), re.I)
    ):
        return None

    observations = extract_search_customer_observations(messages[:prompt_idx])
    if not observations:
        return None
    obs = observations[-1]
    if (
        obs.turn_user_idx != prior_user_idx
        or obs.status != "multiple_matches"
        or obs.resolved
        or len(obs.candidates) != 1
    ):
        return None

    customer = obs.candidates[0]
    if not _asks_about_candidate(_flatten_content(prompt.get("content")), customer):
        return None

    return _format_resolved_customer_summary(replace(obs, customer=customer))


def _format_error_status(obs: CrmSearchObservation) -> str:
    query_label = f" para «{obs.query}»" if obs.query else ""
    if obs.error_code in {"PERMISSION_DENIED", "CUSTOMER_OUTSIDE_PORTFOLIO"}:
        return (
            f"No tienes permisos para acceder a esa ficha{query_label} "
            "o el cliente queda fuera de tu cartera comercial."
        )
    if obs.error_code == "AUTHENTICATION_FAILED":
        return "No se ha podido verificar la autenticación delegada para consultar el CRM."
    return (
        f"No se ha podido completar la consulta en el CRM{query_label} debido a un error del servicio. "
        "No puedo confirmar la ficha ni el código SAP."
    )


def enforce_hydba_crm_response_integrity(
    agent: Any,
    final_response: Any,
    *,
    messages: Sequence[Mapping[str, Any]],
) -> Any:
    """Deterministically ground SAP ``card_code`` values and search status against structured MCP results."""
    if not is_hydba_one_agent(agent) or not isinstance(final_response, str):
        return final_response
    text = final_response.strip()
    if not text:
        return final_response

    confirmed_reply = confirmed_hydba_customer_reply(agent, messages)
    if confirmed_reply is not None:
        return confirmed_reply

    state = resolve_hydba_crm_turn_state(messages)
    obs = state.active_observation
    mentioned_codes = extract_mentioned_sap_codes(text)

    if obs is not None:
        # 1. Resolved CRM2 customer record(s) from this search turn or a follow-up ("¿Lo has encontrado?")
        if obs.status == "found" and obs.resolved and obs.customer:
            if state.turn_observations:
                resolved_group = _dedupe_resolved_observations(state.turn_observations)
            else:
                # Follow-up turn: collect all resolved records from the corresponding search turn.
                resolved_group = _dedupe_resolved_observations(
                    [o for o in state.all_observations if o.turn_user_idx == obs.turn_user_idx]
                )
            if not resolved_group:
                resolved_group = [obs]

            if not _turn_has_non_search_crm_tool(messages, state.current_user_idx):
                return _format_resolved_customers_summary(
                    resolved_group,
                    affirmative_prefix=state.is_followup_turn,
                )

            # A non-search CRM mutation (e.g. create_visit) also ran in this turn: preserve the
            # visit response while still blocking hallucinated or crossed SAP codes.
            raw_code = obs.customer.get("card_code")
            exact_card_code = (
                str(raw_code).strip()
                if isinstance(raw_code, str) and raw_code.strip()
                else None
            )
            if _has_crossed_customer_code_association(text, state.all_observations):
                return _format_resolved_customers_summary(
                    resolved_group,
                    affirmative_prefix=state.is_followup_turn,
                )
            if exact_card_code is not None:
                allowed_turn_codes = {
                    str(o.customer.get("card_code")).strip().upper()
                    for o in resolved_group
                    if o.customer
                    and isinstance(o.customer.get("card_code"), str)
                    and o.customer["card_code"].strip()
                }
                allowed_turn_codes.add(exact_card_code.upper())
                if any(code not in allowed_turn_codes for code in mentioned_codes):
                    return _replace_sap_codes(final_response, exact_card_code, allowed_turn_codes)
                return final_response
            claims_positive_sap = (
                bool(re.search(r"(?i)\bc[oó]digo\s+sap\b", text))
                and not bool(_NEGATED_SAP_CODE_RE.search(text))
            )
            if mentioned_codes or claims_positive_sap:
                return _format_resolved_customer_summary(obs, affirmative_prefix=state.is_followup_turn)
            return final_response

        # 2. Ambiguous matches or B/V phonetic fallback pending confirmation (resolved=False)
        if not obs.resolved and obs.candidates:
            allowed_candidate_codes = {
                str(c.get("card_code")).strip().upper()
                for c in obs.candidates
                if isinstance(c.get("card_code"), str) and c["card_code"].strip()
            }
            has_invalid_code = any(code not in allowed_candidate_codes for code in mentioned_codes)
            asks_confirmation = bool(_CONFIRMATION_PROMPT_RE.search(text)) and not bool(
                _PREMATURE_RESOLUTION_RE.search(text)
            )
            if len(obs.candidates) == 1:
                asks_confirmation = asks_confirmation and _asks_about_candidate(text, obs.candidates[0])
            if has_invalid_code or not asks_confirmation or is_unverified_search_progress_reply(text):
                return _format_pending_confirmation_prompt(obs)
            return final_response

        # 3. Verified not_found
        if obs.status == "not_found":
            if (
                mentioned_codes
                or _CLAIMS_CUSTOMER_FOUND_RE.search(text)
                or is_unverified_search_progress_reply(text)
            ):
                query_label = f" para «{obs.query}»" if obs.query else ""
                return f"No he encontrado ningún cliente en el CRM{query_label}."
            return final_response

        # 4. Tool/upstream/authorization error
        if obs.status == "error":
            if (
                mentioned_codes
                or _CLAIMS_CUSTOMER_FOUND_RE.search(text)
                or is_unverified_search_progress_reply(text)
            ):
                return _format_error_status(obs)
            return final_response

    # 5. No verified search_customer observation linked to this turn
    verified_session_codes = _all_verified_session_codes(state.all_observations)
    unverified_codes = [code for code in mentioned_codes if code not in verified_session_codes]
    unverified_claim = state.has_unverified_pending_search and bool(
        _CLAIMS_CUSTOMER_FOUND_RE.search(text)
    )
    progress_stall = is_unverified_search_progress_reply(text) and (
        state.has_unverified_pending_search or is_customer_search_request(state.current_user_text)
    )

    if unverified_codes or unverified_claim or progress_stall:
        query_label = f" para «{state.pending_query}»" if state.pending_query else ""
        return (
            f"Todavía no dispongo de un resultado verificado del CRM{query_label}. "
            "No puedo confirmar la ficha del cliente ni su código SAP sin completar la consulta."
        )

    # Even on a recap turn with no fresh search, never let the model cross two verified session codes.
    crossed_obs = _has_crossed_customer_code_association(text, state.all_observations)
    if crossed_obs:
        return _format_resolved_customers_summary(crossed_obs, affirmative_prefix=False)

    return final_response


def should_buffer_hydba_crm_stream(
    agent: Any,
    prompt: Any,
    history: Sequence[Mapping[str, Any]],
) -> bool:
    """True when streaming deltas on a HYDBA ONE turn should be buffered until CRM verification settles.

    Holding ``message.delta`` on CRM-related HYDBA ONE turns ensures voice TTS and chat never
    speak or render an interim 'Buscando…' stall or an unverified/crossed SAP code before
    ``enforce_hydba_crm_response_integrity`` validates ``message.complete``.
    """
    if not is_hydba_one_agent(agent):
        return False
    clean_prompt = clean_user_utterance(prompt)
    if is_customer_search_request(clean_prompt) or is_search_status_followup(clean_prompt):
        return True
    if re.search(r"(?i)\b(?:crm|c[oó]digos?(?:\s+sap)?|card_code|clientes?|fichas?|visitas?)\b", clean_prompt):
        return True
    # Also buffer if the immediately preceding assistant turn was an unverified search progress reply
    # or a recent search_customer tool call ran, or if the prompt references a previously verified customer.
    for msg in reversed(list(history or ())[-4:]):
        if not isinstance(msg, Mapping) or _is_synthetic_row(msg):
            continue
        role = msg.get("role")
        if role == "assistant":
            text = _flatten_content(msg.get("content")).strip()
            if is_unverified_search_progress_reply(text):
                return True
        if role == "tool" and str(msg.get("name") or "") in SEARCH_CUSTOMER_TOOL_NAMES:
            return True
    prompt_tokens = set(re.findall(r"[a-z0-9áéíóúüñ]{3,}", clean_prompt.lower()))
    if prompt_tokens:
        for obs in extract_search_customer_observations(history):
            if obs.resolved and obs.customer and (prompt_tokens & _distinctive_customer_tokens(obs)):
                return True
    return False
