"""Automated multi-user isolation tests for HYDBA ONE employees on the Hermes TUI/WebSocket gateway.

Verifies Condition 1 & Phase C/D requirements:
  * session.create associates the session with hydba-one:{sub}, rejects anonymous external WS,
    and rejects branching (parent_session_id) from another employee's session.
  * prompt.submit verifies session ownership and prevents cross-user submission.
  * session.resume enforces ownership across stored sessions (by id and title), live unpersisted
    sessions, live warm sessions, and rejects anonymous external WS.
  * session.list (general and by title) and session.most_recent return ONLY the caller's own sessions.
  * session.history, session.close, session.delete, session.workspace.move, session.set_hidden,
    session.active_list, session.events.since, and approval.respond (including request_id and
    stored_session_id fallback) enforce strict per-employee isolation.
  * session.reclaimed global broadcasts only reach transports belonging to the session's owner.
  * Streaming events (message.delta, message.complete) are strictly isolated between employees.
"""
from __future__ import annotations

import threading
import types

import pytest

from hermes_state import SessionDB
from tui_gateway import event_replay, server
from tui_gateway.transport import bind_transport, reset_transport
from tui_gateway.ws import WSTransport


class _HydbaEmployeeTransport(WSTransport):
    """External WebSocket transport authenticated via a HYDBA ONE single-use ticket."""

    def __init__(self, sub: str):
        self.auth_identity = {"provider": "hydba-one", "user_id": sub}
        self.internal = False
        self._closed = False
        self.frames: list[dict] = []

    def write(self, frame: dict) -> bool:
        if self._closed:
            return False
        self.frames.append(frame)
        return True


class _AnonExternalWSTransport(WSTransport):
    """Unauthenticated external WebSocket transport."""

    def __init__(self):
        self.auth_identity = None
        self.internal = False
        self._closed = False
        self.frames: list[dict] = []

    def write(self, frame: dict) -> bool:
        if self._closed:
            return False
        self.frames.append(frame)
        return True


def _call_as(transport, method: str, params: dict, req_id: str = "1") -> dict:
    token = bind_transport(transport)
    try:
        resp = server.handle_request({"id": req_id, "method": method, "params": params})
        assert resp is not None
        return resp
    finally:
        reset_transport(token)


@pytest.fixture
def isolated_gateway_env(monkeypatch, tmp_path):
    db = SessionDB(db_path=tmp_path / "state.db")
    monkeypatch.setattr(server, "_get_db", lambda: db)
    monkeypatch.setattr(server, "_resolve_model", lambda: "test-model")
    monkeypatch.setattr(server, "_start_agent_build", lambda *a, **k: None)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda *a, **k: None)
    monkeypatch.setattr(server, "_schedule_session_cap_enforcement", lambda *a, **k: None)

    prev_sessions = dict(server._sessions)
    prev_transports = set(server._live_transports)
    server._sessions.clear()
    server._live_transports.clear()
    event_replay.reset_replay_state()

    yield db, tmp_path

    server._sessions.clear()
    server._sessions.update(prev_sessions)
    server._live_transports.clear()
    server._live_transports.update(prev_transports)
    event_replay.reset_replay_state()
    db.close()


# ---------------------------------------------------------------------------
# 1. session.create & parent_session_id ownership
# ---------------------------------------------------------------------------

def test_session_create_binds_hydba_one_identity_and_blocks_foreign_parent_or_anon(
    isolated_gateway_env,
):
    db, tmp_path = isolated_gateway_env
    alice = _HydbaEmployeeTransport("sub-emp-alice")
    bob = _HydbaEmployeeTransport("sub-emp-bob")
    anon = _AnonExternalWSTransport()

    # 1. Anonymous external WS cannot create a session
    resp_anon = _call_as(anon, "session.create", {"cwd": str(tmp_path)})
    assert resp_anon["error"]["code"] == 4030
    assert "session access denied" in resp_anon["error"]["message"]

    # 1b. Client-supplied user_id in session.create params is rejected by strict schema validation
    resp_spoof = _call_as(
        alice,
        "session.create",
        {"cwd": str(tmp_path), "user_id": "hydba-one:spoofed"},
    )
    assert resp_spoof["error"]["code"] == 4000

    # 2. Alice creates a session -> bound to hydba-one:sub-emp-alice
    resp_alice = _call_as(
        alice,
        "session.create",
        {"cwd": str(tmp_path)},
    )
    assert "result" in resp_alice, resp_alice
    alice_sid = resp_alice["result"]["session_id"]
    alice_key = resp_alice["result"]["stored_session_id"]
    alice_record = server._sessions[alice_sid]
    assert alice_record["auth_user_id"] == "hydba-one:sub-emp-alice"

    # Persist row as first prompt does
    assert server._ensure_session_db_row(alice_record) is True
    assert db.get_session(alice_key)["user_id"] == "hydba-one:sub-emp-alice"

    # 3. Bob cannot branch from Alice's live or persisted session via parent_session_id
    resp_bob_branch = _call_as(
        bob,
        "session.create",
        {
            "cwd": str(tmp_path),
            "parent_session_id": alice_key,
            "messages": [{"role": "user", "content": "steal branch"}],
        },
    )
    assert resp_bob_branch["error"]["code"] == 4030

    # 4. Alice CAN branch from her own session
    resp_alice_branch = _call_as(
        alice,
        "session.create",
        {
            "cwd": str(tmp_path),
            "parent_session_id": alice_key,
            "messages": [{"role": "user", "content": "legit branch"}],
        },
    )
    assert "result" in resp_alice_branch, resp_alice_branch


# ---------------------------------------------------------------------------
# 2. session.list (general & by title) and session.most_recent isolation
# ---------------------------------------------------------------------------

def test_session_list_and_most_recent_strictly_isolated_per_employee(isolated_gateway_env):
    db, _tmp_path = isolated_gateway_env
    alice = _HydbaEmployeeTransport("sub-emp-alice")
    bob = _HydbaEmployeeTransport("sub-emp-bob")
    anon = _AnonExternalWSTransport()

    # Seed persisted sessions for Alice, Bob, and an unowned local CLI session
    db.create_session("sess-alice-1", source="tui", user_id="hydba-one:sub-emp-alice")
    db.set_session_title("sess-alice-1", "Alice Chat")
    db.append_message("sess-alice-1", "user", "Hello from Alice")
    db.create_session("sess-bob-1", source="tui", user_id="hydba-one:sub-emp-bob")
    db.set_session_title("sess-bob-1", "Bob Chat")
    db.append_message("sess-bob-1", "user", "Hello from Bob")
    db.create_session("sess-local-unowned", source="cli", user_id=None)
    db.set_session_title("sess-local-unowned", "Local CLI")
    db.append_message("sess-local-unowned", "user", "Local message")

    # 1. Alice sees ONLY sess-alice-1
    alice_list = _call_as(alice, "session.list", {})
    assert [s["id"] for s in alice_list["result"]["sessions"]] == ["sess-alice-1"]

    alice_recent = _call_as(alice, "session.most_recent", {})
    assert alice_recent["result"]["session_id"] == "sess-alice-1"

    # Alice title lookup for Bob's title returns empty
    alice_title_bob = _call_as(alice, "session.list", {"title": "Bob Chat"})
    assert alice_title_bob["result"]["sessions"] == []

    # Alice title lookup for her own title succeeds
    alice_title_own = _call_as(alice, "session.list", {"title": "Alice Chat"})
    assert [s["id"] for s in alice_title_own["result"]["sessions"]] == ["sess-alice-1"]

    # 2. Bob sees ONLY sess-bob-1
    bob_list = _call_as(bob, "session.list", {})
    assert [s["id"] for s in bob_list["result"]["sessions"]] == ["sess-bob-1"]

    bob_recent = _call_as(bob, "session.most_recent", {})
    assert bob_recent["result"]["session_id"] == "sess-bob-1"

    # 3. Anonymous WS sees no sessions
    anon_list = _call_as(anon, "session.list", {})
    assert anon_list["result"]["sessions"] == []
    anon_recent = _call_as(anon, "session.most_recent", {})
    assert anon_recent["result"]["session_id"] is None


# ---------------------------------------------------------------------------
# 3. session.resume isolation (stored ID, title, live unpersisted, warm live)
# ---------------------------------------------------------------------------

def test_session_resume_blocks_cross_user_and_anon_across_all_paths(isolated_gateway_env):
    db, tmp_path = isolated_gateway_env
    alice = _HydbaEmployeeTransport("sub-emp-alice")
    bob = _HydbaEmployeeTransport("sub-emp-bob")
    anon = _AnonExternalWSTransport()

    db.create_session("sess-alice-stored", source="tui", user_id="hydba-one:sub-emp-alice")
    db.set_session_title("sess-alice-stored", "Alice Stored")
    db.append_message("sess-alice-stored", "user", "Alice secret transcript")

    db.create_session("sess-unowned-stored", source="tui", user_id=None)
    db.set_session_title("sess-unowned-stored", "Unowned Stored")
    db.append_message("sess-unowned-stored", "user", "Unowned transcript")

    # 1. Anonymous WS denied on session.resume
    assert _call_as(anon, "session.resume", {"session_id": "sess-alice-stored"})["error"]["code"] == 4030

    # 2. Bob denied when resuming Alice's stored session by ID or by title
    assert _call_as(bob, "session.resume", {"session_id": "sess-alice-stored"})["error"]["code"] == 4030
    assert _call_as(bob, "session.resume", {"session_id": "Alice Stored"})["error"]["code"] == 4030

    # 3. Alice and Bob both denied when attempting to resume an unowned session
    assert _call_as(alice, "session.resume", {"session_id": "sess-unowned-stored"})["error"]["code"] == 4030
    assert _call_as(bob, "session.resume", {"session_id": "sess-unowned-stored"})["error"]["code"] == 4030

    # 4. Live unpersisted session created by Alice: Bob cannot resume it by stored_session_id or pending_title
    create_resp = _call_as(
        alice,
        "session.create",
        {"cwd": str(tmp_path)},
    )
    draft_sid = create_resp["result"]["session_id"]
    draft_key = create_resp["result"]["stored_session_id"]
    server._sessions[draft_sid]["pending_title"] = "Alice Draft"

    assert _call_as(bob, "session.resume", {"session_id": draft_key})["error"]["code"] == 4030
    assert _call_as(bob, "session.resume", {"session_id": "Alice Draft"})["error"]["code"] == 4030
    assert not server._session_transport_contains(server._sessions[draft_sid], bob)

    # 5. Alice can resume her own stored session (and warm-reattach it)
    alice_resumed = _call_as(alice, "session.resume", {"session_id": "sess-alice-stored"})
    assert "result" in alice_resumed, alice_resumed
    resumed_sid = alice_resumed["result"]["session_id"]
    assert server._sessions[resumed_sid]["auth_user_id"] == "hydba-one:sub-emp-alice"

    # While Alice's resumed session is live in memory, Bob still cannot warm-resume it
    assert _call_as(bob, "session.resume", {"session_id": "sess-alice-stored"})["error"]["code"] == 4030


# ---------------------------------------------------------------------------
# 4. prompt.submit, session.history, close, delete, move, active_list, events.since
# ---------------------------------------------------------------------------

def test_cross_user_access_denied_on_prompt_and_session_operations(isolated_gateway_env):
    db, tmp_path = isolated_gateway_env
    alice = _HydbaEmployeeTransport("sub-emp-alice")
    bob = _HydbaEmployeeTransport("sub-emp-bob")

    create_resp = _call_as(alice, "session.create", {"cwd": str(tmp_path)})
    alice_sid = create_resp["result"]["session_id"]
    alice_key = create_resp["result"]["stored_session_id"]
    alice_session = server._sessions[alice_sid]
    assert server._ensure_session_db_row(alice_session) is True

    # Bob is denied with 4030 on every session-scoped and stored-key RPC targeting Alice's session
    for rpc_method, rpc_params in [
        ("prompt.submit", {"session_id": alice_sid, "text": "inject message"}),
        ("session.history", {"session_id": alice_sid}),
        ("session.close", {"session_id": alice_sid}),
        ("session.interrupt", {"session_id": alice_sid}),
        ("session.set_hidden", {"session_id": alice_sid, "hidden": True}),
        ("session.workspace.move", {"session_key": alice_key, "cwd": str(tmp_path)}),
        ("session.events.since", {"session_id": alice_sid, "last_seen": 0}),
    ]:
        resp = _call_as(bob, rpc_method, rpc_params)
        assert resp.get("error", {}).get("code") == 4030, f"{rpc_method} did not return 4030: {resp}"

    # session.active_list for Bob must not include Alice's live session
    bob_active = _call_as(bob, "session.active_list", {})
    assert bob_active["result"]["sessions"] == []

    alice_active = _call_as(alice, "session.active_list", {})
    assert [s["id"] for s in alice_active["result"]["sessions"]] == [alice_sid]

    # Close Alice's live session so session.delete can test persisted deletion authorization
    close_resp = _call_as(alice, "session.close", {"session_id": alice_sid})
    assert close_resp["result"]["closed"] is True

    bob_del = _call_as(bob, "session.delete", {"session_id": alice_key})
    assert bob_del["error"]["code"] == 4030
    assert db.get_session(alice_key) is not None


# ---------------------------------------------------------------------------
# 5. approval.respond fallback isolation
# ---------------------------------------------------------------------------

def test_approval_respond_blocks_cross_user_on_direct_and_fallback_paths(
    isolated_gateway_env, monkeypatch
):
    _db, tmp_path = isolated_gateway_env
    alice = _HydbaEmployeeTransport("sub-emp-alice")
    bob = _HydbaEmployeeTransport("sub-emp-bob")

    create_resp = _call_as(alice, "session.create", {"cwd": str(tmp_path)})
    alice_sid = create_resp["result"]["session_id"]
    alice_key = create_resp["result"]["stored_session_id"]

    resolved_calls = []
    import tools.approval as approval_mod

    monkeypatch.setattr(
        approval_mod,
        "list_gateway_approvals",
        lambda key: [{"request_id": "req-approve-alice-1"}] if key == alice_key else [],
    )
    monkeypatch.setattr(
        approval_mod,
        "resolve_gateway_approval",
        lambda key, choice, **kw: resolved_calls.append((key, choice, kw)) or 1,
    )

    # 1. Direct live sid: Bob denied with 4030
    r1 = _call_as(
        bob,
        "approval.respond",
        {"session_id": alice_sid, "choice": "once", "request_id": "req-approve-alice-1"},
    )
    assert r1["error"]["code"] == 4030
    assert not resolved_calls

    # 2. Stale sid + request_id fallback: Bob STILL denied with 4030
    r2 = _call_as(
        bob,
        "approval.respond",
        {"session_id": "stale-sid", "choice": "once", "request_id": "req-approve-alice-1"},
    )
    assert r2["error"]["code"] == 4030
    assert not resolved_calls

    # 3. Stale sid + stored_session_id fallback: Bob STILL denied with 4030
    r3 = _call_as(
        bob,
        "approval.respond",
        {"session_id": alice_key, "choice": "once"},
    )
    assert r3["error"]["code"] == 4030
    assert not resolved_calls

    # 4. Alice CAN resolve her own approval via fallback
    r4 = _call_as(
        alice,
        "approval.respond",
        {"session_id": "stale-sid", "choice": "once", "request_id": "req-approve-alice-1"},
    )
    assert r4["result"]["resolved"] == 1
    assert len(resolved_calls) == 1


# ---------------------------------------------------------------------------
# 6. Event streaming & session.reclaimed isolation between employees
# ---------------------------------------------------------------------------

def test_streaming_events_and_session_reclaimed_isolated_between_employees(isolated_gateway_env):
    _db, tmp_path = isolated_gateway_env
    alice = _HydbaEmployeeTransport("sub-emp-alice")
    bob = _HydbaEmployeeTransport("sub-emp-bob")
    anon = _AnonExternalWSTransport()

    server.register_live_transport(alice)
    server.register_live_transport(bob)
    server.register_live_transport(anon)

    alice_sid = _call_as(alice, "session.create", {"cwd": str(tmp_path)})["result"]["session_id"]
    bob_sid = _call_as(bob, "session.create", {"cwd": str(tmp_path)})["result"]["session_id"]

    alice.frames.clear()
    bob.frames.clear()
    anon.frames.clear()

    # 1. Emit streaming delta on Alice's session -> only Alice receives it
    server._emit("message.delta", alice_sid, {"text": "Confidential response for Alice"})
    assert len(alice.frames) == 1
    assert alice.frames[0]["params"]["session_id"] == alice_sid
    assert bob.frames == []
    assert anon.frames == []

    # 2. Emit streaming delta on Bob's session -> only Bob receives it
    server._emit("message.delta", bob_sid, {"text": "Confidential response for Bob"})
    assert len(bob.frames) == 1
    assert bob.frames[0]["params"]["session_id"] == bob_sid
    assert len(alice.frames) == 1
    assert anon.frames == []

    # 3. Reclaim Alice's session -> session.reclaimed reaches ONLY Alice, never Bob or anon
    alice.frames.clear()
    bob.frames.clear()
    alice_record = server._sessions[alice_sid]
    alice_record["_sid"] = alice_sid
    server._announce_session_reclaimed(alice_record, "ws_orphan_reap")

    assert len(alice.frames) == 1
    assert alice.frames[0]["params"]["type"] == "session.reclaimed"
    assert alice.frames[0]["params"]["payload"]["session_id"] == alice_sid
    assert bob.frames == []
    assert anon.frames == []
