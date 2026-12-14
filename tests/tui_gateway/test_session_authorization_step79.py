"""Tests for session authorization in _sess_nowait and session.set_hidden (Step 79)."""

import types
from unittest.mock import MagicMock
import pytest

from tui_gateway import server
from tui_gateway.transport import bind_transport, reset_transport
from tui_gateway.ws import WSTransport


class _LoginSocket:
    """A live WS peer carrying the identity the upgrade auth minted."""

    def __init__(self, user_id="alice", provider="basic"):
        self.auth_identity = {"provider": provider, "user_id": user_id}
        self._closed = False

    def write(self, frame):
        return True


class _AnonWSTransport(WSTransport):
    """Anonymous WebSocket without auth_identity."""

    def __init__(self):
        self.auth_identity = None
        self._closed = False

    def write(self, frame):
        return True


def _session(**kwargs):
    defaults = {
        "session_key": "k-default",
        "auth_user_id": None,
        "transport": None,
        "agent": None,
        "_finalized": False,
        "history": [],
    }
    defaults.update(kwargs)
    return defaults


# ── _sess_nowait tests ────────────────────────────────────────────────

def test_sess_nowait_anonymous_websocket_unowned_session_denied(monkeypatch):
    """Anonymous WebSocket on an unowned session is denied with 4030 (Vulnerability fix)."""
    server._sessions["sid-unowned"] = _session(auth_user_id=None)
    try:
        token = bind_transport(_AnonWSTransport())
        try:
            sess, err = server._sess_nowait({"session_id": "sid-unowned"}, "req-1")
            assert sess is None
            assert err is not None
            assert err["error"]["code"] == 4030
            assert "session access denied" in err["error"]["message"]
        finally:
            reset_transport(token)
    finally:
        server._sessions.pop("sid-unowned", None)


def test_sess_nowait_anonymous_websocket_owned_session_denied(monkeypatch):
    """Anonymous WebSocket on an owned session is denied with 4030."""
    server._sessions["sid-alice"] = _session(auth_user_id="basic:alice")
    try:
        token = bind_transport(_AnonWSTransport())
        try:
            sess, err = server._sess_nowait({"session_id": "sid-alice"}, "req-2")
            assert sess is None
            assert err is not None
            assert err["error"]["code"] == 4030
            assert "session access denied" in err["error"]["message"]
        finally:
            reset_transport(token)
    finally:
        server._sessions.pop("sid-alice", None)


def test_sess_nowait_alice_allowed_for_own_session(monkeypatch):
    """Alice accesses her own session successfully."""
    target_session = _session(auth_user_id="basic:alice")
    server._sessions["sid-alice"] = target_session
    try:
        token = bind_transport(_LoginSocket("alice"))
        try:
            sess, err = server._sess_nowait({"session_id": "sid-alice"}, "req-3")
            assert err is None
            assert sess is target_session
        finally:
            reset_transport(token)
    finally:
        server._sessions.pop("sid-alice", None)


def test_sess_nowait_bob_denied_for_alice_session(monkeypatch):
    """Bob is denied with 4030 when attempting to access Alice's session."""
    server._sessions["sid-alice"] = _session(auth_user_id="basic:alice")
    try:
        token = bind_transport(_LoginSocket("bob"))
        try:
            sess, err = server._sess_nowait({"session_id": "sid-alice"}, "req-4")
            assert sess is None
            assert err is not None
            assert err["error"]["code"] == 4030
            assert "session access denied" in err["error"]["message"]
        finally:
            reset_transport(token)
    finally:
        server._sessions.pop("sid-alice", None)


def test_sess_nowait_authenticated_user_denied_for_unowned_session(monkeypatch):
    """Authenticated user attempting to access an unowned session is denied with 4030."""
    server._sessions["sid-unowned"] = _session(auth_user_id=None)
    try:
        token = bind_transport(_LoginSocket("alice"))
        try:
            sess, err = server._sess_nowait({"session_id": "sid-unowned"}, "req-5")
            assert sess is None
            assert err is not None
            assert err["error"]["code"] == 4030
            assert "session access denied" in err["error"]["message"]
        finally:
            reset_transport(token)
    finally:
        server._sessions.pop("sid-unowned", None)


def test_sess_nowait_internal_caller_allowed(monkeypatch):
    """Internal caller without external transport is allowed access compatibly."""
    target_session = _session(auth_user_id="basic:alice")
    server._sessions["sid-alice"] = target_session
    unowned_session = _session(auth_user_id=None)
    server._sessions["sid-unowned"] = unowned_session
    try:
        # Internal call on owned session
        sess, err = server._sess_nowait({"session_id": "sid-alice"}, "req-6a")
        assert err is None
        assert sess is target_session

        # Internal call on unowned session
        sess2, err2 = server._sess_nowait({"session_id": "sid-unowned"}, "req-6b")
        assert err2 is None
        assert sess2 is unowned_session
    finally:
        server._sessions.pop("sid-alice", None)
        server._sessions.pop("sid-unowned", None)


def test_sess_building_denied_does_not_start_agent_build(monkeypatch):
    """When authorization is denied in _sess_building, _start_agent_build is NOT invoked."""
    server._sessions["sid-alice"] = _session(auth_user_id="basic:alice")
    mock_build = MagicMock()
    monkeypatch.setattr(server, "_start_agent_build", mock_build)

    try:
        token = bind_transport(_LoginSocket("bob"))
        try:
            sess, err = server._sess_building({"session_id": "sid-alice"}, "req-7")
            assert sess is None
            assert err is not None
            assert err["error"]["code"] == 4030
            mock_build.assert_not_called()
        finally:
            reset_transport(token)
    finally:
        server._sessions.pop("sid-alice", None)


# ── session.title (consumer of _sess_nowait) tests ───────────────────

def test_session_title_consumer_authorization(monkeypatch):
    """session.title respects _sess_nowait authorization for Alice vs Bob vs Anon."""
    class _DB:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def get_session_title(self, key):
            return "Current Title"
        def set_session_title(self, key, title):
            return True

    server._sessions["sid-alice"] = _session(
        auth_user_id="basic:alice",
        session_key="k-alice",
    )
    monkeypatch.setattr(server, "_session_db", lambda s: _DB())

    try:
        # 1. Bob denied
        token_bob = bind_transport(_LoginSocket("bob"))
        try:
            resp_bob = server.handle_request({
                "id": "t1",
                "method": "session.title",
                "params": {"session_id": "sid-alice"},
            })
            assert resp_bob["error"]["code"] == 4030
        finally:
            reset_transport(token_bob)

        # 2. Anon denied
        token_anon = bind_transport(_AnonWSTransport())
        try:
            resp_anon = server.handle_request({
                "id": "t2",
                "method": "session.title",
                "params": {"session_id": "sid-alice"},
            })
            assert resp_anon["error"]["code"] == 4030
        finally:
            reset_transport(token_anon)

        # 3. Alice allowed
        token_alice = bind_transport(_LoginSocket("alice"))
        try:
            resp_alice = server.handle_request({
                "id": "t3",
                "method": "session.title",
                "params": {"session_id": "sid-alice"},
            })
            assert "result" in resp_alice, resp_alice
        finally:
            reset_transport(token_alice)
    finally:
        server._sessions.pop("sid-alice", None)


# ── session.set_hidden tests (Active & Persisted routes) ──────────────

def test_session_set_hidden_active_session_authorization(monkeypatch):
    """session.set_hidden enforces authorization on active sessions and prevents DB writes when denied."""
    mock_db = MagicMock()
    mock_db.__enter__.return_value = mock_db

    server._sessions["sid-alice"] = _session(
        auth_user_id="basic:alice",
        session_key="k-alice",
    )
    server._sessions["sid-unowned"] = _session(
        auth_user_id=None,
        session_key="k-unowned",
    )
    monkeypatch.setattr(server, "_session_db", lambda s: mock_db)

    try:
        # 1. Anonymous WebSocket -> denied 4030, no DB modification
        token_anon = bind_transport(_AnonWSTransport())
        try:
            resp_anon = server.handle_request({
                "id": "h1",
                "method": "session.set_hidden",
                "params": {"session_id": "sid-alice", "hidden": True},
            })
            assert resp_anon["error"]["code"] == 4030
            mock_db.set_session_hidden.assert_not_called()
        finally:
            reset_transport(token_anon)

        # 2. Bob attempts to hide Alice's active session -> denied 4030, no DB modification
        token_bob = bind_transport(_LoginSocket("bob"))
        try:
            resp_bob = server.handle_request({
                "id": "h2",
                "method": "session.set_hidden",
                "params": {"session_id": "sid-alice", "hidden": True},
            })
            assert resp_bob["error"]["code"] == 4030
            mock_db.set_session_hidden.assert_not_called()
        finally:
            reset_transport(token_bob)

        # 3. Alice attempts to hide an unowned active session -> denied 4030, no DB modification
        token_alice = bind_transport(_LoginSocket("alice"))
        try:
            resp_unowned = server.handle_request({
                "id": "h3",
                "method": "session.set_hidden",
                "params": {"session_id": "sid-unowned", "hidden": True},
            })
            assert resp_unowned["error"]["code"] == 4030
            mock_db.set_session_hidden.assert_not_called()

            # 4. Alice hides her own active session -> allowed, DB write executed
            mock_db.set_session_hidden.return_value = True
            resp_alice = server.handle_request({
                "id": "h4",
                "method": "session.set_hidden",
                "params": {"session_id": "sid-alice", "hidden": True},
            })
            assert "result" in resp_alice, resp_alice
            assert resp_alice["result"]["hidden"] is True
            mock_db.set_session_hidden.assert_called_once_with("k-alice", True)
        finally:
            reset_transport(token_alice)
    finally:
        server._sessions.pop("sid-alice", None)
        server._sessions.pop("sid-unowned", None)


def test_session_set_hidden_persisted_session_authorization(monkeypatch):
    """session.set_hidden enforces authorization on persisted (DB) sessions and prevents writes when denied."""
    class _MockProfileDB:
        def __init__(self):
            self.set_hidden_called = False
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def resolve_session_id(self, target):
            return target
        def get_session(self, key):
            if key == "k-alice-persisted":
                return {"session_key": key, "user_id": "basic:alice"}
            if key == "k-unowned-persisted":
                return {"session_key": key, "user_id": None}
            return None
        def set_session_hidden(self, key, hidden):
            self.set_hidden_called = True
            return True

    db_instance = _MockProfileDB()
    monkeypatch.setattr(server, "_profile_db", lambda *args, **kwargs: db_instance)

    # 1. Anonymous WebSocket on persisted session -> denied 4030
    token_anon = bind_transport(_AnonWSTransport())
    try:
        resp_anon = server.handle_request({
            "id": "hp1",
            "method": "session.set_hidden",
            "params": {"session_id": "k-alice-persisted", "hidden": True},
        })
        assert resp_anon["error"]["code"] == 4030
        assert not db_instance.set_hidden_called
    finally:
        reset_transport(token_anon)

    # 2. Bob attempts to hide Alice's persisted session -> denied 4030
    token_bob = bind_transport(_LoginSocket("bob"))
    try:
        resp_bob = server.handle_request({
            "id": "hp2",
            "method": "session.set_hidden",
            "params": {"session_id": "k-alice-persisted", "hidden": True},
        })
        assert resp_bob["error"]["code"] == 4030
        assert not db_instance.set_hidden_called
    finally:
        reset_transport(token_bob)

    # 3. Alice attempts to hide an unowned persisted session -> denied 4030
    token_alice = bind_transport(_LoginSocket("alice"))
    try:
        resp_unowned = server.handle_request({
            "id": "hp3",
            "method": "session.set_hidden",
            "params": {"session_id": "k-unowned-persisted", "hidden": True},
        })
        assert resp_unowned["error"]["code"] == 4030
        assert not db_instance.set_hidden_called

        # 4. Alice hides her own persisted session -> allowed
        resp_alice = server.handle_request({
            "id": "hp4",
            "method": "session.set_hidden",
            "params": {"session_id": "k-alice-persisted", "hidden": True},
        })
        assert "result" in resp_alice, resp_alice
        assert resp_alice["result"]["hidden"] is True
        assert db_instance.set_hidden_called
    finally:
        reset_transport(token_alice)

    # 5. Internal caller on persisted session -> allowed
    db_instance.set_hidden_called = False
    resp_int = server.handle_request({
        "id": "hp5",
        "method": "session.set_hidden",
        "params": {"session_id": "k-alice-persisted", "hidden": False},
    })
    assert "result" in resp_int, resp_int
    assert resp_int["result"]["hidden"] is False
    assert db_instance.set_hidden_called
