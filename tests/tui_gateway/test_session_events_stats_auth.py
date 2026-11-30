"""Tests for session.events.stats authorization (Step 78)."""

from unittest.mock import MagicMock
import pytest

from tui_gateway import event_replay, server
from tui_gateway.transport import bind_transport, reset_transport
from tui_gateway.ws import WSTransport


@pytest.fixture(autouse=True)
def _clean_replay():
    event_replay.reset_replay_state()
    yield
    event_replay.reset_replay_state()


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


class _CustomExternalTransport:
    """Non-WSTransport carrying authenticated identity."""

    def __init__(self, user_id="charlie", provider="oidc"):
        self.auth_identity = {"provider": provider, "user_id": user_id}
        self._closed = False

    def write(self, frame):
        return True


def test_session_events_stats_internal_caller_allowed():
    """Legitimate internal callers (stdio/local) receive replay stats (Req 1)."""
    resp = server.handle_request({
        "id": "1",
        "method": "session.events.stats",
        "params": {},
    })

    assert "result" in resp, resp
    result = resp["result"]
    assert "sessions" in result
    assert "events" in result
    assert "bytes" in result
    assert "max_per_session" in result
    assert "max_bytes_per_session" in result
    assert "max_bytes_process" in result
    assert isinstance(result["sessions"], int)
    assert isinstance(result["events"], int)
    assert isinstance(result["bytes"], int)


def test_session_events_stats_authenticated_websocket_alice_denied():
    """Authenticated WebSocket as Alice receives 4030 session access denied (Req 2)."""
    token = bind_transport(_LoginSocket("alice"))
    try:
        resp = server.handle_request({
            "id": "2",
            "method": "session.events.stats",
            "params": {},
        })
    finally:
        reset_transport(token)

    assert "error" in resp, resp
    assert resp["error"]["code"] == 4030
    assert "session access denied" in resp["error"]["message"]
    assert "result" not in resp


def test_session_events_stats_authenticated_websocket_bob_denied():
    """Authenticated WebSocket as Bob receives 4030 session access denied (Req 3)."""
    token = bind_transport(_LoginSocket("bob"))
    try:
        resp = server.handle_request({
            "id": "3",
            "method": "session.events.stats",
            "params": {},
        })
    finally:
        reset_transport(token)

    assert "error" in resp, resp
    assert resp["error"]["code"] == 4030
    assert "session access denied" in resp["error"]["message"]
    assert "result" not in resp


def test_session_events_stats_anonymous_websocket_denied():
    """Anonymous WebSocket receives 4030 session access denied (Req 4)."""
    token = bind_transport(_AnonWSTransport())
    try:
        resp = server.handle_request({
            "id": "4",
            "method": "session.events.stats",
            "params": {},
        })
    finally:
        reset_transport(token)

    assert "error" in resp, resp
    assert resp["error"]["code"] == 4030
    assert "session access denied" in resp["error"]["message"]
    assert "result" not in resp


def test_session_events_stats_external_authenticated_transport_denied():
    """External transport with authenticated identity receives 4030 (Req 5)."""
    token = bind_transport(_CustomExternalTransport("charlie", "oidc"))
    try:
        resp = server.handle_request({
            "id": "5",
            "method": "session.events.stats",
            "params": {},
        })
    finally:
        reset_transport(token)

    assert "error" in resp, resp
    assert resp["error"]["code"] == 4030
    assert "session access denied" in resp["error"]["message"]
    assert "result" not in resp


def test_session_events_stats_spoofed_params_do_not_grant_access():
    """Spoofed parameters (is_admin, role, user_id, profile) do not bypass authorization (Req 6)."""
    token = bind_transport(_LoginSocket("alice"))
    try:
        # 1. Profile param (valid in schema contract) is rejected with 4030
        resp_prof = server.handle_request({
            "id": "6a",
            "method": "session.events.stats",
            "params": {"profile": "admin"},
        })
        assert "error" in resp_prof, resp_prof
        assert resp_prof["error"]["code"] == 4030
        assert "session access denied" in resp_prof["error"]["message"]

        # 2. Direct handler invocation with spoofed params returns 4030
        handler = server._methods["session.events.stats"]
        resp_handler = handler("6b", {
            "is_admin": True,
            "role": "admin",
            "user_id": "root",
            "profile": "admin",
        })
        assert "error" in resp_handler, resp_handler
        assert resp_handler["error"]["code"] == 4030
        assert "session access denied" in resp_handler["error"]["message"]

        # 3. Via dispatch, extra unknown keys fail closed (4000/4030)
        resp_extra = server.handle_request({
            "id": "6c",
            "method": "session.events.stats",
            "params": {"is_admin": True, "profile": "admin"},
        })
        assert "error" in resp_extra, resp_extra
        assert resp_extra["error"]["code"] in (4000, 4030)
        assert "result" not in resp_extra
    finally:
        reset_transport(token)


def test_session_events_stats_denied_does_not_invoke_replay_stats(monkeypatch):
    """When access is denied, event_replay.replay_stats() is strictly not executed (Req 7)."""
    mock_replay_stats = MagicMock()
    monkeypatch.setattr(event_replay, "replay_stats", mock_replay_stats)

    token = bind_transport(_LoginSocket("alice"))
    try:
        resp = server.handle_request({
            "id": "7",
            "method": "session.events.stats",
            "params": {},
        })
    finally:
        reset_transport(token)

    assert "error" in resp, resp
    assert resp["error"]["code"] == 4030
    mock_replay_stats.assert_not_called()


def test_session_events_stats_internal_response_contract_compatibility():
    """Internal calls return exact contract matching SessionEventsStatsResult (Req 8)."""
    # Stamp some frames to ensure non-zero occupancy
    frame = {
        "jsonrpc": "2.0",
        "method": "event",
        "params": {
            "type": "message.delta",
            "session_id": "test-sid-contract",
            "payload": {"text": "hello world"}
        }
    }
    event_replay._stamp_event(frame)

    resp = server.handle_request({
        "id": "8",
        "method": "session.events.stats",
        "params": {},
    })

    assert "result" in resp, resp
    result = resp["result"]
    assert result["sessions"] >= 1
    assert result["events"] >= 1
    assert result["bytes"] > 0
    assert result["max_per_session"] == event_replay._REPLAY_BUFFER_MAX
    assert result["max_bytes_per_session"] == event_replay._REPLAY_BUFFER_BYTES_MAX
    assert result["max_bytes_process"] == event_replay._REPLAY_PROCESS_BYTES_MAX
