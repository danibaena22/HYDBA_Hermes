"""Verified HYDBA identity and session context for tool execution."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

_hydba_identity: ContextVar[Optional[str]] = ContextVar(
    "hydba_verified_identity",
    default=None,
)

_hydba_session: ContextVar[Optional[str]] = ContextVar(
    "hydba_execution_session",
    default=None,
)


def get_hydba_identity() -> Optional[str]:
    """Return the identity bound to the current execution."""
    return _hydba_identity.get()


def get_hydba_session_id() -> Optional[str]:
    """Return the Hermes session bound to the current execution."""
    return _hydba_session.get()


@contextmanager
def bind_hydba_identity(
    identity: Optional[str],
    session_id: Optional[str] = None,
) -> Iterator[None]:
    """Bind identity and session, restoring both after execution."""
    identity_token = _hydba_identity.set(identity)
    session_token = _hydba_session.set(session_id)
    try:
        yield
    finally:
        _hydba_session.reset(session_token)
        _hydba_identity.reset(identity_token)


def extract_verified_hydba_one_user_id(identity: Optional[str]) -> Optional[str]:
    """Extract the verified HYDBA ONE subject from an identity string, or None."""
    prefix = "hydba-one:"
    if not isinstance(identity, str) or not identity.startswith(prefix):
        return None
    user_id = identity[len(prefix):]
    if not user_id or user_id != user_id.strip() or any(ch.isspace() for ch in user_id):
        return None
    return user_id


def get_verified_hydba_one_user_id() -> Optional[str]:
    """Return the HYDBA ONE subject or None for other providers."""
    return extract_verified_hydba_one_user_id(get_hydba_identity())
