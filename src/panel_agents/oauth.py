"""
Authenticate an MCP client with OAuth tokens an app keeps for its users.

An app that connects its users to OAuth-protected MCP servers runs the
authorization itself (its own Connect button and callback route), stores
each user's tokens and hands the MCP transport an ``httpx2.Auth`` for them.
``StoredOAuthProvider`` is that ``Auth``: the MCP SDK's
``OAuthClientProvider``, changed in three ways for tokens shared by many
requests, threads and processes:

- it refreshes holding the storage's lock and reads the storage again once
  it has it, so a refresh token another holder already spent is never sent
  twice (authorization servers that rotate refresh tokens revoke the whole
  grant when one is replayed);
- where the SDK would start an authorization it raises
  ``ReauthorizationRequired``, since only the user's browser can authorize;
- it refreshes ahead of the stored expiry, which the SDK's ``TokenStorage``
  does not keep.

It runs against a ``GrantStorage``: the SDK's ``TokenStorage`` plus the
expiry, the lock and a way to forget a dead grant. ``InMemoryGrantStorage``
is the reference implementation, for tests and single-process apps.

Requires the ``mcp`` extra: ``pip install panel-agents[mcp]``.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import AbstractAsyncContextManager
from typing import Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit

import httpx2
from mcp.client.auth import OAuthClientProvider, TokenStorage
from mcp.shared.auth import (
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthMetadata,
    OAuthToken,
    ProtectedResourceMetadata,
)
from mcp.shared.inbound import MCP_PROTOCOL_VERSION_HEADER

__all__ = [
    "GrantStorage",
    "InMemoryGrantStorage",
    "ReauthorizationRequired",
    "RefreshFailed",
    "StoredOAuthProvider",
    "find_reauthorization",
    "token_expiry",
]

Reason = Literal["not_connected", "expired", "revoked", "origin"]


class ReauthorizationRequired(RuntimeError):
    """
    The stored grant can't authenticate requests: the user has to authorize again.

    ``reason`` is ``"not_connected"`` (no tokens), ``"expired"`` (the access
    token expired and there is no refresh token), ``"revoked"`` (the
    authorization server refused the refresh token) or ``"origin"`` (a request
    went to another origin than the server the grant is for).
    """

    def __init__(self, message: str, *, reason: Reason = "not_connected"):
        super().__init__(message)
        self.reason = reason


class RefreshFailed(RuntimeError):
    """A refresh failed for a reason that may pass (a 5xx, say); the stored grant is kept."""


def token_expiry(tokens: OAuthToken | None) -> float | None:
    """When *tokens*' access token expires, as a POSIX timestamp, or None if the server didn't say."""
    if tokens is None or tokens.expires_in is None:
        return None
    return time.time() + tokens.expires_in


@runtime_checkable
class GrantStorage(TokenStorage, Protocol):
    """
    Where ``StoredOAuthProvider`` keeps one grant: the tokens of one user for one server.

    Beyond the MCP SDK's ``TokenStorage``:

    - ``get_token_expiry`` returns when the stored access token expires
      (``token_expiry`` of the tokens last passed to ``set_tokens``);
    - ``refresh_lock`` is held around every refresh and must exclude every
      other holder of the same grant: other coroutines, threads and, when
      the tokens are shared between processes, other processes;
    - ``discard_tokens`` forgets the tokens once they can't be refreshed,
      with the ``ReauthorizationRequired`` reason (``"expired"`` or
      ``"revoked"``), so later requests fail without contacting the server.
    """

    async def get_token_expiry(self) -> float | None: ...

    def refresh_lock(self) -> AbstractAsyncContextManager[None]: ...

    async def discard_tokens(self, reason: Reason) -> None: ...


class InMemoryGrantStorage:
    """A ``GrantStorage`` in memory, shared safely by the coroutines and threads of one process."""

    def __init__(
        self,
        tokens: OAuthToken | None = None,
        client_info: OAuthClientInformationFull | None = None,
    ):
        self.tokens = tokens
        self.client_info = client_info
        self.expires_at = token_expiry(tokens)
        self.discarded: Reason | None = None
        self._lock = threading.Lock()

    async def get_tokens(self) -> OAuthToken | None:
        return self.tokens

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self.tokens, self.expires_at = tokens, token_expiry(tokens)

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        return self.client_info

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self.client_info = client_info

    async def get_token_expiry(self) -> float | None:
        return self.expires_at

    async def discard_tokens(self, reason: Reason) -> None:
        self.tokens, self.expires_at, self.discarded = None, None, reason

    @contextlib.asynccontextmanager
    async def refresh_lock(self) -> AsyncIterator[None]:
        # Polled rather than awaited in a thread, so a cancelled waiter holds nothing
        # and threads running their own event loops share it.
        while not self._lock.acquire(blocking=False):
            await asyncio.sleep(0.01)
        try:
            yield
        finally:
            self._lock.release()


def _origin(url: str) -> tuple[str, str, int | None]:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    return scheme, (parts.hostname or "").lower(), parts.port or {"http": 80, "https": 443}.get(scheme)


def _access_token(tokens: OAuthToken | None) -> str | None:
    return tokens.access_token if tokens is not None else None


class StoredOAuthProvider(OAuthClientProvider):
    """
    The MCP SDK's OAuth provider for a grant in *storage*: it refreshes once, under a lock, and never authorizes.

    Parameters
    ----------
    server_url
        The MCP server's URL. Requests to any other origin raise
        ``ReauthorizationRequired`` rather than carry the token there.
    storage
        The ``GrantStorage`` holding the grant.
    oauth_metadata
        The authorization server's metadata (RFC 8414) found when the grant
        was made; refreshes go to its token endpoint.
    protected_resource_metadata
        The server's protected resource metadata (RFC 9728), if it had any.
    refresh_skew
        Refresh this many seconds before the access token expires.
    refresh_timeout
        Give up on a refresh request after this many seconds. Keep it well
        below how long the storage's lock is held before others may take it.
    """

    # The flow reads only status codes, so a streamed MCP response is never read in full here.
    requires_response_body = False

    def __init__(
        self,
        server_url: str,
        storage: GrantStorage,
        *,
        oauth_metadata: OAuthMetadata | None = None,
        protected_resource_metadata: ProtectedResourceMetadata | None = None,
        refresh_skew: float = 60.0,
        refresh_timeout: float = 15.0,
    ):
        super().__init__(server_url, OAuthClientMetadata(redirect_uris=None), storage)
        self.context.oauth_metadata = oauth_metadata
        self.context.protected_resource_metadata = protected_resource_metadata
        self._storage = storage
        self._skew = refresh_skew
        self._timeout = refresh_timeout

    async def _load(self) -> None:
        context, storage = self.context, self._storage
        context.current_tokens = await storage.get_tokens()
        context.client_info = await storage.get_client_info()
        expires = await storage.get_token_expiry()
        context.token_expiry_time = expires - self._skew if expires is not None else None

    async def _refreshed(self, response: httpx2.Response) -> None:
        if response.status_code in (400, 401):
            await self._storage.discard_tokens("revoked")
            raise ReauthorizationRequired(
                "The authorization was revoked or has expired; authorize again.", reason="revoked"
            )
        if not await self._handle_refresh_response(response):
            raise RefreshFailed(f"Refreshing the access token failed with HTTP {response.status_code}.")

    async def _auth_flow(self, request: httpx2.Request) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        if _origin(str(request.url)) != _origin(self.context.server_url):
            raise ReauthorizationRequired(
                f"A request to {request.url.host} left the origin of {self.context.server_url}.",
                reason="origin",
            )
        self.context.protocol_version = request.headers.get(MCP_PROTOCOL_VERSION_HEADER)
        # Read the grant for every request: a disconnect, or tokens another process
        # refreshed, take effect at once rather than when the held token expires.
        await self._load()
        rejected = False
        while True:
            if rejected or not self.context.is_token_valid():
                held = _access_token(self.context.current_tokens)
                async with self._storage.refresh_lock():
                    await self._load()
                    # A changed access token means another holder refreshed (or the user
                    # reconnected) while this one waited: use it rather than refresh again.
                    if _access_token(self.context.current_tokens) == held:
                        if self.context.current_tokens is None:
                            raise ReauthorizationRequired("No authorization is stored; authorize first.")
                        if not self.context.can_refresh_token():
                            await self._storage.discard_tokens("expired")
                            raise ReauthorizationRequired(
                                "The access token expired and can't be refreshed; authorize again.",
                                reason="expired",
                            )
                        refresh = await self._refresh_token()
                        refresh.extensions["timeout"] = httpx2.Timeout(self._timeout).as_dict()
                        await self._refreshed((yield refresh))
            self._add_auth_header(request)
            response = yield request
            if response.status_code != 401 or rejected:
                return
            rejected = True


def find_reauthorization(exc: BaseException) -> ReauthorizationRequired | None:
    """
    Return the ``ReauthorizationRequired`` behind *exc*, or None.

    MCP clients report a failed request inside exception groups and chains;
    this finds the reason a user has to authorize again among them.
    """
    seen: set[int] = set()
    stack = [exc]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ReauthorizationRequired):
            return current
        if isinstance(current, BaseExceptionGroup):
            stack.extend(current.exceptions)
        stack.extend(e for e in (current.__cause__, current.__context__) if e is not None)
    return None
