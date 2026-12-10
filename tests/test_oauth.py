"""StoredOAuthProvider against a local fake authorization server: nothing contacts a real IdP."""

import asyncio
import concurrent.futures
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import pytest

pytest.importorskip("mcp.client.auth")

import httpx2
from mcp.shared.auth import OAuthClientInformationFull, OAuthMetadata, OAuthToken

from panel_agents.oauth import (
    GrantStorage,
    InMemoryGrantStorage,
    ReauthorizationRequired,
    RefreshFailed,
    StoredOAuthProvider,
    find_reauthorization,
)


class FakeAuthorizationServer:
    """
    Rotates refresh tokens and revokes a grant when a spent refresh token comes back.

    ``/token`` refreshes, ``/mcp`` answers 200 to a live access token and 401 otherwise.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.access: dict[str, float] = {}
        self.refresh_tokens: dict[str, bool] = {}
        self.refresh_calls = 0
        self.refresh_delay = 0.0
        self.transient_503 = 0
        self.revoked = False
        self.replayed = False
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.origin = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def issue(self, access_ttl: int = 600) -> dict:
        access, refresh = f"at_{secrets.token_hex(8)}", f"rt_{secrets.token_hex(8)}"
        self.access[access] = time.time() + access_ttl
        self.refresh_tokens[refresh] = False
        return {"token_type": "Bearer", "access_token": access, "refresh_token": refresh, "expires_in": access_ttl}

    def refresh(self, token: str) -> tuple[int, dict]:
        time.sleep(self.refresh_delay)
        with self.lock:
            if self.transient_503:
                self.transient_503 -= 1
                return 503, {"error": "temporarily_unavailable"}
            if self.revoked or token not in self.refresh_tokens:
                return 400, {"error": "invalid_grant"}
            if self.refresh_tokens[token]:
                self.revoked = self.replayed = True
                return 400, {"error": "invalid_grant", "error_description": "replay"}
            self.refresh_tokens[token] = True
            self.refresh_calls += 1
            return 200, self.issue()

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status: int, payload: dict) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                token = self.headers.get("Authorization", "").removeprefix("Bearer ")
                with fake.lock:
                    live = not fake.revoked and fake.access.get(token, 0) > time.time()
                self.reply(200 if live else 401, {})

            def do_POST(self):
                form = parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())
                self.reply(*fake.refresh(form["refresh_token"][0]))

        return Handler

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake():
    server = FakeAuthorizationServer()
    yield server
    server.close()


def grant(fake: FakeAuthorizationServer, access_ttl: int = 600, **overrides) -> InMemoryGrantStorage:
    tokens = OAuthToken.model_validate({**fake.issue(access_ttl), **overrides})
    client = OAuthClientInformationFull(client_id="https://app.example/oauth/client.json", redirect_uris=None)
    return InMemoryGrantStorage(tokens, client)


def provider(fake: FakeAuthorizationServer, storage: InMemoryGrantStorage) -> StoredOAuthProvider:
    metadata = OAuthMetadata(
        issuer=fake.origin,
        authorization_endpoint=f"{fake.origin}/authorize",
        token_endpoint=f"{fake.origin}/token",
    )
    return StoredOAuthProvider(f"{fake.origin}/mcp", storage, oauth_metadata=metadata)


async def call(fake: FakeAuthorizationServer, storage: InMemoryGrantStorage, url: str | None = None) -> int:
    async with httpx2.AsyncClient(auth=provider(fake, storage)) as client:
        return (await client.get(url or f"{fake.origin}/mcp")).status_code


def test_in_memory_storage_is_a_grant_storage():
    assert isinstance(InMemoryGrantStorage(), GrantStorage)


async def test_a_live_token_is_used_without_refreshing(fake):
    assert await call(fake, grant(fake)) == 200
    assert fake.refresh_calls == 0


async def test_a_token_about_to_expire_is_refreshed_and_rotated(fake):
    storage = grant(fake, access_ttl=30)
    spent = storage.tokens.refresh_token
    assert await call(fake, storage) == 200
    assert fake.refresh_calls == 1
    assert storage.tokens.refresh_token != spent
    assert storage.expires_at > time.time() + 500


async def test_coroutines_refresh_once(fake):
    storage = grant(fake, access_ttl=0)
    fake.refresh_delay = 0.2
    codes = await asyncio.gather(*(call(fake, storage) for _ in range(12)))
    assert set(codes) == {200}
    assert (fake.refresh_calls, fake.replayed) == (1, False)


async def test_threads_never_reuse_a_refresh_token(fake):
    storage = grant(fake, access_ttl=0)
    fake.refresh_delay = 0.2
    barrier = threading.Barrier(6)

    def run() -> int:
        barrier.wait()
        return asyncio.run(call(fake, storage))

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        codes = await asyncio.get_running_loop().run_in_executor(None, lambda: list(pool.map(lambda _: run(), range(6))))
    assert set(codes) == {200}
    assert (fake.refresh_calls, fake.replayed, fake.revoked) == (1, False, False)


async def test_a_cancelled_waiter_does_not_keep_the_lock(fake):
    storage = grant(fake, access_ttl=0)
    fake.refresh_delay = 0.3
    holder = asyncio.create_task(call(fake, storage))
    await asyncio.sleep(0.1)
    waiter = asyncio.create_task(call(fake, storage))
    await asyncio.sleep(0.1)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert await holder == 200
    assert await asyncio.wait_for(call(fake, storage), 5) == 200


async def test_a_revoked_grant_requires_reauthorization_and_is_discarded(fake):
    storage = grant(fake, access_ttl=0)
    # Another client spent the stored refresh token, so refreshing replays it.
    assert fake.refresh(storage.tokens.refresh_token)[0] == 200
    with pytest.raises(ReauthorizationRequired) as raised:
        await call(fake, storage)
    assert raised.value.reason == "revoked"
    assert (storage.tokens, storage.discarded) == (None, "revoked")
    calls = fake.refresh_calls
    with pytest.raises(ReauthorizationRequired) as raised:
        await call(fake, storage)
    assert raised.value.reason == "not_connected"
    assert fake.refresh_calls == calls


async def test_a_transient_failure_keeps_the_grant(fake):
    storage = grant(fake, access_ttl=0)
    refresh_token = storage.tokens.refresh_token
    fake.transient_503 = 1
    with pytest.raises(RefreshFailed, match="503"):
        await call(fake, storage)
    assert storage.tokens.refresh_token == refresh_token
    assert await call(fake, storage) == 200


async def test_a_rejected_token_is_refreshed_once(fake):
    storage = grant(fake)
    fake.access.clear()
    assert await call(fake, storage) == 200
    assert fake.refresh_calls == 1


async def test_an_expired_token_without_a_refresh_token_requires_reauthorization(fake):
    storage = grant(fake, access_ttl=0, refresh_token=None)
    with pytest.raises(ReauthorizationRequired) as raised:
        await call(fake, storage)
    assert (raised.value.reason, storage.discarded) == ("expired", "expired")


async def test_a_disconnect_stops_a_provider_already_in_use(fake):
    storage = grant(fake)
    async with httpx2.AsyncClient(auth=provider(fake, storage)) as client:
        assert (await client.get(f"{fake.origin}/mcp")).status_code == 200
        await storage.discard_tokens("revoked")
        with pytest.raises(ReauthorizationRequired):
            await client.get(f"{fake.origin}/mcp")


async def test_tokens_never_go_to_another_origin(fake):
    storage = grant(fake)
    with pytest.raises(ReauthorizationRequired) as raised:
        await call(fake, storage, url="https://other.example/mcp")
    assert raised.value.reason == "origin"


def test_find_reauthorization_looks_inside_groups_and_chains():
    needed = ReauthorizationRequired("connect", reason="expired")
    try:
        try:
            raise needed
        except ReauthorizationRequired as exc:
            raise RuntimeError("transport failed") from exc
    except RuntimeError as exc:
        wrapped = ExceptionGroup("task group", [ValueError("other"), exc])
    assert find_reauthorization(wrapped) is needed
    assert find_reauthorization(ValueError("unrelated")) is None
