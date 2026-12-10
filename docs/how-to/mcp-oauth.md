# Use stored OAuth tokens with MCP

An app that lets its users connect their own accounts to an OAuth-protected MCP server runs the authorization itself: a Connect button sends the browser to the authorization server and a callback route exchanges the code for tokens, which the app stores per user. Every agent run then needs those tokens on its MCP requests, refreshed when they expire.

`panel_agents.oauth.StoredOAuthProvider` does that part. It is the MCP SDK's `OAuthClientProvider`, an `httpx2.Auth`, and it needs the `mcp` extra:

```bash
pip install "panel-agents[mcp]"
```

## Authenticate a toolset

Give the provider the server's URL, a storage holding one user's grant and the authorization server metadata found when the grant was made, then pass it to the MCP transport:

```python
from pydantic_ai.mcp import MCPToolset, StreamableHttpTransport

from panel_agents.oauth import InMemoryGrantStorage, StoredOAuthProvider

storage = InMemoryGrantStorage(tokens, client_info)   # what the callback's token exchange returned
auth = StoredOAuthProvider("https://mcp.example.com/mcp", storage, oauth_metadata=metadata)
toolset = MCPToolset(StreamableHttpTransport("https://mcp.example.com/mcp", auth=auth))
```

It differs from the SDK's provider in three ways:

- **One refresh at a time.** Authorization servers that rotate refresh tokens revoke the whole grant when a spent one comes back. The provider refreshes while holding the storage's lock and reads the storage again once it has the lock, so when another request refreshed while it waited, it uses the new token instead of sending the old refresh token again.
- **Never authorizes.** Where the SDK would start an authorization it raises `ReauthorizationRequired`, because only the user's browser can authorize. Its `reason` says why: `"not_connected"`, `"expired"` (no refresh token), `"revoked"` (the server refused the refresh token) or `"origin"` (a request went to another host than the server's). After `"expired"` and `"revoked"` the storage discards the tokens, so later runs fail at once.
- **Refreshes ahead of expiry.** It refreshes `refresh_skew` seconds (60 by default) before the stored expiry, and once more when the server answers 401.

A refresh that fails for another reason, such as a 503, raises `RefreshFailed` and keeps the grant for the next attempt.

MCP clients report a failed request inside exception groups. `find_reauthorization(exc)` finds the `ReauthorizationRequired` among them, so the app can show a Connect button instead of an error.

## Store grants

`InMemoryGrantStorage` keeps one grant in memory and is safe across the coroutines and threads of one process, which is enough for tests and a single-process app. An app that keeps tokens in a database, or runs several processes, implements the `GrantStorage` protocol: the SDK's `TokenStorage` (`get_tokens`, `set_tokens`, `get_client_info`, `set_client_info`) plus

- `get_token_expiry()`: when the stored access token expires, as a POSIX timestamp. Compute it with `token_expiry(tokens)` in `set_tokens`, since `OAuthToken` only carries `expires_in`.
- `refresh_lock()`: an async context manager held around each refresh. It must exclude every other holder of the same grant, including other processes when they share the tokens, for example with a lease row in the database. Keep the lease longer than the provider's `refresh_timeout` (15 seconds by default).
- `discard_tokens(reason)`: forget the tokens because they can no longer be refreshed.

The storage should encrypt the tokens at rest, and the app should only store them for a signed-in user, so one person's grant never authenticates another's requests.
