# Imago MCP reverse-proxy authentication

Imago's Streamable HTTP MCP server listens only on
`127.0.0.1:8790`. For unattended machine-to-machine access, terminate TLS and
authenticate a revocable API key with the pinned `caddy-security` module. Do
not publish TCP 8790 or the unauthenticated REST listener.

The ready-to-adapt template is
[`ansible/examples/Caddyfile.mcp-api-key`](../ansible/examples/Caddyfile.mcp-api-key).
Merge it into the operator-owned `/etc/caddy/Caddyfile` only after selecting
the hostname and preparing `/etc/caddy/caddy.env`; do not overwrite unrelated
sites in an existing Caddyfile.

Prefer the existing Imago HTTPS origin, for example
`https://imago.example.com/mcp`, rather than creating another hostname. When
that origin already has a Caddy site block, move the template's `/mcp*` route
into that block and exclude `/mcp*` from any catch-all browser authorization
matcher. Keep the API-key policy on the MCP route itself.

## Create the first key

The stable `caddy-security v1.1.64` build requires an API key between 64 and 72
characters. Its first 24 characters are the lookup ID, and the configured
payload uses `bcrypt:<cost>:<hash>`. The example fixes the ID to
`mcpclientkey000000000001` and appends 40 random hexadecimal characters:

```bash
umask 077
API_KEY="mcpclientkey000000000001$(openssl rand -hex 20)"
API_KEY_HASH="$(
  printf '%s\n' "$API_KEY" |
    caddy hash-password --algorithm bcrypt --bcrypt-cost 14
)"
MCP_CLIENT_PASSWORD="$(openssl rand -hex 32)"
JWT_SHARED_KEY="$(openssl rand -hex 32)"

sudo install -o root -g caddy -m 0640 /dev/null /etc/caddy/caddy.env
sudo sh -c 'cat > /etc/caddy/caddy.env' <<EOF
MCP_HOST=imago.example.com
MCP_CLIENT_PASSWORD=$MCP_CLIENT_PASSWORD
MCP_API_KEY_BCRYPT=bcrypt:14:$API_KEY_HASH
JWT_SHARED_KEY=$JWT_SHARED_KEY
EOF
```

Store `API_KEY` in the client secret store before closing the shell; the
Caddy environment stores only its bcrypt representation. Do not print either
value into deployment logs or commit `caddy.env`. Clear the shell variables
after the client has been configured:

```bash
unset API_KEY API_KEY_HASH MCP_CLIENT_PASSWORD JWT_SHARED_KEY
```

The client sends the complete 64-character key on every request:

```http
X-Api-Key: mcpclientkey000000000001<40-character-secret>
```

## Validate and activate

Validation must use the service account and the environment file, without
`--environ`:

```bash
sudo -u caddy env \
  HOME=/var/lib/caddy \
  XDG_CONFIG_HOME=/var/lib/caddy/.config \
  XDG_DATA_HOME=/var/lib/caddy/.local/share \
  /usr/bin/caddy validate \
    --config /etc/caddy/Caddyfile \
    --envfile /etc/caddy/caddy.env
sudo systemctl restart caddy
sudo systemctl status caddy
```

Verify the three security boundaries:

```bash
# No key: 401, never an HTML login redirect.
curl -i https://imago.example.com/mcp

# Wrong key: 401.
curl -i -H 'X-Api-Key: invalid' https://imago.example.com/mcp

# Correct key: an MCP protocol response rather than 401/302.
export IMAGO_MCP_API_KEY='<complete-key-from-secret-store>'
curl -i \
  -H "X-Api-Key: $IMAGO_MCP_API_KEY" \
  -H 'Accept: application/json, text/event-stream' \
  -H 'Content-Type: application/json' \
  --data '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"curl","version":"1"}}}' \
  https://imago.example.com/mcp
unset IMAGO_MCP_API_KEY
```

Caddy overwrites `X-Auth-Realm`, checks the `mcp/client` role, disables browser
redirects, strips `X-Api-Key`, `X-Auth-Realm`, and `Authorization`, and rewrites
the upstream `Host` to the loopback authority accepted by the MCP SDK.

The same Imago site normally proxies Studio and `/v1/*` to the loopback REST
listener. Its catch-all proxy must also replace the upstream `Host` so the REST
listener's DNS-rebinding guard accepts only its configured local authority:

```caddyfile
reverse_proxy 127.0.0.1:8787 {
	header_up Host 127.0.0.1:8787
}
```

Scripts call `/v1/*` with an Imago personal access token
(`Authorization: Bearer imago_pat_…`, created in Studio or with
`imago --create-access-token`). Imago verifies every request that carries one,
so the site's sign-in policy only needs to skip those requests:

```caddyfile
@api {
	path /v1/*
	not header Authorization "Bearer imago_pat_*"
}
@page not path /v1/*
authorize @api with api_policy
authorize @page with browser_policy
```

## Rotate or revoke

Use a new 24-character ID for every rotation. Reusing an existing ID does not
replace its persisted bcrypt payload in this stable release.

1. Add a second `api key NEW_ID "{$MCP_API_KEY_BCRYPT_NEXT}"` line to the
   `mcp-client` user.
2. Add the new formatted bcrypt payload to `caddy.env`, validate, and restart
   Caddy.
3. Move every client to the new complete key and verify the old and new keys
   independently.
4. Remove the old key from the template and rebuild the dedicated MCP identity
   database so persisted static entries cannot survive as stale credentials.

For the final step, schedule a short edge outage, retain a protected backup for
rollback, then stop Caddy, move `/var/lib/caddy/mcp-users.json` to the protected
backup location, and restart Caddy. The dedicated `mcpdb` identity store is
recreated only from the remaining static entries; do not apply this procedure
to a shared browser identity database. Delete the protected backup after the
new key is verified and the rollback window closes.

Immediate revocation follows the same dedicated-database rebuild, without a
client migration window. Also remove or disable the affected client-side
secret and inspect Caddy access logs for use after the suspected exposure.

## Why not a long-lived portal JWT

`crypto default token lifetime 36000` creates a token valid for ten hours; it
does not renew that token. A long-running MCP client eventually continues
sending an expired credential. Browser cookies and HTML login redirects also
do not implement the authorization flow expected by HTTP MCP clients.

API-key authentication avoids that expiry mismatch because Caddy validates the
key and creates its internal authorization context on every request. It is
appropriate for controlled clients that can set `X-Api-Key`.

If a client only supports standard MCP OAuth, use a conforming OAuth 2.1
authorization gateway. At minimum it must provide:

- a `401 Unauthorized` challenge with `resource_metadata`;
- RFC 9728 protected-resource metadata;
- OAuth authorization-server metadata;
- Authorization Code with PKCE;
- access- and refresh-token issuance and rotation; and
- RFC 8707 resource/audience binding.

A Caddy browser portal is not a transparent substitute. Never place access
tokens or API keys in URL query parameters.
