"""Regression checks for the operator-owned MCP edge-auth example."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
CADDYFILE = (
    ROOT / "ansible" / "examples" / "Caddyfile.mcp-api-key"
).read_text()
GUIDE = (ROOT / "docs" / "mcp-reverse-proxy.md").read_text()
PLAYBOOK = (ROOT / "ansible" / "worker.yml").read_text()


class McpCaddyContractTests(unittest.TestCase):
    def test_example_matches_the_pinned_security_module(self):
        self.assertIn("caddy_security_version: v1.1.64", PLAYBOOK)
        self.assertIn("local identity store mcpdb", CADDYFILE)
        self.assertIn("realm mcp.local", CADDYFILE)
        self.assertIn("authorization policy mcp_policy", CADDYFILE)
        self.assertIn("allow roles mcp/client", CADDYFILE)
        self.assertIn(
            "with api key auth portal mcpportal realm mcp.local",
            CADDYFILE,
        )
        self.assertIn("with api key header name X-Api-Key", CADDYFILE)
        self.assertIn("disable auth redirect", CADDYFILE)

    def test_credentials_are_forced_then_removed_before_proxying(self):
        forced = CADDYFILE.index(
            'request_header X-Auth-Realm "mcp.local"'
        )
        authorize = CADDYFILE.index("authorize with mcp_policy")
        stripped_key = CADDYFILE.index("request_header -X-Api-Key")
        stripped_realm = CADDYFILE.index("request_header -X-Auth-Realm")
        stripped_bearer = CADDYFILE.index("request_header -Authorization")
        proxied = CADDYFILE.index("reverse_proxy 127.0.0.1:8790")

        self.assertLess(forced, authorize)
        self.assertLess(authorize, stripped_key)
        self.assertLess(stripped_key, stripped_realm)
        self.assertLess(stripped_realm, stripped_bearer)
        self.assertLess(stripped_bearer, proxied)
        self.assertIn("header_up Host 127.0.0.1:8790", CADDYFILE)

    def test_key_contract_and_rotation_limit_are_documented(self):
        guide = " ".join(GUIDE.split())
        self.assertEqual(len("mcpclientkey000000000001"), 24)
        self.assertIn("between 64 and 72 characters", guide)
        self.assertIn("bcrypt:<cost>:<hash>", GUIDE)
        self.assertIn("Use a new 24-character ID for every rotation", guide)
        self.assertIn("does not renew that token", guide)
        self.assertIn("Authorization Code with PKCE", guide)


if __name__ == "__main__":
    unittest.main()
