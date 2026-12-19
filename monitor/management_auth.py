"""Shared operation permissions for local Unix and Azure Function identities."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from management import ManagementError

READ_ACTIONS = frozenset({"service-status", "system-summary", "gpu-summary", "process-summary"})
PERMISSIONS = frozenset({"read", "control", "guest-read", "guest-execute", "notifications"})
ROLES = {
    "read": {"read"}, "control": {"read", "control"},
    "guest-read": {"read", "guest-read"},
    "guest-execute": {"read", "guest-read", "guest-execute"},
    "notifications": {"read", "notifications"}, "admin": set(PERMISSIONS),
}


def operation_permission(operation: str, method: str = "GET", action: str | None = None) -> str:
    if operation in ("list-vms",):
        return "read"
    if operation in ("vm-control", "vm-services", "vm-service", "vm-reset", "vm-enable"):
        return "control"
    if operation in ("commands", "command"):
        return "guest-execute" if method == "DELETE" else "guest-read"
    if operation == "vm-commands":
        return "guest-read" if isinstance(action, str) and action in READ_ACTIONS else "guest-execute"
    if operation == "notification":
        return "notifications"
    raise ManagementError(404, "Unknown route")


def authorize(roles: list[str], operation: str, method: str = "GET",
              action: str | None = None) -> None:
    permission = operation_permission(operation, method, action)
    granted = set().union(*(ROLES.get(role.removeprefix("monitor."), set()) for role in roles))
    if permission not in granted:
        raise ManagementError(403, f"Operation requires monitor.{permission}")


def function_roles(headers: dict[str, str], require_entra: bool) -> tuple[list[str], str]:
    if not require_entra:
        return ["admin"], "function-key"
    principal = headers.get("x-ms-client-principal-id")
    if not principal:
        raise ManagementError(401, "Microsoft Entra authentication is required")
    encoded = headers.get("x-ms-client-principal", "")
    claims = []
    if encoded:
        try:
            raw = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
            value = json.loads(raw)
            if not isinstance(value, dict) or not isinstance(value.get("claims", []), list):
                raise ValueError("invalid principal claims")
            claims = value.get("claims", [])
        except (ValueError, TypeError, UnicodeError) as exc:
            raise ManagementError(401, "Invalid platform authentication claims") from exc
    roles = [claim.get("val") for claim in claims if isinstance(claim, dict)
             and claim.get("typ") in ("roles", "role", "http://schemas.microsoft.com/ws/2008/06/identity/claims/role")
             and isinstance(claim.get("val"), str)]
    return roles or ["read"], principal


class LocalPermissions:
    def __init__(self, path: str | None = None):
        self.path = path
        self.policy: dict[str, Any] | None = None
        if path:
            try:
                policy = json.loads(Path(path).read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ManagementError(503, f"Cannot load gateway permissions: {exc}") from exc
            if not isinstance(policy, dict) or set(policy) - {"users", "groups", "default"}:
                raise ManagementError(503, "Invalid gateway permissions policy")
            for key in ("users", "groups"):
                if key in policy and not isinstance(policy[key], dict):
                    raise ManagementError(503, f"Gateway permissions {key} must be a mapping")
            self.policy = policy

    def roles(self, uid: int, gid: int) -> list[str]:
        if self.policy is None:
            return ["admin"]
        import grp
        import pwd
        groups = {str(gid)}
        try:
            groups.add(grp.getgrgid(gid).gr_name)
            user = pwd.getpwuid(uid)
            for group_id in os.getgrouplist(user.pw_name, gid):
                groups.add(str(group_id))
                try:
                    groups.add(grp.getgrgid(group_id).gr_name)
                except KeyError:
                    continue
        except KeyError:
            pass
        values = [self.policy.get("default", []), self.policy.get("users", {}).get(str(uid), [])]
        values.extend(value for group, value in self.policy.get("groups", {}).items() if group in groups)
        if any(not isinstance(value, list) or not all(isinstance(role, str) for role in value)
               for value in values):
            raise ManagementError(503, "Gateway permission roles must be lists of strings")
        return list({role for value in values for role in value})
