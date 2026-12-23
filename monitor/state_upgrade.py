"""One-release upgrade of the unversioned monitor state.

The state store requires ``{"schema_version": ..., "vms": ...}``. The release
that introduced it upgrades the older unversioned document the first time a
store loads it, exactly as the old reader saw it: each VM and service record
is completed from its defaults and every stored value the monitor reads is
kept, including the operator-only latches. Remove this module, and its two
callers in ``state_store`` and ``blob_state_store``, in the next release.
"""
from __future__ import annotations

import copy
import logging
from typing import Any, Dict, Tuple

from state_store import (
    DEFAULT_VM_STATE,
    StateStoreError,
    cleared_recovery_state,
    state_document,
)

logger = logging.getLogger(__name__)


def _upgrade_vm(stored: Dict[str, Any]) -> Dict[str, Any]:
    vm = {
        key: copy.deepcopy(stored.get(key, default))
        for key, default in DEFAULT_VM_STATE.items()
    }
    services = vm["service_states"]
    if not isinstance(services, dict) or any(
        not isinstance(service, dict) for service in services.values()
    ):
        raise StateStoreError("Unversioned monitor state has an invalid service state")
    defaults = cleared_recovery_state()
    vm["service_states"] = {
        name: {key: service.get(key, default) for key, default in defaults.items()}
        for name, service in services.items()
    }
    return vm


def _check_preserved(original: Dict[str, Any], vms: Dict[str, Any]) -> None:
    """Fail unless every stored field the monitor reads kept its exact value."""
    for vm_key, stored in original.items():
        for key in set(stored) & set(DEFAULT_VM_STATE) - {"service_states"}:
            if vms[vm_key][key] != stored[key]:
                raise StateStoreError("Upgrading the monitor state changed a VM field")
        for name, service in stored.get("service_states", {}).items():
            upgraded = vms[vm_key]["service_states"][name]
            for key in set(service) & set(upgraded):
                if upgraded[key] != service[key]:
                    raise StateStoreError(
                        "Upgrading the monitor state changed a service field"
                    )


def upgrade(document: Any) -> Tuple[Any, bool]:
    """Return ``document`` in the versioned form and whether it changed.

    A versioned document is returned as it is, for the store to validate.
    """
    if not isinstance(document, dict) or "schema_version" in document:
        return document, False
    if any(
        not isinstance(vm_key, str) or not vm_key or not isinstance(stored, dict)
        for vm_key, stored in document.items()
    ):
        raise StateStoreError("Unversioned monitor state has an invalid VM state entry")
    vms = {vm_key: _upgrade_vm(stored) for vm_key, stored in document.items()}
    _check_preserved(document, vms)
    latched = sum(
        bool(vm["permanently_disabled"] or vm["recovery_lockout"]) for vm in vms.values()
    )
    logger.warning(
        "Upgraded the unversioned monitor state: %d VMs, %d with a latch kept",
        len(vms), latched,
    )
    return state_document(vms), True
