# imago-monitor engineering documentation

These documents describe the current Azure VM monitoring and recovery system.
They are organized by question rather than by source file so a reader can move
from policy to implementation and operations without reconstructing the state
machine from code.

| Document | Primary question | Recommended audience |
| --- | --- | --- |
| [Design](design.md) | Why is the monitor built this way? | Maintainers, operators, and incident responders |
| [Architecture](architecture.md) | What are the components and trust boundaries? | Maintainers and platform engineers |
| [Core flow](core-flow.md) | What happens during each poll cycle? | Maintainers, operators, and reviewers |
| [Operations](operations.md) | How is the monitor deployed, verified, and recovered? | Operators and platform engineers |

The detailed Azure provisioning procedure remains in
[Azure Functions deployment](../AZURE_FUNCTION_DEPLOYMENT.md). Multi-user
interactive authentication is covered by
[Multi-account device-code setup](../DEVICE_CODE_SETUP.md).

## Suggested reading order

1. Start with [Design](design.md) for goals, failure policy, and the reasoning
   behind durable intent and containment.
2. Read [Architecture](architecture.md) for runtime components, identity,
   storage, networking, and concurrency boundaries.
3. Follow [Core flow](core-flow.md) for the exact per-VM state machine,
   including Spot allocation backoff and service recovery.
4. Use [Operations](operations.md) for configuration, deployment checks,
   incident response, and operator reset procedures.

## Documentation conventions

- **Monitor** means either the long-running `monitor.py` process or one
  timer-triggered Azure Function invocation. Both call the same `run_once`
  state machine.
- **Guest service** means a Linux systemd unit listed under a VM's
  `services`. The configuration has no default unit; this repository
  configures the deployed unit as `imago`.
- **Cloud recovery** means the one incident-level `reset-failed` and
  non-blocking service restart issued through Azure RunCommand after bounded
  guest retries have reached terminal `failed`.
- **Recovery lockout** is durable containment that blocks auto-start and is
  persisted before deallocation.
- **Permanent disable** is the separate containment state used when a running,
  active service is conclusively not doing useful work.
- **Start intent** is the durable record written before an Azure VM start. It
  permits narrow retries after classified transient or capacity failures.

## Source of truth

The code and tests remain authoritative. In particular:

- [`monitor.py`](../monitor.py) owns configuration validation and the per-VM
  state machine.
- [`azure_client.py`](../azure_client.py) owns credentials, Azure power
  operations, RunCommand, and start-failure classification.
- [`state_store.py`](../state_store.py) defines durable per-VM state and the
  local file backend.
- [`blob_state_store.py`](../blob_state_store.py) provides optimistic
  concurrency for Azure Function state.
- [`control_store.py`](../control_store.py) validates and persists runtime
  operator controls independently from recovery state.
- [`hooks/__init__.py`](../hooks/__init__.py) defines pending-work and
  useful-work checks.
- [`function_app.py`](../function_app.py) owns timer and key-protected HTTP
  entry points.
- [`tests/test_exception_handling.py`](../tests/test_exception_handling.py)
  exercises safety and exception paths.
- [`tests/test_management_api.py`](../tests/test_management_api.py) exercises
  control storage, mode precedence, routes, and deployment packaging.

The documents describe the repository revision that contains them. When prose
and executable behavior disagree, treat the code and passing tests as the
contract and update the documentation in the same change.

- [Unified management](unified-management.md): one local interface for local and Azure Function monitor owners.
