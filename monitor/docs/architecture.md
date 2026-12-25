# Architecture

## System context

`imago-monitor` is a control-plane service. It reads Azure VM state, executes
Linux commands through Azure VM RunCommand, and persists enough policy state to
make later invocations safe.

```mermaid
flowchart LR
    Queue[Job or queue signal] --> Hooks[job_check / work_check]
    Timer[Azure timer or daemon loop] --> Monitor[monitor.run_once]
    Config[Validated configuration] --> Monitor
    Operator[Operator with Function key] --> API[HTTP management routes]
    API --> Control[(control.json)]
    Control --> Monitor
    API --> Commands[(commands/*.json)]
    Commands --> Monitor
    State[(Local JSON or Azure Blob state)] <--> Monitor
    Monitor --> Cache[TenantCredentialCache]
    Cache --> ARM[Azure Compute control plane]
    ARM --> VM[Linux worker VM]
    VM --> Agent[Azure VM Agent]
    Agent --> Systemd[Configured systemd service]
    Hooks --> Monitor
```

The monitor never connects to guest SSH. Power operations and RunCommand use
Azure Resource Manager through `azure-mgmt-compute`.

## Execution topologies

### Long-running daemon

`monitor.py` loads YAML configuration, creates a local `StateStore`, and calls
`run_once` repeatedly. It sleeps for the remainder of
`poll_interval_seconds` after each cycle. SIGTERM and SIGINT stop the process
after the current cycle.

This mode supports all credential types and stores state in an atomically
replaced JSON file. One process must own that file.

### Azure Function timer

`function_app.py` defines `monitor_timer` with the schedule in
`IMAGO_MONITOR_SCHEDULE`. Each invocation:

1. parses `IMAGO_MONITOR_CONFIG_JSON`;
2. validates it with the same validator as the daemon;
3. creates a managed-identity `BlobStateStore`;
4. loads and validates the separate managed-identity `BlobControlStore`; and
5. calls `run_once` with one immutable control snapshot.

The same Function app exposes HTTP routes (Function key by default, optionally
Entra-authenticated) for listing
cached status, changing per-VM control, unlocking recovery, and enabling a
permanently disabled VM. HTTP handlers do not perform Azure VM actions. A
control update takes effect through the timer, preserving one action owner.
Guest command routes follow the same rule: they persist a reviewed action
request, and the timer executes at most one command per VM before that VM's
normal service probe.

The module-level `TenantCredentialCache` may be reused by warm Function worker
processes. Durable decisions do not depend on process reuse.

The production template uses Python 3.12 on Azure Functions Flex Consumption.
The default NCRONTAB schedule is every ten minutes, while VM start retry
cadence is independently controlled by elapsed wall-clock time.

## Runtime components

| Component | Responsibility |
| --- | --- |
| `monitor.py` | Validation, poll orchestration, recovery and power policy |
| `azure_client.py` | Credentials, Compute clients, power state, start/stop, RunCommand |
| `hooks/__init__.py` | Pending-work and useful-work decisions |
| `state_store.py` | State schema, thread-safe base behavior, local JSON backend |
| `blob_state_store.py` | Blob loading, ETag-protected saves, concurrency rejection |
| `control_store.py` | Control schema, validation, ETag-protected Blob updates |
| `command_store.py` | Guest command schema and atomic local file backend |
| `blob_command_store.py` | Per-command Blob backend with conditional updates |
| `function_app.py` | Azure timer and key-protected HTTP entry points |
| `management.py` | Shared management operations and error/response contract |
| `management_auth.py` | Shared operation permissions and local/Entra role mapping |
| `unified_gateway.py` | Unix gateway and VM-owner routing |
| `admin_cli.py` | Local-state inspection and explicit operator resets |
| `infra/main.bicep` | Flex Function, private Storage, networking, identity, and RBAC |
| `infra/deploy.ps1`, `infra/deploy.sh` | Validation, infrastructure update, package build, publication |

## Poll concurrency

`run_once` processes independent VMs in a `ThreadPoolExecutor`. Worker count is
the smaller of configured `max_concurrent_vms` and inventory size. The default
maximum is four.

A state-store lock serializes in-process reads and writes. For the Function
backend, every update serializes and writes the complete state object with the
last known ETag. This protects threads within one invocation and rejects an
independent writer that changed the Blob.

`control.json` is a separate document. Management requests are its only
writers; timer invocations load it read-only before creating the VM worker
pool. Competing control requests use its own ETag and return conflict rather
than overwriting each other. State and control writes therefore do not contend
under normal operation.

Each guest command is stored independently. Local service deployments use one
atomically replaced JSON file per command; Function deployments use one Blob
per command with ETag-conditional lifecycle updates. The action owner writes
`dispatching` before RunCommand, so a crash cannot cause automatic replay.
Schema 2 command records bind both the operator-facing alias and the normalized
Azure VM resource ID. Dispatch resolves the immutable resource ID, so alias
renames remain safe and mismatched pending records fail closed.
Built-in actions cover structured service status, restart, and bounded host/
GPU/process diagnostics. Service actions derive the already validated per-VM
systemd unit; API callers cannot supply service names or shell fragments.

A `StateStoreError` escapes `run_once` and fails the cycle. Other exceptions are
logged per VM so one unrelated VM failure does not prevent processing the
remaining inventory.

## Azure client and identity model

`TenantCredentialCache` caches credentials by configured credential name and
Compute clients by `(credential name, subscription ID)`. Supported
authentication types are:

- client secret;
- client certificate;
- persisted device code;
- Azure CLI session; and
- system- or user-assigned managed identity.

A Function deployment uses its system-assigned identity. Managed identities
are tenant-bound, so the supported topology is one Function App per Microsoft
Entra tenant. That identity can manage VMs in several subscriptions and
resource groups in the same tenant when RBAC is assigned at each required
scope.

The required VM permission is `Virtual Machine Contributor` or an equivalent
custom role that permits instance view, start, stop/deallocate, and RunCommand.

## Azure Function infrastructure

`infra/main.bicep` creates:

- a Flex Consumption plan;
- a Linux Python 3.12 Function App with a system-assigned identity;
- a StorageV2 account;
- deployment and monitor-state Blob containers;
- a delegated Function integration subnet;
- a separate private-endpoint subnet;
- Blob, Queue, and Table private endpoints and private DNS zones;
- identity-based Storage data roles;
- an Azure Communication Services email service with an Azure-managed sender
  domain for containment alerts, owned by the Function identity; and
- VM Contributor assignments for unique configured resource-group scopes.

```mermaid
flowchart TB
    subgraph FunctionRG[Function resource group]
        Flex[Flex Consumption Function\nPython 3.12]
        MI[System-assigned identity]
        VNet[Dedicated VNet]
        Storage[(Private Storage account)]
        Blob[(monitor-state/state.json)]
        Control[(monitor-state/control.json)]
        Flex --- MI
        Flex --> VNet
        VNet --> Storage
        Storage --> Blob
        Storage --> Control
    end

    subgraph Tenant[Same Microsoft Entra tenant]
        RG1[VM resource group A]
        RG2[VM resource group B]
    end

    MI -->|Storage Blob Owner\nQueue/Table Contributor| Storage
    MI -->|VM Contributor| RG1
    MI -->|VM Contributor| RG2
```

Storage public network access, shared-key access, and anonymous Blob access are
disabled. Function host storage, deployment package access, timer locks, and
monitor state all use Microsoft Entra authorization. Outbound Storage traffic
uses VNet integration, private endpoints, and private DNS.

The template intentionally does not create Application Insights or Log
Analytics. Platform metrics remain available, but retained application traces
require an explicitly added telemetry sink.

## Durable state model

Each VM's normalized Azure resource ID is its top-level state key, so
display-name changes retain containment state. A VM seen for the first time
starts from these defaults:

| Field | Meaning |
| --- | --- |
| `recovery_lockout` | Auto-start is blocked and containment is active |
| `recovery_lockout_reason` | Operator-facing containment explanation |
| `recovery_reset_token_hash` | SHA-256 of the last applied reset generation |
| `permanently_disabled` | Useful-work failure blocks future auto-start |
| `disabled_reason` | Operator-facing permanent-disable explanation |
| `last_power_state` | Last recorded Azure power state |
| `stopped_by_monitor` | Distinguishes monitor stops from unexpected stops |
| `start_retry_pending` | A job-approved start may be retried |
| `start_retry_attempts` | Number of starts attempted for the current intent |
| `start_retry_last_attempt_at` | Unix timestamp of the latest attempt |
| `start_retry_error_code` | Latest retryable Azure failure code |
| `start_retry_error_message` | Truncated latest retryable failure message |
| `control_generation_applied` | Last runtime-control generation completed |
| `control_mode_applied` | Mode associated with that acknowledgement |
| `control_applied_at` | Unix timestamp of acknowledgement |
| `service_states` | Per-systemd-unit recovery incidents |

Each `service_states` entry records `cloud_recovery_issued` (the incident's one
cloud recovery is consumed), `recovery_started_at` (Unix timestamp for known
non-active timeout evaluation), and that service's `recovery_lockout` and
`recovery_lockout_reason`.

Service-recovery fields and VM-start-retry fields are separate. A successful
service recovery does not imply anything about a future allocation failure,
and a successful VM start clears start intent without manufacturing a service
recovery.

Every VM lists its systemd units under `services` and stores independent
incidents in `service_states`; any terminal service incident also sets the
aggregate VM lockout before deallocation. This keeps power containment unambiguous while allowing healthy
services to clear only their own incidents.

## State backends

Both backends store `{"schema_version": 1, "vms": {...}}` keyed by the
normalized Azure resource ID. The reader accepts only that version and complete
records: every VM record has every field in the table above and every
`service_states` entry has all four incident fields. A VM without a record
starts from the defaults; a service without an entry has no incident.

### Local JSON

`StateStore` creates the parent directory, rejects malformed JSON, other
versions, and incomplete or unknown fields, writes to a temporary file, flushes
and fsyncs it, then atomically replaces the configured state file.

### Azure Blob

`BlobStateStore` loads the state Blob and records its ETag. It creates a missing
Blob with `overwrite=False`, or updates an existing Blob with
`IfNotModified`. Resource-exists and resource-modified responses become
`StateStoreError`, preventing two writers from silently overwriting decisions.

### Operator control Blob

`BlobControlStore` stores schema version 1 with explicit controls keyed by the
same normalized Azure resource IDs used by runtime state. Configured VM names
resolve to those IDs. Each record
contains mode, optional desired power, reason, monotonically increasing
generation, request timestamp, and caller identity when supplied by platform
authentication. Conflicting controls fail closed.

No record implies `managed` generation 0. `suspended` requires a reason and is
the only mode that accepts `desired_power: deallocated`. Repeating an identical
request is idempotent and does not create a new generation. The first update
creates the Blob with `overwrite=false`; later updates use `IfNotModified`.

## Hook boundary

`job_check` and `work_check` are policy adapters, not separate processes.
Depending on type, they execute either on the monitor host or through
RunCommand:

| Hook type | Execution location | Failure interpretation |
| --- | --- | --- |
| `job_check: always` | Monitor process | Pending work |
| `job_check: file` | Monitor host | No job if file is absent |
| `job_check: http` | Monitor host | No job on request failure/non-2xx |
| `work_check: systemd_only` | Existing service observation | Working only when active |
| `work_check: command` | VM through RunCommand | Nonzero exit means not working; unconfirmed status is indeterminate |
| `work_check: log_activity` | VM through RunCommand | Indeterminate if file/time cannot be read |

This asymmetry is intentional: uncertainty suppresses VM start in the first
case and suppresses VM shutdown in the second.

## Configuration boundary

Validation occurs before Azure clients are used. It rejects invalid numeric
intervals, maximum retry below initial retry, malformed hooks, duplicate VM
display names or Azure resource targets, unknown credential references, unsafe
systemd unit names, and invalid observation/reset values. It also rejects
unknown `global` settings and credentials without an `auth_type`, and fills
every omitted `global` setting from one table of defaults.

Function configuration is stored in an app setting and should contain resource
identifiers and non-secret hook definitions only. Client secrets belong in
environment variables or a secret manager; the managed-identity Function path
needs no application credential secret.

Runtime controls do not modify configuration. The API accepts only the narrow
mode, desired-power, and reason schema for VMs already present in configuration;
it cannot add subscriptions, grant RBAC, change hooks, or alter credentials.

## Platform limits

- `host.json` allows a 30-minute Function execution.
- Azure RunCommand calls can take up to their configured timeout and may
  serialize at the VM agent; short ARM conflicts are retried twice with a
  10-second delay.
- Large inventories should tune `max_concurrent_vms` or split into several
  Function Apps without sharing one state Blob.
- Spot allocation remains an Azure capacity decision; retry policy reduces
  request frequency but cannot guarantee capacity.
