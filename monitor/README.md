# imago-monitor

Monitors Azure VMs spread across **multiple Azure AD tenants and
subscriptions** and a configured Linux systemd service running on each of
them. The code default is `imago`; this repository's production deployment
uses `imago`.

## Engineering documentation

The focused engineering guides separate policy, runtime structure, state
transitions, and operations:

- [Documentation index](docs/README.md): reading order, terminology, and
  authoritative source map
- [Design](docs/design.md): goals, safety invariants, retry policy, and
  containment decisions
- [Architecture](docs/architecture.md): components, identity, networking,
  state backends, and trust boundaries
- [Core flow](docs/core-flow.md): per-poll VM and service state machines
- [Operations](docs/operations.md): deployment verification, incident
  response, reset procedures, and rollback

Use [Azure Functions deployment](AZURE_FUNCTION_DEPLOYMENT.md) for the complete
provisioning procedure and [Device-code setup](DEVICE_CODE_SETUP.md) for
multi-account interactive authentication.

## What it does

1. **VM power monitoring** — if a monitored VM is stopped/deallocated
   (whether by Azure itself, a spot eviction, or manually), the monitor
   starts it again automatically — *but only if it still has pending work*
   (see `job_check` below). VMs with no pending work are left stopped. A VM
   under **recovery lockout** is never auto-started, even when `job_check` is
   `always`.
   - Before a job-gated start, the monitor durably records a start intent.
     Azure Spot-capacity failures such as `OverconstrainedAllocationRequest`,
     transient ARM failures, and indeterminate timeouts remain pending and are
     retried with capped backoff: 15 minutes after the first failure, then 30
     minutes for later failures by default. Health polls may remain more
     frequent. This remains safe even when the failed allocation temporarily
     leaves Azure reporting no power state or `PowerState/unknown`.
   - An unrelated unknown power state without that durable intent remains
     fail-closed and never causes a start.
2. **Two-layer service recovery** — on every running VM, the monitor uses
   Azure **RunCommand** (no SSH needed) to run `systemctl is-active` for the
   configured service.
    - Guest systemd owns fast local recovery. The `imago` installer retries a
     failed service up to five starts in five minutes, with 30 seconds between
     starts.
   - When Azure later observes terminal **failed**, it durably reserves the
     incident's single cloud recovery, clears systemd's start limiter, and
     queues one non-blocking restart. Recovery is verified on later polls.
   - **active** clears the incident. A second terminal **failed**, or remaining
     in another known non-active state for `recovery_timeout_seconds`, creates
     a durable lockout **before** the VM is deallocated.
   - **unknown** service status is never treated as application failure and
     never causes restart, lockout, or deallocation.
   - If **active**: the monitor additionally runs the `work_check` hook to
     confirm the service is *really* doing useful work, not just sitting idle in
     an "active" state. If it is **not** actually working, the VM is
     stopped **and permanently disabled** — it will never be auto-started
     again until an operator clears the flag (with `admin_cli.py` for local
     state or the management API for Function Blob state).

The cloud recovery is deliberately **at most once per incident**. The grant is
saved before RunCommand is issued. If the process exits or Azure cannot confirm
the command outcome, the grant remains consumed rather than risking a duplicate
restart. This is the fail-safe choice for a distributed side effect.

```mermaid
stateDiagram-v2
    [*] --> Healthy
    Healthy: service active; incident clear
    Healthy --> LocalRetries: service exits unsuccessfully
    LocalRetries: systemd retries locally\n5 starts / 5 minutes
    LocalRetries --> Healthy: local retry succeeds
    LocalRetries --> TerminalFailed: start limit exhausted
    TerminalFailed --> CloudRecovery: persist one-recovery grant\nreset-failed + non-blocking restart
    CloudRecovery --> Healthy: active
    CloudRecovery --> Waiting: known non-active state
    Waiting --> Healthy: active
    Waiting --> Locked: recovery timeout
    CloudRecovery --> Locked: failed again
    CloudRecovery --> CloudRecovery: unknown / no destructive action
    Waiting --> Waiting: unknown / no destructive action
    Locked: durable recovery lockout
    Locked --> Deallocated: persist lockout, then deallocate
    Deallocated --> Deallocated: job_check bypassed
    Deallocated --> Healthy: operator reset and subsequent recovery/start
```

## Why hooks instead of hard-coded logic?

"Does imago have pending work?" and "is imago really working?" are specific
to your job queue / application internals, which weren't specified. Rather
than guess and hard-code the wrong thing, both checks are **pluggable** via
`config.yaml` (see `hooks/__init__.py`):

| Hook         | Types available                          | Where it runs |
|--------------|-------------------------------------------|----------------|
| `job_check`  | `always`, `file`, `http`                  | `file`/`http` on the monitor host |
| `work_check` | `systemd_only`, `command`, `log_activity` | `command`/`log_activity` on the VM via RunCommand |

Defaults (`always` / `systemd_only`) keep the monitor functional out of the
box, but **you should customize these two hooks** to reflect how imago
actually reports job/work status (e.g. a CLI command, a log file, or a
queue API) — see comments in `config.example.yaml`.

Set `monitor_service: false` on a VM for power-only monitoring. The monitor
will start that VM whenever `job_check` reports pending work, but will not
inspect, restart, or stop its guest service. Every VM still lists its
`services`; they are the units the operator can re-enable through the API.

Each VM lists the systemd units to watch under `services`, each with its own
`work_check`:

```yaml
services:
  - name: renderer
    work_check:
      type: systemd_only
  - name: renderer-api
    work_check:
      type: systemd_only
```

Each service has an independent durable recovery incident. A terminal failure
or recovery timeout in any critical service creates the aggregate VM lockout
and deallocates the VM. Operator recovery resets clear all service incidents.

## Automatic queue-empty shutdown

The optional AgentOS queue watcher can stop monitoring and deallocate VMs
after their pending prompt queues are confirmed empty. It coordinates with
the scheduled prompt distributor and both monitor control planes. See
[queue-empty shutdown](docs/queue-empty-shutdown.md) for conditions,
recovery behavior, and operations.

## Azure Function management API

The Azure Function exposes Function-key-protected runtime controls without
modifying `IMAGO_MONITOR_CONFIG_JSON`. Configuration remains deployment-owned;
operator controls are stored separately in `monitor-state/control.json` with
ETag concurrency protection.

| API control mode | Behavior |
| --- | --- |
| `managed` | Normal configured power and service policy |
| `observe` | Read power/service/work state, but never start, restart, stop, clear recovery, or create containment |
| `suspended` | Skip all monitoring and auto-start; optionally apply one deallocation before becoming quiet |

The API routes are:

- `GET /api/v1/vms` — configured VM identities, controls, and cached state;
- `PUT /api/v1/vms/{name}/control` — set `managed`, `observe`, or `suspended`;
- `PUT /api/v1/vms/{name}/services` — atomically replace the monitored service set;
- `PUT /api/v1/vms/{name}/services/{service}` — add or enable a monitored service;
- `DELETE /api/v1/vms/{name}/services/{service}` — disable that service check;
- `POST /api/v1/vms/{name}/unlock-recovery` — clear service-recovery lockout;
- `POST /api/v1/vms/{name}/enable` — also clear permanent disable.
- `POST /api/v1/vms/{name}/commands` — queue an allowlisted guest action;
  `GET /api/v1/commands` and `GET`/`DELETE /api/v1/commands/{id}` inspect or cancel it.
- `POST /api/v1/notifications/test` — send an optional notification test.

Service controls are durable and do not change the VM's power policy. New
services use a `systemd_only` work check; configured services retain their
original checks. `GET /vms` reports effective services and the separate
deployment-configured services. Updates apply on the next timer cycle. The
[unified management gateway](docs/unified-management.md) exposes the same
controls for local and Function-owned VMs without moving their credentials.
Both share the same management implementation and operation permissions; see
the gateway guide for local UID/group roles and optional Entra app roles.

Use the host or function key in the `x-functions-key` header; do not put it in
URLs or logs. A reason is required for `suspended` and optional for `observe`
or `managed`. To stop a VM and then leave it unmonitored, set:

```json
{
  "mode": "suspended",
  "desired_power": "deallocated",
  "reason": "Planned maintenance"
}
```

The control is durable before the timer executes the power action. A failed
deallocation remains pending; a successful action is acknowledged in runtime
state and is not repeated for the same control generation. A stopped but still
allocated VM is explicitly deallocated; only `PowerState/deallocated` already
satisfies the request. Resuming with
`managed` deliberately does not clear recovery lockout or permanent disable.
See [Azure Functions deployment](AZURE_FUNCTION_DEPLOYMENT.md) for commands and
security guidance.

API `observe` is stricter than configured `observe_only: true`. The latter is
a commissioning mode that may still perform a job-gated
start. API `observe` suppresses starts as well.

## Setup

From the monorepo root, create and activate the shared development environment:

```powershell
.\setup-dev.ps1
.\.venv\Scripts\Activate.ps1
Set-Location monitor
Copy-Item config.example.yaml config.yaml
```

On Linux or in a standalone monitor checkout, a dedicated environment remains
supported:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp config.example.yaml config.yaml
# edit config.yaml: add your tenants (credentials:) and VMs (vms:)
```

### Install the guest service recovery policy

The Azure state machine assumes guest retries are bounded. In this monorepo,
`../app/deploy/install-imago-service.sh` is the single source of truth for
the `imago` unit and its local recovery policy. Install or update the guest
application from the repository root:

```bash
cd app
sudo deploy/install-imago-service.sh
sudo systemctl show imago.service \
  -p Restart -p RestartUSec -p StartLimitIntervalUSec \
  -p StartLimitBurst -p OnFailure
```

Expected effective values are `Restart=on-failure`, `RestartUSec=30s`,
`StartLimitIntervalUSec=5min`, `StartLimitBurst=5`, and an empty `OnFailure`.
The base unit owns this policy, so subsequent application deployments cannot
silently restore unlimited retries.

The rate limit is intentionally a systemd policy, not an Azure counter. Azure
polling is slower and more expensive, and resetting systemd repeatedly from the
cloud would create a new local retry burst each time.

### Azure permissions & authentication (multi-tenant, multi-user)

Since your VMs live in different tenants that may be managed by different
user accounts, each tenant's `credentials:` entry picks its own `auth_type`:

| auth_type       | Use when...                                                                 |
|-----------------|------------------------------------------------------------------------------|
| `client_secret` | You can create an App Registration + service principal in that tenant (recommended, fully unattended). |
| `certificate`   | Same as above but using a client certificate instead of a secret. |
| `device_code`   | You only have a personal/work (e.g. guest/B2B) user login for that tenant and can't create app registrations. Sign in once interactively via the printed device-code URL; the token is cached locally and silently refreshed afterwards. |
| `azure_cli`     | You already manage that tenant via `az login --tenant <id>` on this host; the monitor reuses that session. |
| `managed_identity` | The monitor runs on an Azure resource in the same tenant. This is the preferred secret-free option when user/device authentication is blocked. |

Whichever mode you use, the signed-in identity (service principal or user)
needs **Virtual Machine Contributor** (or equivalent: start/stop/deallocate
+ RunCommand) on each subscription/resource group containing monitored
VMs — grant it per-tenant, since RBAC assignments don't cross tenants.

For `device_code` / `azure_cli` tenants, complete the interactive sign-in
once (run `python monitor.py --once` manually, or `az login --tenant <id>`)
before enabling the systemd service, since the daemon itself has no
terminal to prompt on.

For several device-code accounts, follow
[Multi-account device-code setup](DEVICE_CODE_SETUP.md). It includes a safe
authentication-only command that does not process or change any VM.

Store `client_secret` / `certificate_password` values as environment
variables referenced from `config.yaml` via `${VAR_NAME}` — never commit
secrets to the YAML file.

```bash
export IMAGO_TENANT_A_SECRET="..."
```

### Managed identity deployment

Managed identities are tenant-bound. Run a separate monitor instance in each
tenant whose VMs it manages; one identity cannot directly manage VMs in
several unrelated tenants.

The smallest change to the current daemon is an Azure Linux VM in the target
tenant:

1. Enable its system-assigned managed identity.
2. Grant that identity **Virtual Machine Contributor** on only the resource
   groups containing monitored VMs.
3. Install this monitor on the VM and use:

   ```yaml
   credentials:
     local-tenant:
       auth_type: managed_identity
   ```

4. Reference `local-tenant` from each VM in that tenant.

For a user-assigned managed identity, attach it to the compute host and select
it explicitly:

```yaml
credentials:
  local-tenant:
    auth_type: managed_identity
    client_id: "USER-ASSIGNED-MANAGED-IDENTITY-CLIENT-ID"
```

An unmanaged Linux VM is acceptable here: managed identity obtains workload
tokens from Azure without device code, user MFA, or Intune enrollment.

Azure Container Apps can also host the daemon with managed identity, but mount
persistent storage for `global.state_file` and keep one replica to avoid
concurrent state writers. Azure Automation or scheduled Container Apps Jobs
require adapting state storage and execution cadence, so they are not
drop-in replacements for the current long-running daemon.

For a serverless timer-triggered deployment with Blob-backed state, follow
[Azure Functions deployment](AZURE_FUNCTION_DEPLOYMENT.md). The template
creates a Flex Consumption Function, its required Storage account and
containers, governance-compatible private networking, managed-identity RBAC,
and VM resource-group RBAC. It does not create Log Analytics or Application
Insights. Storage public network access, shared keys, and anonymous Blob access
remain disabled; the Function reaches Blob, Queue, and Table services through
private endpoints. The default monitor cadence is ten minutes. Native
deployment scripts are provided for PowerShell (`infra/deploy.ps1`) and Bash
(`infra/deploy.sh`), and the Function configuration example includes two VMs.

### Run

```bash
# one-off test cycle
python monitor.py --config config.yaml --once

# continuous
python monitor.py --config config.yaml
```

### Install as a systemd service (monitor itself)

```bash
sudo mkdir -p /opt/imago-monitor /etc/imago-monitor \
  /var/lib/imago-monitor/commands /var/log/imago-monitor
sudo cp -r . /opt/imago-monitor
sudo useradd --system --home-dir /var/lib/imago-monitor --shell /usr/sbin/nologin imagomonitor || true
sudo chown -R imagomonitor:imagomonitor /opt/imago-monitor /var/lib/imago-monitor /var/log/imago-monitor
sudo install -m 640 -o root -g imagomonitor config.yaml /etc/imago-monitor/config.yaml

# put secrets in /etc/imago-monitor/secrets.env, e.g.:
#   IMAGO_TENANT_A_SECRET=xxxx
#   IMAGO_TENANT_B_SECRET=yyyy
# This file is optional for device-code-only configurations.
sudo touch /etc/imago-monitor/secrets.env
sudo chmod 600 /etc/imago-monitor/secrets.env

sudo cp systemd/imago-monitor.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now imago-monitor
sudo journalctl -u imago-monitor -f
```

If an existing installation stored state under `/var/lib/monitor`, stop the
service and move that state and command directory to `/var/lib/imago-monitor`,
or explicitly retain the existing paths in `config.yaml`, before restarting.
The operator CLI must point at the same state and command directories.

## Operator CLI

`admin_cli.py` operates on the local JSON state backend. For an Azure Function
using Blob state, use the Function-key-protected management API described
above instead.

```bash
# Show current per-VM recovery, lockout, and disable state
sudo -u imagomonitor -H /opt/imago-monitor/venv/bin/python \
  /opt/imago-monitor/admin_cli.py list

# Clear only the service-recovery incident and lockout
sudo -u imagomonitor -H /opt/imago-monitor/venv/bin/python \
  /opt/imago-monitor/admin_cli.py unlock-recovery vm1

# Clear permanently_disabled and the service-recovery lockout
sudo -u imagomonitor -H /opt/imago-monitor/venv/bin/python \
  /opt/imago-monitor/admin_cli.py enable vm1

# Queue a reviewed guest action; it runs instead of the VM's next service probe
sudo -u imagomonitor -H /opt/imago-monitor/venv/bin/python \
  /opt/imago-monitor/admin_cli.py command submit vm1 inspect-imago \
  --reason "diagnose unhealthy service"

# Service actions on a multi-service VM require an explicit target
sudo -u imagomonitor -H /opt/imago-monitor/venv/bin/python \
  /opt/imago-monitor/admin_cli.py command submit vm1 service-status \
  --service renderer-api --reason "inspect API state"

# Inspect, list, or cancel a still-pending command
sudo -u imagomonitor -H /opt/imago-monitor/venv/bin/python \
  /opt/imago-monitor/admin_cli.py command status COMMAND_ID
sudo -u imagomonitor -H /opt/imago-monitor/venv/bin/python \
  /opt/imago-monitor/admin_cli.py command list --vm vm1
sudo -u imagomonitor -H /opt/imago-monitor/venv/bin/python \
  /opt/imago-monitor/admin_cli.py command cancel COMMAND_ID
```

The CLI generates an idempotency key when none is supplied. For submissions
that may be retried, provide and retain an explicit `--idempotency-key`, then
reuse it if the first attempt's outcome is uncertain.

Built-in actions are `service-status`, `service-restart`,
`system-summary`, `gpu-summary`, and `process-summary`. Service actions safely
target one of the VM's configured `services` (required when the VM has more
than one), so the same names work for any monitored systemd service. Optional static scripts can also be defined under
top-level `guest_actions`. Every action must be explicitly enabled per VM with
`allowed_guest_actions`, and requests cannot provide shell text.

Commands require a running VM, are durably marked `dispatching` before
RunCommand, and are never automatically repeated after an indeterminate
outcome. Only one pending command is processed per VM per cycle; its normal
service probe is skipped for that cycle. An overlapping monitor cycle leaves an
in-flight command alone and skips that VM until the action timeout plus a
two-minute completion grace has elapsed; only then can an abandoned dispatch
become `indeterminate`. Terminal command records are retained
for `global.command_retention_seconds` (seven days by default). To keep the
structured result frame inside Azure RunCommand's response cap, standard output
is captured up to 2 KiB and standard error up to 1 KiB; each stream includes an
explicit truncation flag. Record validation retains a 32 KiB defense-in-depth
limit.

Operator `observe` mode rejects queued guest actions to preserve its strict
read-only contract. `suspended` mode without a deallocation request still
permits explicit guest actions for maintenance; a pending suspended
deallocation rejects them.

The Function deployment exposes equivalent Function-key-protected routes:

```text
POST   /api/v1/vms/{name}/commands
GET    /api/v1/commands?vm={name}
GET    /api/v1/commands/{command_id}
DELETE /api/v1/commands/{command_id}
```

Submit JSON such as
`{"action":"service-status","service":"renderer-api","reason":"diagnose"}`.
The `service` field is required for service actions on multi-service VMs and
omitted for host-wide actions.
`POST` requests must include an `Idempotency-Key` header. Reusing a key with
the same command returns the existing record; reusing it for a different
command returns HTTP 409.
Submission returns `202`; execution occurs no
later than the next timer invocation.

For Blob-backed production state, fix the underlying service first and call
`POST /api/v1/vms/{name}/unlock-recovery`. Use the `enable` route when
permanent disable must also be cleared. An API control set to `observe` or
`suspended` remains in that mode after either reset.

The deployment-driven `recovery_reset_token` remains available as a fallback.
Add or change it on only the affected VM and redeploy:

```yaml
vms:
  - name: vm1
    recovery_reset_token: "generation-2"
```

A token is an operator-controlled generation, not a secret. The monitor stores
its SHA-256 hash. A changed value atomically clears the incident and lockout
before power decisions; reusing the same value cannot clear a later incident.
Use a new generation for every deliberate reset. If `job_check` reports work,
a stopped VM may be started in the same poll that applies the changed token.

## State file

The configured local JSON file, or the Function's Blob state, holds
`{"schema_version": 1, "vms": {...}}`. Each VM record carries every one of
these fields, and each service incident every one of its fields; a record
missing a field, or a document of another version, stops the monitor:

- `service_states` — independent recovery incidents keyed by systemd unit.
  Each records `cloud_recovery_issued` (the incident's single cloud recovery is
  consumed), `recovery_started_at` (Unix timestamp used for recovery timeout
  evaluation), and the service's own lockout.
- `recovery_lockout` and `recovery_lockout_reason` — block auto-start and record
  why containment occurred.
- `recovery_reset_token_hash` — last operator reset generation applied.
- `permanently_disabled` and `disabled_reason` — active-but-idle containment.
- `last_power_state` and `stopped_by_monitor` — power-state bookkeeping.
- `start_retry_pending`, `start_retry_attempts`, and
  `start_retry_last_attempt_at` — durable job-gated start intent and cadence.
- `start_retry_error_code` and `start_retry_error_message` — most recent
  retryable start failure, such as unavailable Spot capacity.
- `control_generation_applied`, `control_mode_applied`, and
  `control_applied_at` — acknowledgement of the latest runtime control applied
  by the timer.
Incident fields survive monitor and Function restarts. `active` clears the
incident fields but deliberately preserves `recovery_reset_token_hash` so one
token cannot be replayed against a future lockout.

## Failure safety

- Configuration is validated before Azure clients are created. Missing
  credentials, duplicate VM names or Azure targets, invalid hooks, unsafe
  service names, and invalid numeric settings stop startup with a clear error.
- Authentication, Azure API, RunCommand, HTTP, and timeout failures are logged
  without being interpreted as proof that a healthy VM should be stopped.
- An unavailable `work_check` is treated as indeterminate, so the monitor
  leaves the VM unchanged instead of permanently disabling it.
- The one cloud-recovery grant is durably saved before RunCommand. If that save
  fails, no restart command is sent. An unconfirmed RunCommand leaves the grant
  consumed so a later invocation cannot duplicate the side effect.
- Recovery lockout is durably saved before deallocation. If the save fails, no
  stop call is made. If deallocation fails after the save, each later poll
  retries deallocation while preserving the lockout.
- A stopped, locked VM bypasses `job_check`; `job_check: always` therefore
  cannot create a start/deallocate loop.
- `unknown` service state and unavailable Azure control-plane data never cause
  destructive action. Known transitional states are allowed until
  `recovery_timeout_seconds` after the cloud recovery grant.
- Corrupt or unwritable state stops the monitor rather than silently discarding
  safety flags or continuing without durable state.
- Blob state updates use ETags and fail closed on concurrent modification.
- The Function loads and validates `control.json` before beginning a timer
  cycle. Unavailable or malformed control prevents VM actions rather than
  silently falling back to managed mode. A missing Blob is the initial empty
  control state and is created by the first API update.
- Unknown and transitional VM power states do not trigger service or power
  operations unless an earlier job-gated start left a durable, retryable start
  intent. That narrow case may reissue the idempotent start after the capped
  backoff derived from `start_retry_interval_seconds` and
  `start_retry_max_interval_seconds`; lockout, permanent disable, and a
  cleared `job_check` still block it.

Run the exception-path regression tests with:

```bash
python -m unittest discover -s tests -v
```

## Notes / assumptions made

- VMs are assumed Linux (uses `RunShellScript` / `systemctl`). For Windows
  VMs, switch `command_id` to `RunPowerShellScript` and adjust the health
  check commands in `monitor.py` / `hooks/__init__.py` (`Get-Service`
  instead of `systemctl`).
- Azure RunCommand is used instead of SSH so no inbound network access is
  required to the VMs and it works uniformly across tenants — this does
  require the VM Agent to be running.
- "Unexpected shutdown" vs. "monitor-initiated stop" is tracked via the
  `stopped_by_monitor` state flag so the two aren't confused: a stop caused
  by the failed-restart or not-really-working paths won't immediately
  re-trigger a "start" purely because the VM is off — it goes through the
  same `job_check` / `permanently_disabled` gating as any other stop.
