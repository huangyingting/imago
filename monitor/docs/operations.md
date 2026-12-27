# Operations

This page is the day-two runbook for configuration, deployment verification,
and incident response. For complete infrastructure creation commands and Bicep
details, use [Azure Functions deployment](guides/azure-function-deployment.md).
For behavior and action ordering, use [Core flow](core-flow.md).

## Supported operating modes

| Mode | Configuration | State | Authentication |
| --- | --- | --- | --- |
| Local/VM daemon | YAML file | Local atomic JSON | All supported credential types |
| Azure Function | JSON app setting | Private state/control Blobs | Managed identity plus Function key for HTTP API |

Use one Azure Function per Microsoft Entra tenant. It can monitor several
subscriptions and resource groups in that tenant when its identity has the
required RBAC assignments.

## Configuration checklist

Before enabling actions, confirm:

- every VM `name` is a unique operator-facing alias;
- no two entries identify the same subscription/resource-group/VM target;
- `vm_name`, resource group, and subscription identify the intended resource;
- the configured credential belongs to the correct tenant;
- each `services` entry matches an installed systemd unit (`imago` in this
  repository's normal deployment; there is no default unit);
- `job_check` represents real pending work;
- `work_check` represents useful progress, not merely process existence;
- initial start retry, maximum start retry, and recovery timeout are positive;
- maximum start retry is not below initial retry;
- commissioning VMs use `observe_only: true` until checks are verified; and
- secrets are injected through environment variables or a secret manager, not
  committed into YAML or Function settings.

Recommended production timing with a ten-minute Function schedule:

```json
{
  "poll_interval_seconds": 600,
  "start_retry_interval_seconds": 900,
  "start_retry_max_interval_seconds": 1800,
  "recovery_timeout_seconds": 900
}
```

The Function does not use `poll_interval_seconds` to schedule itself, but the
field remains part of shared configuration. Its timer is controlled by
`IMAGO_MONITOR_SCHEDULE`.

## Pre-deployment validation

From the monorepo root, use the shared Python 3.12 environment and run:

```powershell
.\setup-dev.ps1
.\.venv\Scripts\Activate.ps1
Set-Location monitor
python -m unittest discover -s tests -v
```

A production code update should also satisfy:

- no diagnostics in changed Python, JSON, YAML, or Bicep files;
- `git diff --check` reports no whitespace errors;
- `infra/main.bicep` still declares the intended Python runtime;
- `infra/deploy.ps1` and `infra/deploy.sh` both include every runtime file in
  the minimal package; and
- the Function configuration validates before infrastructure changes begin.

## Azure Function deployment

The normal deployment scripts are the source of truth because they update
infrastructure, settings, RBAC scopes, deployment-storage identity binding, and
code together. They fail the deployment if trigger discovery does not return
the timer and all ten management functions (eleven functions total):

- PowerShell: [`infra/deploy.ps1`](../infra/deploy.ps1)
- Bash: [`infra/deploy.sh`](../infra/deploy.sh)

For a code-only publication to an already-correct Flex app, the package must
still include:

- `azure_client.py`;
- `blob_command_store.py`;
- `blob_state_store.py`;
- `command_store.py`;
- `control_store.py`;
- `durability.py`;
- `file_control_store.py`;
- `function_app.py`;
- `guest_actions.py`;
- `host.json`;
- `management.py`;
- `management_auth.py`;
- `monitor.py`;
- `notifications.py`;
- `requirements.txt`;
- `service_config.py`;
- `state_store.py`; and
- `hooks/__init__.py`.

Use Azure Functions Core Tools remote build so binary dependencies match the
live Linux Python runtime. Generic App Service zip-deploy paths are not a
substitute for the Flex One Deploy flow.

## Post-deployment verification

Do not stop at a successful upload. Verify all of the following:

1. Function App state is `Running`.
2. Runtime is Python 3.12.
3. `monitor_timer` and the ten HTTP management functions are registered (eleven
  functions total) and not disabled.
4. The app setting still contains the intended VM count and inventory.
5. The timer schedule is the intended six-field NCRONTAB expression.
6. The state and control Blobs remain accessible through managed identity.
7. A later invocation updates or reads state without ETag conflict.
8. Each VM power state can be read.
9. Running VMs accept the systemd RunCommand check.
10. No VM action occurred outside configured hooks and policy.

## Containment email alerts

The production Function sends an email when a VM first enters recovery
lockout or permanent-disable containment. Azure Communication Services Email
uses the Function's managed identity; no mail password or connection string is
stored in application settings. Recipients are the required deployment input
`--notification-recipients` (`-NotificationRecipients` in PowerShell); the
GitHub workflow reads them from the `MONITOR_NOTIFICATION_RECIPIENTS` secret.

Notification marker Blobs under `notifications/` provide at-most-once delivery
attempts while a containment condition remains active. Clearing the lockout or
permanent disable removes its marker during the next timer cycle, re-arming
email for a future incident of the same type. An ambiguous provider failure
retains the marker to avoid duplicate mail. Email failures are logged and
never undo containment or block the monitor cycle.

The deployment scripts pass the recipients to the template's required
`notificationRecipients` parameter. Use comma-separated addresses (for example
`ops@example.com,oncall@example.com`) for multiple recipients. Azure
managed domains have limited sending volume, which is appropriate for these
low-frequency operational alerts.

Use `POST /api/v1/notifications/test` with a Function key for an explicit
delivery test. It sends no VM incident and does not create a deduplication
marker.
## Runtime management API

The API is protected by Azure Functions `FUNCTION` authorization unless the
deployment requires Entra authentication. Retrieve a
host key through Azure RBAC and keep it out of command history, URLs, tickets,
and logs. Send it in the `x-functions-key` header.

PowerShell example:

```powershell
$key = az functionapp keys list `
  --resource-group <resource-group> `
  --name <function-app> `
  --query 'functionKeys.default' `
  --output tsv
$headers = @{ 'x-functions-key' = $key }
$base = 'https://<function-app>.azurewebsites.net/api/v1'

Invoke-RestMethod -Headers $headers -Uri "$base/vms"
```

Suspend without changing VM power:

```powershell
$body = @{
  mode = 'suspended'
  desired_power = $null
  reason = 'Application maintenance'
} | ConvertTo-Json
Invoke-RestMethod -Method Put -Headers $headers `
  -ContentType 'application/json' -Body $body `
  -Uri "$base/vms/<vm-name>/control"
```

Suspend and request one deallocation:

```powershell
$body = @{
  mode = 'suspended'
  desired_power = 'deallocated'
  reason = 'Planned maintenance'
} | ConvertTo-Json
Invoke-RestMethod -Method Put -Headers $headers `
  -ContentType 'application/json' -Body $body `
  -Uri "$base/vms/<vm-name>/control"
```

Resume normal policy:

```powershell
$body = @{ mode = 'managed'; reason = 'Maintenance complete' } |
  ConvertTo-Json
Invoke-RestMethod -Method Put -Headers $headers `
  -ContentType 'application/json' -Body $body `
  -Uri "$base/vms/<vm-name>/control"
```

Control changes are not VM actions inside the HTTP request. They take effect no
later than the next timer invocation. `GET /vms` returns cached monitor state,
not a fresh Azure query. Confirm `control_generation_applied` equals the
requested generation before treating suspension/deallocation as complete.

Use `POST /vms/NAME/unlock-recovery` to clear only recovery containment, or
`POST /vms/NAME/enable` to also clear permanent disable. Neither route changes
the control mode. A VM that remains suspended stays suspended after reset; a VM
resumed to managed remains locked/disabled until the corresponding explicit
reset.

Concurrent control writes return HTTP 409 and should be retried after reading
current state. A reason is required for `suspended` and optional for `observe`
or `managed`. Invalid fields or combinations return 400. Storage/control
unavailability returns 503 and also prevents the timer from performing VM
actions. Function keys provide shared-secret authorization; for individual
identity attribution and revocation, deploy with
`--management-require-entra --management-client-id UUID`, which turns on App
Service Authentication and Entra app-role permissions (see
[Unified management](unified-management.md#permissions)).

A Flex publication can occasionally finish before a changed runtime has fully
propagated, resulting in an empty function list. Treat zero registered
functions as a failed verification even if the host endpoint reports
`Running`. Once runtime configuration has settled, rebuild and republish, then
verify trigger discovery again.

## Routine health checks

### Function and timer

Use Azure control-plane queries to confirm app state, runtime, and registered
functions. The Function host being `Running` is necessary but not sufficient;
the timer must also be discoverable and enabled.

### Durable state

Inspect `monitor-state/state.json` using an identity with Blob data access.
It holds `schema_version` 1 and a `vms` object with one complete record per
VM that the monitor has acted on. Pay attention to:

- `recovery_lockout` and its reason;
- `permanently_disabled` and its reason;
- each `service_states` entry's `cloud_recovery_issued` and
  `recovery_started_at`;
- `start_retry_pending`, attempts, timestamp, and error code; and
- last observed power state.

Inspect `monitor-state/control.json` for explicit runtime overrides. Do not
hand-edit it; use the API so schema validation, generation increments,
idempotency, and ETag conflict handling remain intact.

Do not hand-edit production Blob state while a Function invocation may be
running. ETag protection will reject a collision, but manual mutation can still
violate policy assumptions.

### Guest recovery policy

On every Linux worker, verify the effective systemd policy:

```bash
sudo systemctl show imago.service \
  -p Restart -p RestartUSec -p StartLimitIntervalUSec \
  -p StartLimitBurst -p OnFailure
```

The repository policy expects `Restart=on-failure`, `RestartUSec=30s`, a
five-minute start-limit interval, burst 5, and an empty `OnFailure`.

## Incident response matrix

| Observation | Meaning | Operator action |
| --- | --- | --- |
| `OverconstrainedAllocationRequest` with pending retry | Spot capacity unavailable; safe intent retained | Wait for capped backoff or change VM capacity strategy |
| Start retry absent after authorization failure | Error is not classified safe to retry | Correct RBAC/configuration, then allow a new job-gated start |
| `service_states.<unit>.cloud_recovery_issued=true` | The incident's one cloud restart is consumed | Inspect later service state; do not manually cause duplicate cloud recovery |
| `recovery_lockout=true` | Cloud recovery failed or timed out | Repair service/VM, then perform explicit reset |
| `permanently_disabled=true` | Active service conclusively failed useful-work check | Fix workload signal, then explicitly enable |
| Unknown power state without start intent | Azure state is indeterminate | Investigate Azure/VM agent; monitor intentionally does nothing |
| Unknown service state | RunCommand/status is indeterminate | Fix VM agent or command path; monitor intentionally does nothing |
| Blob ETag conflict | Another writer changed state | Identify duplicate invocation/process or manual writer before retrying |
| Corrupt state | Safety history is unreadable | Restore a known-good state backup; do not delete blindly |
| Function `Running` but no functions listed | Worker indexing/package issue | Rebuild, republish, and verify trigger registration |

## Recovery lockout procedure

### Local JSON backend

1. Diagnose and repair the guest service.
2. Inspect state with `admin_cli.py list`.
3. Clear only the service incident with `unlock-recovery VM_NAME`.
4. Use `enable VM_NAME` when permanent disable must also be cleared.
5. Run one monitored cycle and verify the result.

### Azure Function Blob backend

`admin_cli.py` does not modify the production Blob. Prefer the management API:

1. diagnose and repair the service or VM;
2. set API control to `observe` when a read-only first cycle is required;
3. call `POST /api/v1/vms/NAME/unlock-recovery`;
4. inspect cached state and subsequent timer behavior; and
5. return control to `managed` only after checks are trustworthy.

Use `POST /api/v1/vms/NAME/enable` when permanent disable must also be cleared.
The deployment-driven `recovery_reset_token` remains supported as a fallback,
but a changed token can clear lockout and allow a job-gated start in the same
poll. It is an operator generation, not a secret. Never reuse an old
generation.

Permanent disable is not cleared by `recovery_reset_token` or
`unlock-recovery`; use the explicit `enable` route.

## Spot capacity incidents

For retryable allocation failure, state records an attempt and error before the
next poll. Defaults produce:

- 15 minutes from the first failure to the second attempt;
- 30 minutes between subsequent attempts.

The ten-minute timer still observes the fleet between attempts. Do not shorten
backoff merely to make the logs more active; repeated requests do not create
capacity and increase control-plane noise.

If capacity is operationally urgent, choose an explicit infrastructure action:

- move from Spot to regular priority;
- use an available SKU or zone;
- use a capacity reservation where appropriate; or
- distribute acceptable SKUs/regions through a scheduler outside this monitor.

## Observation-only commissioning

Configured `observe_only: true` is a safety tool, not a read-only mode. It still
permits a stopped VM to start when `job_check` is true. It suppresses:

- service restart;
- recovery lockout creation;
- permanent-disable creation; and
- VM stop/deallocation actions.

Commission in this order:

1. validate identity and instance-view access;
2. validate `job_check` without unintended starts where possible;
3. validate RunCommand and exact service name;
4. validate `work_check` output and failure semantics;
5. inspect several timer cycles;
6. remove observation mode only after all signals are reliable.

For stricter runtime inspection, API `observe` suppresses job-gated starts as
well as all recovery and power mutations. It also preserves an existing
recovery incident instead of clearing it when service becomes active. This is
the preferred temporary operator mode; configured `observe_only` remains the
deployment-level commissioning behavior.

## Authentication operations

For managed identity, validate role assignments and tenant boundaries. RBAC can
take several minutes to propagate after deployment.

For interactive multi-account deployments, follow
[Multi-account device-code setup](guides/device-code-setup.md). Authenticate as the
same service user that runs the daemon because token caches and authentication
records are user-scoped.

Reauthenticate one account without loading monitor state or processing any VM:

```bash
sudo -u imagomonitor -H \
  /opt/imago-monitor/venv/bin/python \
  /opt/imago-monitor/monitor.py \
  --config /etc/imago-monitor/config.yaml \
  --authenticate account-one
```

## Telemetry and audit limits

The default Bicep intentionally creates no Application Insights or Log
Analytics workspace. Azure platform metrics and deployment diagnostics remain
available, but application traces are not retained by default.

For stronger auditability, add a deliberate telemetry design that includes:

- retention and cost limits;
- redaction of resource identifiers and error messages where required;
- alerts for missing timer invocations, lockout, permanent disable, and state
  failures; and
- a deployment version or source hash so live code can be compared directly to
  a Git revision.

Until a deployment version marker exists, verify live code by publishing the
tested current package and recording the source commit and package hash in the
change record.

## Rollback

A code rollback must consider the stored format, not only package content.
Records are read only in their current schema, so rolling back across a
stored-format change means resetting that state. Before rollback:

1. preserve the current state Blob or local state file;
2. confirm the target revision uses the same stored format, or plan the reset;
3. keep recovery lockout and permanent-disable fields intact;
4. avoid rolling back to code that lacks durable start intent after a pending
   allocation failure; and
5. rerun the full exception-path test suite for the target revision.

Infrastructure rollback should not re-enable Storage public access, shared
keys, or anonymous Blob access. Keep managed-identity bindings and private
networking unless a separately reviewed migration replaces them.
