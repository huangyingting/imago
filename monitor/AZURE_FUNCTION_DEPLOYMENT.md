# Azure Functions deployment

This deployment runs one monitor cycle from a Python timer-triggered Azure
Function. The Function uses its system-assigned managed identity for Azure VM
operations, stores durable monitor state in Azure Blob Storage, and exposes a
Function-key-protected HTTP API for narrow per-VM runtime controls.

Deploy one Function App per Microsoft Entra tenant. The Function can monitor
VMs across several subscriptions in that tenant, but managed identities cannot
directly cross tenant boundaries.

For system intent and runtime behavior, start with the
[engineering documentation](docs/README.md), especially
[Design](docs/design.md), [Architecture](docs/architecture.md), and
[Core flow](docs/core-flow.md). Use [Operations](docs/operations.md) for the
post-deployment verification and incident-response runbook.

## What the deployment creates

- Azure Functions Flex Consumption plan
- Python 3.12 Function App with a system-assigned managed identity
- Storage account with shared-key and anonymous Blob access disabled
- Deployment and monitor-state Blob containers
- Dedicated VNet with separate Flex integration and private-endpoint subnets
- Blob, Queue, and Table private endpoints and private DNS zones
- Storage Blob Data Owner plus Queue and Table Data Contributor for the
  Function host, deployment package, timer lock, state Blob, and control Blob
- Azure Communication Services Email resources for containment alerts
- Virtual Machine Contributor on only the configured VM resource groups

The timer uses Azure Functions' storage-backed schedule monitor, and the Blob
state store uses ETags to reject concurrent state changes.

## Recovery contract

Recovery is intentionally split between the guest and Azure:

1. The guest's systemd unit retries local process failures quickly and within
  a fixed limit: five starts in five minutes, 30 seconds apart.
2. After that limit leaves the unit in terminal `failed`, the Function durably
  reserves exactly one incident-level cloud recovery, runs `reset-failed`, and
  queues one non-blocking restart.
3. A later `active` observation clears the incident. A second `failed`
  observation, or another known non-active state lasting at least
  `global.recovery_timeout_seconds`, creates a durable recovery lockout before
  the VM is deallocated.
4. A locked VM bypasses `job_check` and cannot be auto-started until an operator
  reset. If deallocation fails, later polls retry it while preserving lockout.
5. An `unknown` service state is indeterminate and never causes restart,
  lockout, or deallocation.

Runtime controls are stored separately in `monitor-state/control.json` and use
ETags independently from `state.json`. HTTP requests write intent but never
perform VM actions; the next timer invocation remains the single action owner.
An unavailable or malformed control document fails the invocation before VM
processing rather than silently reverting to managed behavior.

The single recovery grant is written to Blob state before RunCommand. If the
Function exits or Azure cannot confirm the command result, that grant remains
consumed rather than risking a duplicate external side effect. Likewise,
lockout is written before deallocation; failure to persist lockout prevents the
power action.

VM starts have a separate durable retry contract. Before a `job_check`-approved
start, the monitor saves a start intent. Spot-capacity errors including
`OverconstrainedAllocationRequest`, transient ARM responses, and timeouts keep
that intent pending. Later timer invocations retry the idempotent start with
capped backoff: 900 seconds after the first failure, then 1800 seconds for
later failures by default. This works even if the failed allocation
temporarily leaves Azure reporting no power state or `PowerState/unknown`.
The ten-minute timer can continue health polling without issuing a start on
every cycle. Unknown power states without a previously persisted retryable
intent remain fail-closed. Recovery lockout, permanent disable, and a
`job_check` that no longer reports work cancel or block the retry.

This is a governance-compatible deployment for subscriptions that require
Storage public network access to be disabled. The Function routes outbound
traffic through its delegated subnet and resolves Storage through private DNS.
Every data operation also requires Microsoft Entra authorization through the
Function's managed identity; shared keys and anonymous Blob access remain
disabled. Management HTTP triggers require an Azure Functions host or function
key unless the deployment requires Microsoft Entra authentication instead. The template intentionally does **not** create Log Analytics or
Application Insights. Add Application Insights only when retained invocation
logs, traces, and code-level diagnostics justify the extra resource and
ingestion cost.

## Prerequisites

Install:

- Azure CLI 2.60 or later
- Azure Functions Core Tools 4
- Python 3.12

The monitored Linux service must use bounded systemd retry policy. This
monorepo supplies it through `app/deploy/install-imago-service.sh`; the
rollout procedure is in
[Install the guest recovery policy](#install-the-guest-recovery-policy).

Authenticate to the tenant and select the subscription where the Function App
will be deployed:

```bash
az login --tenant TENANT-ID
az account set --subscription HOST-SUBSCRIPTION-ID
```

The deploying identity needs:

- permission to create resources and role assignments in the Function resource
  group
- permission to create role assignments on every monitored VM resource group
- access to every subscription named in the monitor configuration

### GitHub Actions workload identity

The repository includes `.github/workflows/deploy-monitor.yml` for
secretless deployment from GitHub Actions. It uses Azure workload identity
federation rather than a client secret or Function publishing key. The Azure
deployment identity is a user-assigned managed identity whose client ID is
kept in a repository secret. Its federated credential must accept the current
repository subject:

```text
repo:huangyingting@24954047/imago@1330648696:ref:refs/heads/main
```

GitHub includes the immutable owner and repository IDs, but also includes the
current repository name. A repository rename therefore requires
an Azure federated-credential update even though the IDs stay the same. The
suffix limits deployment to the `main` branch.

The workflow grants only `contents: read` and `id-token: write`, refuses to run
outside `refs/heads/main`, runs the complete monitor test suite, and then calls
the normal Bash deployment script. A final step lists VMs through the deployed
management API and fails unless the new code loads the production state. No Azure credential secret is stored in
GitHub; environment identifiers are kept out of the public repository as
repository secrets:

| Secret | Value |
|---|---|
| `AZURE_CLIENT_ID` | Client ID of the deployment managed identity |
| `AZURE_TENANT_ID` | Tenant ID of that identity |
| `AZURE_SUBSCRIPTION_ID` | Subscription that holds the monitor resource group |
| `MONITOR_FUNCTION_APP_NAME` | Name of the production Function App |
| `MONITOR_FUNCTION_CONFIG` | The complete production Function configuration JSON |
| `MONITOR_NOTIFICATION_RECIPIENTS` | Comma-separated email recipients for containment alerts, for example `ops@example.com` |

The workflow writes `MONITOR_FUNCTION_CONFIG` to a private temporary file,
masks its VM names, subscriptions and resource groups in the job log, and
passes it to `infra/deploy.sh --config`. It passes
`MONITOR_NOTIFICATION_RECIPIENTS` to `--notification-recipients` and fails when
any of these secrets is missing.

The deployment identity has `Contributor` and `Role Based Access Control
Administrator` at these resource-group scopes only:

- the monitor resource group named in the workflow, to update infrastructure, app settings, identity-backed deployment
  storage, Function code, and the Function identity's storage roles;
- each monitored VM's resource group, to deploy the nested
  VM-role module and maintain the Function identity's VM Contributor
  assignment.

The template also provisions a dedicated Azure Communication Services Email
resource with a free Azure-managed sender domain. The Function identity is
granted the Communication and Email Service Owner role only on that dedicated
Communication Services resource. Containment alerts go to the required
`notificationRecipients` Bicep parameter, which has no default: pass a
comma-separated list with `--notification-recipients` (Bash) or
`-NotificationRecipients` (PowerShell).

The production inventory has the shape of `function.config.example.json` and
is never committed: keep it as the git-ignored local file
`monitor/function.config.production.json` and store the same JSON in the
`MONITOR_FUNCTION_CONFIG` secret (`gh secret set MONITOR_FUNCTION_CONFIG <
monitor/function.config.production.json`). Pushes to `main` that affect the
monitor code or the workflow trigger deployment;
`workflow_dispatch` also permits a deliberate rerun from `main`. GitHub
serializes production deployments so a second run cannot overlap the first.

Install the Python dependencies.

From the monorepo root on PowerShell, use the shared development environment:

```powershell
.\setup-dev.ps1
.\.venv\Scripts\Activate.ps1
```

From the monorepo root on a Bash deployment host (skip `cd monitor` if already
in the monitor directory):

```bash
cd monitor
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 1. Create the Function configuration

Copy the JSON example:

PowerShell:

```powershell
Copy-Item function.config.example.json function.config.json
```

Bash:

```bash
cp function.config.example.json function.config.json
```

Use only managed-identity credentials:

```json
{
  "credentials": {
    "local-tenant": {
      "auth_type": "managed_identity"
    }
  }
}
```

Configure the recovery timeout in `global`. Azure grants one recovery per
incident:

```json
"global": {
  "poll_interval_seconds": 600,
  "start_retry_interval_seconds": 900,
  "start_retry_max_interval_seconds": 1800,
  "recovery_timeout_seconds": 900,
  "max_concurrent_vms": 1
}
```

The retry intervals and `recovery_timeout_seconds` must be positive integers,
and the maximum retry interval cannot be lower than the initial interval. The
defaults retry after 15 minutes, then every 30 minutes. The recovery timeout
starts when the Function reserves the cloud recovery and applies only to known
non-active states such as `activating`, `inactive`, or `deactivating`. Time
spent with an `unknown` result never triggers containment.

Assign every VM to that credential. Every VM lists the systemd units to watch
in `services`, each with its own `work_check`. The checked-in example contains
two VMs:

```json
"vms": [
  {
    "name": "worker-one",
    "credential": "local-tenant",
    "subscription_id": "11111111-1111-1111-1111-111111111111",
    "resource_group": "rg-imago-workers",
    "vm_name": "worker-one",
    "job_check": { "type": "always" },
    "services": [
      { "name": "imago", "work_check": { "type": "systemd_only" } },
      { "name": "imago-api", "work_check": { "type": "systemd_only" } }
    ]
  },
  {
    "name": "worker-two",
    "credential": "local-tenant",
    "subscription_id": "11111111-1111-1111-1111-111111111111",
    "resource_group": "rg-imago-workers",
    "vm_name": "worker-two",
    "job_check": { "type": "always" },
    "services": [
      { "name": "imago", "work_check": { "type": "systemd_only" } }
    ]
  }
]
```

Set `"observe_only": true` on a VM while commissioning it. Observation-only
mode can read power and service status and may start a stopped VM when its
`job_check` reports pending work. It suppresses systemd restarts, VM
stop/deallocate actions, automatic recovery-lockout creation, and
permanent-disable changes. An explicit changed reset token is still honored. A
running VM that is already locked is not deallocated while observation-only
mode is active. Remove the setting or set it to `false` only after the
monitored service and `work_check` are ready.

Each VM may also contain an optional `recovery_reset_token`. Do not set or
change it during normal deployment; it is an operator-controlled generation
used to clear that VM's Blob-backed recovery incident and lockout after repair:

```json
{
  "name": "worker-one",
  "recovery_reset_token": "generation-2"
}
```

The token is not a credential. The state Blob stores its SHA-256 hash. One
generation is applied once, and reusing it cannot unlock a later incident.

The deployment script derives unique subscription/resource-group scopes from
the complete VM inventory and grants the Function identity access to those
scopes. The VMs may be in different Azure regions, resource groups, and
subscriptions as long as every subscription belongs to the same Microsoft
Entra tenant as the Function identity. Add another object to `vms` for every
additional VM. `name` is a unique operator-facing alias, while `vm_name` must
exactly match the Azure VM resource name. Durable state and controls use the
normalized subscription/resource-group/VM resource ID, so changing an alias
does not discard containment state.

If both VMs share a resource group, the role assignment is created once. If
they use different resource groups or subscriptions, the deployment creates
one role assignment in each required scope. The identity running the
deployment therefore needs `Microsoft.Authorization/roleAssignments/write`
permission in every listed VM resource group.

Customize `job_check` and `work_check` before production use. The permissive
examples confirm scheduling and systemd state but do not prove that real work
is pending or progressing.

Do not add `client_id` to the managed-identity credential. The deployment uses
the Function App's system-assigned identity.

## Runtime management API

The API cannot add VMs, change hooks, edit credentials, or grant Azure RBAC.
It accepts controls only for VM names already present in
`IMAGO_MONITOR_CONFIG_JSON`:

| Mode | Timer behavior |
| --- | --- |
| `managed` | Normal deployed policy |
| `observe` | Read status; suppress starts, recovery mutations, and all service/VM side effects |
| `suspended` | Clear pending start intent and skip monitoring; optionally deallocate once first |

Routes:

- `GET /api/v1/vms`
- `PUT /api/v1/vms/{name}/control`
- `PUT /api/v1/vms/{name}/services`
- `PUT /api/v1/vms/{name}/services/{service}`
- `DELETE /api/v1/vms/{name}/services/{service}`
- `POST /api/v1/vms/{name}/unlock-recovery`
- `POST /api/v1/vms/{name}/enable`
- `POST /api/v1/vms/{name}/commands`
- `GET /api/v1/commands?vm={name}`
- `GET /api/v1/commands/{command_id}`
- `DELETE /api/v1/commands/{command_id}`
- `POST /api/v1/notifications/test`

Guest command requests select only deployment-reviewed actions that are
explicitly allowed for the target VM; requests cannot supply shell text.
Operator `observe` mode rejects queued actions. A suspended VM may receive an
explicit maintenance action only when its control does not request
deallocation. Every command submission must include an `Idempotency-Key`
header. Retry an uncertain submission with the same key; the service returns
the existing command instead of creating a duplicate.

Retrieve a host key after deployment and send it in the
`x-functions-key` header:

```powershell
$key = az functionapp keys list `
  --resource-group rg-imago-monitor `
  --name <function-app> `
  --query 'functionKeys.default' `
  --output tsv
$headers = @{ 'x-functions-key' = $key }
$base = 'https://<function-app>.azurewebsites.net/api/v1'
```

Never put the key in a query string, where URLs, proxy logs, and shell history
can capture it. List configured VMs, controls, and cached monitor state with:

```powershell
Invoke-RestMethod -Headers $headers -Uri "$base/vms"
```

Stop and suspend one VM:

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

A reason is required for `suspended` and optional for `observe` or `managed`.
Omit `desired_power` to leave current power unchanged. Deallocation is applied
once by the timer; a failure remains pending. Confirm the returned control
generation later matches `state.control_generation_applied` from `GET /vms`.

Resume normal policy without clearing containment:

```powershell
$body = @{ mode = 'managed'; reason = 'Maintenance complete' } |
  ConvertTo-Json
Invoke-RestMethod -Method Put -Headers $headers `
  -ContentType 'application/json' -Body $body `
  -Uri "$base/vms/<vm-name>/control"
```

Use API `observe` for strict read-only operation. It differs from configured
`observe_only: true`, which remains a commissioning mode and may start a
stopped VM after a positive `job_check`.

Identical PUT requests are idempotent. Competing writes return HTTP 409;
invalid requests return 400; storage failures return 503. Function keys are
shared secrets. Rotate them after suspected disclosure, and use Microsoft
Entra App Service Authentication when individual operator identity and
revocation are required: pass `--management-require-entra
--management-client-id <application-id>` (Bash) or `-ManagementRequireEntra
-ManagementClientId <application-id>` (PowerShell). The routes then accept
anonymous Functions requests only after App Service Authentication has
validated an Entra token for `api://<application-id>`.

## 2. Deploy infrastructure and code

The deployment scripts publish through Flex Consumption One Deploy. Because
the deployment container is reachable only through its private endpoint, the
machine or CI runner invoking either script must have network connectivity to
the deployment VNet and its private DNS zones. A standard public
`ubuntu-latest` GitHub-hosted runner does not satisfy this requirement. Use a
self-hosted runner in the VNet or GitHub-hosted runner private networking; do
not enable Storage public access to work around the requirement.

### PowerShell on Windows

From an activated Python environment with the requirements installed, run:

```powershell
.\infra\deploy.ps1 `
  -SubscriptionId HOST-SUBSCRIPTION-ID `
  -TenantId TENANT-ID `
  -ResourceGroup rg-imago-monitor `
  -Location southeastasia `
  -EnvironmentName restricted-tenant `
  -FunctionAppName <function-app> `
  -ConfigFile .\function.config.json `
  -NotificationRecipients ops@example.com
```

### Bash on Linux, macOS, or WSL

Run:

```bash
./infra/deploy.sh \
  --subscription HOST-SUBSCRIPTION-ID \
  --tenant-id TENANT-ID \
  --resource-group rg-imago-monitor \
  --location southeastasia \
  --environment-name restricted-tenant \
  --function-app-name <function-app> \
  --config ./function.config.json \
  --notification-recipients ops@example.com
```

The default schedule is once every ten minutes:

```text
0 */10 * * * *
```

To use another six-field NCRONTAB schedule:

PowerShell:

```powershell
.\infra\deploy.ps1 `
  -SubscriptionId HOST-SUBSCRIPTION-ID `
  -TenantId TENANT-ID `
  -ResourceGroup rg-imago-monitor `
  -Location southeastasia `
  -EnvironmentName restricted-tenant `
  -FunctionAppName <function-app> `
  -ConfigFile .\function.config.json `
  -NotificationRecipients ops@example.com `
  -Schedule "0 */10 * * * *"
```

Bash:

```bash
./infra/deploy.sh \
  --subscription HOST-SUBSCRIPTION-ID \
  --tenant-id TENANT-ID \
  --resource-group rg-imago-monitor \
  --location southeastasia \
  --environment-name restricted-tenant \
  --function-app-name <function-app> \
  --config ./function.config.json \
  --notification-recipients ops@example.com \
  --schedule "0 */10 * * * *"
```

The script:

1. validates the monitor configuration
2. verifies that the selected subscription belongs to `TenantId`
3. creates or updates Azure resources with Bicep
4. assigns the Function identity its storage and VM roles
5. refreshes the Flex deployment-storage binding to use that identity
6. restarts the Function host so the binding is current
7. builds a minimal Function package
8. publishes the timer and management routes through One Deploy with Azure
  Functions Core Tools remote build
9. fails unless the timer and all ten management functions are registered

Both `infra/deploy.ps1` and `infra/deploy.sh` perform the same deployment.

Role assignments and private DNS records can take several minutes to
propagate. On a brand-new deployment, retry the same deployment command if One
Deploy reports `StorageAccessibleCheck` with HTTP 403 after confirming the
private endpoints are approved and the DNS zone groups contain records.
Rerunning is idempotent and refreshes the identity-backed Storage binding.

## Install the guest recovery policy

For an existing deployment, use this order to avoid exposing bounded guest
failure to an older cloud policy:

1. Deploy and verify the new Function code and configuration.
2. Run the application installer on every monitored VM; it renders the unit
   and reloads systemd itself.
3. Inspect effective unit properties.
4. Confirm the next Function invocation completes normally.

Run the application installer locally on each VM from the repository root, or
invoke the equivalent deployment through Azure RunCommand:

```bash
cd app
sudo deploy/install-imago-service.sh
sudo systemctl show imago.service \
  -p Restart -p RestartUSec -p StartLimitIntervalUSec \
  -p StartLimitBurst -p OnFailure
```

Expected values:

```text
Restart=on-failure
RestartUSec=30s
StartLimitIntervalUSec=5min
StartLimitBurst=5
OnFailure=
```

The empty `OnFailure` leaves guest recovery to the base unit. The installer updates and restarts the
application service by design. It checks that the staged release can open the
stores in the state directory before it drains the running service, and a
failed install rolls back to the previous release. If the timer can overlap guest RunCommand work,
temporarily disable the timer during installation and always restore it after
verification.

## 3. Verify the deployment

Find the generated Function App:

```bash
az functionapp list \
  --resource-group rg-imago-monitor \
  --query "[].{name:name,state:state,identity:identity.principalId}" \
  --output table
```

Confirm:

- Storage public network access is disabled
- Storage shared-key and anonymous Blob access are disabled
- the Function is integrated with `snet-flex-integration`
- Blob, Queue, and Table private endpoints are approved
- each Storage private DNS zone is linked to the VNet and has an A record
- the resource group has no Application Insights or Log Analytics resource
- `monitor_timer` and all ten HTTP management functions are registered
- every HTTP route rejects requests without a Function key
- the timer starts one monitor cycle
- the Function can read each VM power state
- RunCommand can query the configured systemd service
- each guest reports the bounded restart values above and no `OnFailure` helper
- the `monitor-state/state.json` blob is created
- the first API control update creates `monitor-state/control.json`
- a submitted guest action creates a record under `monitor-state/commands/`
- a command is marked `dispatching` before RunCommand and reaches a terminal
  result without duplicating the VM's normal service probe in that cycle
- each VM's state records `recovery_lockout`, `recovery_lockout_reason`, and
  `recovery_reset_token_hash`, with one incident per service under
  `service_states` (`cloud_recovery_issued`, `recovery_started_at`, and the
  service's own lockout), and `GET /api/v1/vms` reports the configured
  service names
- after a retryable Spot allocation failure, the VM state records
  `start_retry_pending`, `start_retry_attempts`,
  `start_retry_last_attempt_at`, and the Azure error code; a successful start
  clears those fields
- a suspended test VM records matching requested/applied control generations
  and receives no later Azure calls for that generation
- no VM is changed unexpectedly by the configured hooks

For two VMs, the invocation logs should contain separate entries prefixed with
`[worker-one]` and `[worker-two]`. The state blob holds
`{"schema_version": 1, "vms": {...}}` with one record per configured VM, keyed
by `azure:` and the VM's normalized Azure resource ID.

The minimal deployment exposes Azure platform metrics but does not retain
application traces. Use **Function App > Monitoring > Metrics** for execution,
instance, CPU, and memory metrics. If deeper troubleshooting is needed, attach
Application Insights later or temporarily redeploy with a telemetry-enabled
template.

## Updating configuration or code

Rerun the same deployment command. Bicep updates Function settings and RBAC
scopes; the script refreshes deployment storage and then publishes the current
code.

Azure resource-group deployments use incremental mode. If this resource group
was deployed with an older template, rerunning does not delete resources that
the current template no longer declares. Delete undeclared resources explicitly
only after confirming no other workload uses them.

Removing a VM resource group from the configuration does not automatically
delete an old role assignment created by a previous deployment. Remove stale
assignments explicitly from that resource group's **Access control (IAM)**
page.

Runtime controls survive code/configuration deployment because they are stored
in `control.json`, not the Function App setting. Return an obsolete VM control
to managed before deleting that VM from configuration; the API rejects updates
for names absent from deployed inventory.

## Clear a production recovery lockout

The local `admin_cli.py` edits a file-backed state store and therefore does not
modify the Function's production Blob. Prefer the management API:

1. Diagnose and repair the service or VM first.
2. Put the VM in API `observe` when the first verification cycle must not start,
   restart, or stop anything.
3. Call `POST /api/v1/vms/NAME/unlock-recovery`.
4. Call `POST /api/v1/vms/NAME/enable` instead when permanent disable must also
   be cleared.
5. Inspect cached state and subsequent timer behavior.
6. Return control to `managed` only after checks are trustworthy.

The deployment-driven `recovery_reset_token` remains a fallback. It is
evaluated before power-state decisions when API control is managed. If the VM
is stopped and `job_check` reports pending work, it may be started in the same
invocation. API observe/suspended defers the configured token until managed
mode resumes.

Do not reuse an old token. `active` service recovery clears incident state but
preserves the applied token hash specifically to prevent replay against a
future lockout.

## Operational limits

- `host.json` sets a 30-minute execution timeout. Increase it, up to the Flex
  Consumption limit, if many RunCommand operations need more time.
- Independent VMs are processed concurrently, bounded by
  `global.max_concurrent_vms` (default 4). Divide large inventories across more
  than one Function App if a cycle still approaches the timeout.
- The monitor configuration is stored as a Function App setting. It contains
  resource identifiers and hooks, but should not contain secrets.
- Runtime controls are stored separately and cannot change inventory or RBAC.
- `GET /api/v1/vms` returns cached durable state, not live Azure status. A
  control takes effect no later than the next timer invocation.
- Host/function keys authorize the API but do not provide individual identity
  attribution. Protect and rotate them as operational credentials.
- Application-level logs are not retained unless you add a telemetry sink such
  as Application Insights.
- The dedicated VNet defaults to `10.43.0.0/16`. Override the Bicep networking
  parameters if that range conflicts with connected networks or organizational
  IP address management.
- Corrupt, unavailable, or concurrently changed Blob state or control fails
  the invocation instead of allowing unsafe VM actions.
- A stopped recovery-locked VM never runs `job_check`, including when its hook
  is `always`, so containment cannot become an automatic start/deallocate loop.
- With a ten-minute timer, detection and verification
  happen on later invocations; `recovery_timeout_seconds` is elapsed wall-clock
  time, not a poll count.
