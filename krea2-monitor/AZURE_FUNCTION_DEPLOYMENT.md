# Azure Functions deployment

This deployment runs one monitor cycle from a Python timer-triggered Azure
Function. The Function uses its system-assigned managed identity for Azure VM
operations and stores durable monitor state in Azure Blob Storage.

Deploy one Function App per Microsoft Entra tenant. The Function can monitor
VMs across several subscriptions in that tenant, but managed identities cannot
directly cross tenant boundaries.

## What the deployment creates

- Azure Functions Flex Consumption plan
- Python 3.11 Function App with a system-assigned managed identity
- Storage account with shared-key and anonymous Blob access disabled
- Deployment and monitor-state Blob containers
- Dedicated VNet with separate Flex integration and private-endpoint subnets
- Blob, Queue, and Table private endpoints and private DNS zones
- Storage Blob Data Owner plus Queue and Table Data Contributor for the
  Function host, deployment package, timer lock, and state blob
- Virtual Machine Contributor on only the configured VM resource groups

The timer uses Azure Functions' storage-backed schedule monitor, and the Blob
state store uses ETags to reject concurrent state changes.

This is a governance-compatible deployment for subscriptions that require
Storage public network access to be disabled. The Function routes outbound
traffic through its delegated subnet and resolves Storage through private DNS.
Every data operation also requires Microsoft Entra authorization through the
Function's managed identity; shared keys and anonymous Blob access remain
disabled. The timer function has no application HTTP trigger.

The template intentionally does **not** create Log Analytics or Application
Insights. Add Application Insights only when retained invocation logs, traces,
and code-level diagnostics justify the extra resource and ingestion cost.

## Prerequisites

Install:

- Azure CLI 2.60 or later
- Azure Functions Core Tools 4
- Python 3.11 or later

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

Install the Python dependencies.

PowerShell:

```powershell
Set-Location krea2-monitor
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Bash:

```bash
cd krea2-monitor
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

Assign every VM to that credential. The checked-in example contains two VMs:

```json
"vms": [
  {
    "name": "worker-one",
    "credential": "local-tenant",
    "subscription_id": "11111111-1111-1111-1111-111111111111",
    "resource_group": "rg-example-workers",
    "vm_name": "worker-one",
    "job_check": { "type": "always" },
    "work_check": { "type": "systemd_only" }
  },
  {
    "name": "worker-two",
    "credential": "local-tenant",
    "subscription_id": "11111111-1111-1111-1111-111111111111",
    "resource_group": "rg-example-workers",
    "vm_name": "worker-two",
    "job_check": { "type": "always" },
    "work_check": { "type": "systemd_only" }
  }
]
```

Set `"observe_only": true` on a VM while commissioning it. Observation-only
mode can read power and service status and may start a stopped VM when its
`job_check` reports pending work. It suppresses systemd restarts, VM
stop/deallocate actions, and permanent-disable changes. Remove the setting or
set it to `false` only after the monitored service and `work_check` are ready.

The deployment script derives unique subscription/resource-group scopes from
the complete VM inventory and grants the Function identity access to those
scopes. The VMs may be in different Azure regions, resource groups, and
subscriptions as long as every subscription belongs to the same Microsoft
Entra tenant as the Function identity. Add another object to `vms` for every
additional VM; `name` must be unique because it is also the durable-state key,
while `vm_name` must exactly match the Azure VM resource name.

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

## 2. Deploy infrastructure and code

### PowerShell on Windows

From an activated Python environment with the requirements installed, run:

```powershell
.\infra\deploy.ps1 `
  -SubscriptionId HOST-SUBSCRIPTION-ID `
  -TenantId TENANT-ID `
  -ResourceGroup rg-example-monitor `
  -Location southeastasia `
  -EnvironmentName restricted-tenant `
  -FunctionAppName krea2-monitor `
  -ConfigFile .\function.config.json
```

### Bash on Linux, macOS, or WSL

Run:

```bash
./infra/deploy.sh \
  --subscription HOST-SUBSCRIPTION-ID \
  --tenant-id TENANT-ID \
  --resource-group rg-example-monitor \
  --location southeastasia \
  --environment-name restricted-tenant \
  --function-app-name krea2-monitor \
  --config ./function.config.json
```

The default schedule is once every five minutes:

```text
0 */5 * * * *
```

To use another six-field NCRONTAB schedule:

PowerShell:

```powershell
.\infra\deploy.ps1 `
  -SubscriptionId HOST-SUBSCRIPTION-ID `
  -TenantId TENANT-ID `
  -ResourceGroup rg-example-monitor `
  -Location southeastasia `
  -EnvironmentName restricted-tenant `
  -FunctionAppName krea2-monitor `
  -ConfigFile .\function.config.json `
  -Schedule "0 */5 * * * *"
```

Bash:

```bash
./infra/deploy.sh \
  --subscription HOST-SUBSCRIPTION-ID \
  --tenant-id TENANT-ID \
  --resource-group rg-example-monitor \
  --location southeastasia \
  --environment-name restricted-tenant \
  --function-app-name krea2-monitor \
  --config ./function.config.json \
  --schedule "0 */5 * * * *"
```

The script:

1. validates the monitor configuration
2. verifies that the selected subscription belongs to `TenantId`
3. creates or updates Azure resources with Bicep
4. assigns the Function identity its storage and VM roles
5. refreshes the Flex deployment-storage binding to use that identity
6. restarts the Function host so the binding is current
7. builds a minimal Function package
8. publishes it through One Deploy with Azure Functions Core Tools remote build

Both `infra/deploy.ps1` and `infra/deploy.sh` perform the same deployment.

Role assignments and private DNS records can take several minutes to
propagate. On a brand-new deployment, retry the same deployment command if One
Deploy reports `StorageAccessibleCheck` with HTTP 403 after confirming the
private endpoints are approved and the DNS zone groups contain records.
Rerunning is idempotent and refreshes the identity-backed Storage binding.

## 3. Verify the deployment

Find the generated Function App:

```bash
az functionapp list \
  --resource-group rg-example-monitor \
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
- the timer starts one monitor cycle
- the Function can read each VM power state
- RunCommand can query the configured systemd service
- the `monitor-state/state.json` blob is created
- no VM is changed unexpectedly by the configured hooks

For two VMs, the invocation logs should contain separate entries prefixed with
`[worker-one]` and `[worker-two]`. The state blob should contain one top-level
object for each configured `name`.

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
the current template no longer declares. Delete legacy resources explicitly
only after confirming no other workload uses them.

Removing a VM resource group from the configuration does not automatically
delete an old role assignment created by a previous deployment. Remove stale
assignments explicitly from that resource group's **Access control (IAM)**
page.

## Operational limits

- `host.json` sets a 30-minute execution timeout. Increase it, up to the Flex
  Consumption limit, if many RunCommand operations need more time.
- Independent VMs are processed concurrently, bounded by
  `global.max_concurrent_vms` (default 4). Divide large inventories across more
  than one Function App if a cycle still approaches the timeout.
- The monitor configuration is stored as a Function App setting. It contains
  resource identifiers and hooks, but should not contain secrets.
- Application-level logs are not retained unless you add a telemetry sink such
  as Application Insights.
- The dedicated VNet defaults to `10.43.0.0/16`. Override the Bicep networking
  parameters if that range conflicts with connected networks or organizational
  IP address management.
- Corrupt, unavailable, or concurrently changed Blob state fails the
  invocation instead of allowing unsafe VM actions.
