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
- Dedicated VNet with a delegated Flex integration subnet
- Storage account with shared-key and public-network access disabled
- Blob, Queue, and Table private endpoints and private DNS zones
- Deployment and monitor-state Blob containers
- Log Analytics workspace and Application Insights
- Storage data-plane roles for the Function host and state blob
- Virtual Machine Contributor on only the configured VM resource groups

The timer uses Azure Functions' storage-backed schedule monitor, and the Blob
state store uses ETags to reject concurrent state changes.

The Function app itself retains its normal HTTPS endpoint, but all Function
host, deployment-package, and monitor-state access to Storage is routed from
the integration subnet to private endpoints. The timer function has no HTTP
trigger.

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
- permission to create VNets, private endpoints, and private DNS zones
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
  -ResourceGroup rg-example-monitor `
  -Location southeastasia `
  -EnvironmentName restricted-tenant `
  -ConfigFile .\function.config.json
```

### Bash on Linux, macOS, or WSL

Run:

```bash
./infra/deploy.sh \
  --subscription HOST-SUBSCRIPTION-ID \
  --resource-group rg-example-monitor \
  --location southeastasia \
  --environment-name restricted-tenant \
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
  -ResourceGroup rg-example-monitor `
  -Location southeastasia `
  -EnvironmentName restricted-tenant `
  -ConfigFile .\function.config.json `
  -Schedule "0 */5 * * * *"
```

Bash:

```bash
./infra/deploy.sh \
  --subscription HOST-SUBSCRIPTION-ID \
  --resource-group rg-example-monitor \
  --location southeastasia \
  --environment-name restricted-tenant \
  --config ./function.config.json \
  --schedule "0 */5 * * * *"
```

By default, the template creates a dedicated `10.43.0.0/16` VNet with a
`10.43.0.0/26` Flex integration subnet and a `10.43.1.0/24` private endpoint
subnet. To adopt an existing dedicated VNet whose address space and subnets
match the template, pass its name:

PowerShell:

```powershell
.\infra\deploy.ps1 `
  -SubscriptionId HOST-SUBSCRIPTION-ID `
  -ResourceGroup rg-example-monitor `
  -Location southeastasia `
  -EnvironmentName restricted-tenant `
  -ConfigFile .\function.config.json `
  -VirtualNetworkName vnet-krea2-function-test
```

Bash:

```bash
./infra/deploy.sh \
  --subscription HOST-SUBSCRIPTION-ID \
  --resource-group rg-example-monitor \
  --location southeastasia \
  --environment-name restricted-tenant \
  --config ./function.config.json \
  --virtual-network-name vnet-krea2-function-test
```

Do not point this option at a shared VNet: the template declaratively owns the
VNet address space and both subnet definitions.

The script:

1. validates the monitor configuration
2. creates or updates Azure resources with Bicep
3. assigns the Function identity its storage and VM roles
4. refreshes the Flex deployment-storage binding to use that identity
5. restarts the Function host so private DNS and the binding are current
6. builds a minimal Function package
7. publishes it through One Deploy with Azure Functions Core Tools remote build

Both `infra/deploy.ps1` and `infra/deploy.sh` perform the same deployment.

Role assignments can take several minutes to propagate. On a brand-new
deployment, retry the same deployment command if One Deploy reports
`StorageAccessibleCheck` with HTTP 403; rerunning is idempotent and refreshes
the identity-backed storage binding after RBAC propagation.

## 3. Verify the deployment

Find the generated Function App:

```bash
az functionapp list \
  --resource-group rg-example-monitor \
  --query "[].{name:name,state:state,identity:identity.principalId}" \
  --output table
```

Stream logs:

```bash
func azure functionapp logstream FUNCTION-APP-NAME
```

Or open **Function App > Application Insights > Live Metrics** in the Azure
portal.

Confirm:

- Storage public network access is disabled
- the Function is integrated with `snet-flex-integration`
- Blob, Queue, and Table private endpoints are approved
- the timer starts one monitor cycle
- the Function can read each VM power state
- RunCommand can query the configured systemd service
- the `monitor-state/state.json` blob is created
- no VM is changed unexpectedly by the configured hooks

For two VMs, the invocation logs should contain separate entries prefixed with
`[worker-one]` and `[worker-two]`. The state blob should contain one top-level
object for each configured `name`.

## Updating configuration or code

Rerun the same deployment command. Bicep updates networking, Function settings,
and RBAC scopes; the script refreshes deployment storage and then publishes the
current code.

Removing a VM resource group from the configuration does not automatically
delete an old role assignment created by a previous deployment. Remove stale
assignments explicitly from that resource group's **Access control (IAM)**
page.

## Operational limits

- `host.json` sets a 30-minute execution timeout. Increase it, up to the Flex
  Consumption limit, if many sequential RunCommand operations need more time.
- VM processing is sequential, so divide large inventories across more than
  one Function App if a cycle approaches the timeout.
- The monitor configuration is stored as a Function App setting. It contains
  resource identifiers and hooks, but should not contain secrets.
- Corrupt, unavailable, or concurrently changed Blob state fails the
  invocation instead of allowing unsafe VM actions.
