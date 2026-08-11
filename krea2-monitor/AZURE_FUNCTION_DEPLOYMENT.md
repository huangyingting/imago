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
- Storage account with shared-key access disabled
- Deployment and monitor-state Blob containers
- Log Analytics workspace and Application Insights
- Storage data-plane roles for the Function host and state blob
- Virtual Machine Contributor on only the configured VM resource groups

The timer uses Azure Functions' storage-backed schedule monitor, and the Blob
state store uses ETags to reject concurrent state changes.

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

Install the Python dependencies:

```bash
cd krea2-monitor
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 1. Create the Function configuration

Copy the JSON example:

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

Assign every VM to that credential:

```json
{
  "name": "worker-one",
  "credential": "local-tenant",
  "subscription_id": "11111111-1111-1111-1111-111111111111",
  "resource_group": "rg-workers",
  "vm_name": "worker-one",
  "job_check": {
    "type": "always"
  },
  "work_check": {
    "type": "systemd_only"
  }
}
```

The deployment script derives unique subscription/resource-group scopes from
the VM inventory and grants the Function identity access to those scopes.

Customize `job_check` and `work_check` before production use. The permissive
examples confirm scheduling and systemd state but do not prove that real work
is pending or progressing.

Do not add `client_id` to the managed-identity credential. The deployment uses
the Function App's system-assigned identity.

## 2. Deploy infrastructure and code

Run:

```bash
./infra/deploy.sh \
  --subscription HOST-SUBSCRIPTION-ID \
  --resource-group rg-example-monitor \
  --location southeastasia \
  --environment-name restricted-tenant \
  --config ./function.config.json
```

The default schedule is once per minute:

```text
0 */1 * * * *
```

To use another six-field NCRONTAB schedule:

```bash
./infra/deploy.sh \
  --subscription HOST-SUBSCRIPTION-ID \
  --resource-group rg-example-monitor \
  --location southeastasia \
  --environment-name restricted-tenant \
  --config ./function.config.json \
  --schedule "0 */5 * * * *"
```

The script:

1. validates the monitor configuration
2. creates or updates Azure resources with Bicep
3. assigns the Function identity its storage and VM roles
4. builds a minimal Function package
5. publishes it with Azure Functions Core Tools remote build

Role assignments can take several minutes to propagate. If the first Function
invocation reports authorization errors, wait and allow the next timer
invocation to retry.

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

- the timer starts one monitor cycle
- the Function can read each VM power state
- RunCommand can query the configured systemd service
- the `monitor-state/state.json` blob is created
- no VM is changed unexpectedly by the configured hooks

## Updating configuration or code

Rerun the same deployment command. Bicep updates the Function settings and
RBAC scopes, then Core Tools publishes the current code.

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
