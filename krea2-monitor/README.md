# krea2-monitor

Monitors Azure VMs spread across **multiple Azure AD tenants and
subscriptions** and the `krea2` systemd service running on each of them.

## What it does

1. **VM power monitoring** — if a monitored VM is stopped/deallocated
   (whether by Azure itself, a spot eviction, or manually), the monitor
   starts it again automatically — *but only if it still has pending work*
   (see `job_check` hook below). VMs with no pending work are simply left
   stopped.
2. **krea2 health monitoring** — on every running VM, the monitor uses
   Azure **RunCommand** (no SSH needed) to run `systemctl is-active krea2`.
   - If **failed**: it immediately clears systemd's failed/start-limit state
     and queues a non-blocking service restart, up to `max_restart_attempts`
     (default 5) consecutive polls. It does not wait or issue a second
     RunCommand in the same cycle; recovery is verified on the next poll. If a
     later poll still finds the service failed after that many accepted restart
     commands, the **VM is stopped** (deallocated). This is a transient-fault
     path — the VM remains eligible for future auto-start.
   - If **active**: the monitor additionally runs the `work_check` hook to
     confirm krea2 is *really* doing useful work, not just sitting idle in
     an "active" state. If it is **not** actually working, the VM is
     stopped **and permanently disabled** — it will never be auto-started
     again until an operator clears the flag (see `admin_cli.py`).

## Why hooks instead of hard-coded logic?

"Does krea2 have pending work?" and "is krea2 really working?" are specific
to your job queue / application internals, which weren't specified. Rather
than guess and hard-code the wrong thing, both checks are **pluggable** via
`config.yaml` (see `hooks/__init__.py`):

| Hook         | Types available                          | Where it runs |
|--------------|-------------------------------------------|----------------|
| `job_check`  | `always`, `file`, `http`, `command`       | `file`/`http` on the monitor host; `command` on the VM via RunCommand |
| `work_check` | `systemd_only`, `command`, `log_activity` | `command`/`log_activity` on the VM via RunCommand |

Defaults (`always` / `systemd_only`) keep the monitor functional out of the
box, but **you should customize these two hooks** to reflect how krea2
actually reports job/work status (e.g. a CLI command, a log file, or a
queue API) — see comments in `config.example.yaml`.

## Setup

```bash
cd krea2-monitor
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp config.example.yaml config.yaml
# edit config.yaml: add your tenants (credentials:) and VMs (vms:)
```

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
export KREA2_TENANT_A_SECRET="..."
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
private endpoints. The default monitor cadence is five minutes. Native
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
sudo mkdir -p /opt/krea2-monitor /etc/krea2-monitor /var/lib/krea2-monitor /var/log/krea2-monitor
sudo cp -r . /opt/krea2-monitor
sudo useradd --system --home-dir /var/lib/krea2-monitor --shell /usr/sbin/nologin krea2monitor || true
sudo chown -R krea2monitor:krea2monitor /opt/krea2-monitor /var/lib/krea2-monitor /var/log/krea2-monitor
sudo install -m 640 -o root -g krea2monitor config.yaml /etc/krea2-monitor/config.yaml

# put secrets in /etc/krea2-monitor/secrets.env, e.g.:
#   KREA2_TENANT_A_SECRET=xxxx
#   KREA2_TENANT_B_SECRET=yyyy
# This file is optional for device-code-only configurations.
sudo touch /etc/krea2-monitor/secrets.env
sudo chmod 600 /etc/krea2-monitor/secrets.env

sudo cp systemd/krea2-monitor.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now krea2-monitor
sudo journalctl -u krea2-monitor -f
```

## Operator CLI

```bash
# Show current per-VM state (restart attempts, permanently_disabled, etc.)
python admin_cli.py list

# Re-enable auto-start for a VM you've fixed after it was permanently disabled
python admin_cli.py enable vm1

# Reset the restart-attempt counter without touching permanently_disabled
python admin_cli.py reset-attempts vm1
```

## State file

`state.json` (path from `global.state_file`) persists, per VM:
`restart_attempts`, `permanently_disabled`, `disabled_reason`,
`last_power_state`, `stopped_by_monitor`. This survives monitor restarts so
counters and disabled flags aren't lost.

## Failure safety

- Configuration is validated before Azure clients are created. Missing
  credentials, duplicate VM names, invalid hooks, unsafe service names, and
  invalid numeric settings stop startup with a clear error.
- Authentication, Azure API, RunCommand, HTTP, and timeout failures are logged
  without being interpreted as proof that a healthy VM should be stopped.
- An unavailable `work_check` is treated as indeterminate, so the monitor
  leaves the VM unchanged instead of permanently disabling it.
- Restart attempts are counted only when RunCommand confirms that systemd
  accepted the reset-and-restart command. Recovery is checked on the next
  poll, avoiding an artificial cooldown and a second same-cycle RunCommand.
- Corrupt or unwritable state stops the monitor rather than silently discarding
  safety flags or continuing without durable state.
- Unknown and transitional VM power states do not trigger service or power
  operations.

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
