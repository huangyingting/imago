# Unified management

The gateway gives operators one local interface for VMs owned by the local
monitor daemon and VMs owned by an Azure Function. It does not execute Azure
VM actions. Each existing worker retains its own credentials, state and
recovery responsibility; the gateway routes controls to that worker.
The current Function endpoint is `https://<function-app>.azurewebsites.net/api`;
`krea2-monitor` is a legacy name, not the default target.
The gateway CLI defaults to that endpoint when `--function-url` is omitted;
the systemd unit can still pass an explicit URL for a controlled deployment.

The gateway's Unix socket has no Internet listener. By default, access to it
grants all management operations for compatibility; configure a permission
policy for restricted operators. The Function key is read from a systemd
encrypted credential and is never returned by the API.

## Ownership and availability

Every mutating request first refreshes both inventories. A VM name or Azure
resource ID present under more than one owner is marked as a conflict; the
gateway rejects changes for it. If the Function inventory is unavailable, the
gateway rejects changes instead of guessing ownership. This guard covers
operations through the gateway. It is not a distributed lease: do not change
worker inventories outside the gateway to assign the same VM to both workers.
Moving a VM requires stopping its old worker's ownership before enabling the
new one, and verifying the new worker's first check. There is no automatic
failover or cross-tenant credential sharing.

The regular Imago Function deployment refuses to run while the existing
`krea2-monitor` Function is active in its subscription. This prevents a second
Function from taking recovery actions for the same production VMs before an
explicit ownership cutover.

Function state is cached and local state is the daemon's last persisted state;
neither is a live Azure query. Each control response includes a generation and
is applied on the owner's next cycle. Check `control_generation_applied` in
state before relying on a change; an already-running cycle may have used its
previous snapshot.

## API and command line

```bash
python3 monitorctl.py list
python3 monitorctl.py disable-service VM08 krea2pipe
python3 monitorctl.py enable-service VM08 krea2pipe
python3 monitorctl.py enable-service VM08 imago
python3 monitorctl.py set-services VM08 imago
python3 monitorctl.py control VM08 managed
python3 monitorctl.py unlock-recovery VM08
python3 monitorctl.py command submit VM08 service-status --reason diagnostics --idempotency-key diagnose-001
python3 monitorctl.py command list --vm VM08
python3 monitorctl.py command status COMMAND_ID
python3 monitorctl.py command cancel COMMAND_ID
python3 monitorctl.py test-notification --owner function
```

The equivalent HTTP routes on the Unix socket are:

- `GET /v1/vms`
- `PUT /v1/vms/{vm}/services` with `{"services":["imago"]}` to atomically replace the set
- `PUT /v1/vms/{vm}/services/{service}` to add or enable monitoring
- `DELETE /v1/vms/{vm}/services/{service}` to disable monitoring
- `PUT /v1/vms/{vm}/control` for the existing VM power-control modes
- `POST /v1/vms/{vm}/unlock-recovery` and `POST /v1/vms/{vm}/enable`
- `POST /v1/vms/{vm}/commands`, `GET /v1/commands`, and
  `GET`/`DELETE /v1/commands/{id}` for guest commands
- `POST /v1/notifications/test?owner=function` or `?owner=local`

Command submission requires `Idempotency-Key`; use the same key when retrying
an uncertain submission. Command GET/DELETE can take `?owner=local` or
`?owner=function` to select an owner explicitly. The gateway reports a conflict
if the same ID exists in both stores and no owner was selected.

`PUT` of an additional service uses a `systemd_only` work check. Re-enabling a
service from deployment configuration retains its configured work check.
Replacing the set makes it authoritative, so later deployment changes do not
silently add another monitored service.
These routes do not execute guest commands directly and do not change the VM's
power-control mode. The service list is kept in the same process-safe control
model for either backend. Function writes use Blob ETags; local writes use a
file lock and atomic replacement. A missing, corrupt or inaccessible control
file is an error, not an empty set of controls.
Control PUT also accepts `expected_generation`. A different current generation
returns `409`; an identical retry remains idempotent. The queue watcher uses
this to prevent overwriting an operator's intervening change.

Enabling a service authorizes its action owner to restart that unit and apply
the configured failure policy on later polls. Treat access to the gateway and
the Function key as privileged. Service changes are rejected while a queue shutdown reservation or empty-queue
observation is pending for that VM. An explicit `managed` control can override
the queue policy while retaining the coordination lock.

## Permissions

The Function and gateway share `read`, `control`, `guest-read`,
`guest-execute`, and `notifications` permissions. `admin` grants all; `control`
also grants read; `guest-execute` also grants guest-read. Built-in status and
summary guest commands require `guest-read`; custom commands and service
restart require `guest-execute`. Command cancellation requires `guest-execute`.

For the gateway, set `KREA2_GATEWAY_PERMISSIONS_FILE` (legacy installation) or
`IMAGO_GATEWAY_PERMISSIONS_FILE` (new installation) to a JSON policy, or pass
`--permissions-file`. Example:

```json
{"default":[],"users":{"0":["admin"]},"groups":{"monitor-readers":["read"],"monitor-operators":["control","guest-execute"]}}
```

An absent policy retains compatibility: the Unix socket group is trusted for
all operations. With a policy, only explicitly granted roles apply; the gateway
looks up peer UID/GID and supplementary groups. The socket itself must still
be restricted to the trusted group.

The Function retains Function-key authentication by default for compatibility;
that key is privileged and must not be handed to read-only users. To enforce
Entra permissions, configure an API app registration with app roles named
`monitor.read`, `monitor.control`, `monitor.guest-read`,
`monitor.guest-execute`, `monitor.notifications`, or `monitor.admin`. Enable
platform authentication and set `IMAGO_MANAGEMENT_REQUIRE_ENTRA=true` (legacy
package: `KREA2_MANAGEMENT_REQUIRE_ENTRA=true`). The new Bicep deployment
accepts `--management-require-entra --management-client-id UUID`. The Function
then trusts platform-provided principal claims, not caller-supplied role data;
authenticated principals without a role receive read access only. Configure
the queue watcher as an Entra-authenticated automation principal with
`monitor.control` before enabling this mode if it calls the Function directly.
Set `IMAGO_QUEUE_STOP_ENTRA_SCOPE=api://CLIENT_ID/.default` for the watcher;
it uses `az account get-access-token` as `azureuser`. For the gateway, set
`IMAGO_GATEWAY_FUNCTION_ENTRA_SCOPE` (legacy: `KREA2_GATEWAY_FUNCTION_ENTRA_SCOPE`);
its service identity must be able to obtain that token via `DefaultAzureCredential`.

## Local worker setup

Provision a JSON control file containing `{"schema_version":1,"vms":{}}` in
the local monitor's state directory, owned by its service user and mode 0600.
Add its absolute path as `global.control_file` to the validated local monitor
configuration. Back up the current installation, configuration and state, and
upgrade the local daemon and coordinated queue watcher together. Do not copy
Azure credentials into a different account: preserve the existing service user,
credential caches and secret environment. Start the gateway only after the
local daemon has loaded the control file and the Function has the service
control routes. Test an inventory and one non-destructive service change before
relying on it.

For an existing installation, use `sudo python3 monitor/infra/install_legacy_unified.py
--upgrade` from the repository. An upgrade preserves the control file and
configuration, requires no active queue reservation, and rolls back on failure.
If the remote hostname is independently confirmed unavailable, `--upgrade
--skip-remote-preflight` can deploy only the local upgrade; it verifies local
inventory and gateway readiness but does not claim remote ownership verification.

Local notifications are optional. Configure `global.notifications` with
`email_endpoint`, `sender`, `recipients`, optional `credential` (a configured
identity with Azure Communication Email permission), and optional `marker_dir`.
Without `marker_dir`, markers live beside `state_file` under `notifications/`.
The local daemon reconciles incidents after each poll; the gateway can send a
test via `?owner=local`.
