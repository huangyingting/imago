# Unified management

The gateway gives operators one local interface for VMs owned by the local
monitor daemon and VMs owned by an Azure Function. It does not execute Azure
VM actions. Each existing worker retains its own credentials, state and
recovery responsibility; the gateway routes controls to that worker.

The gateway's Unix socket is intended for a trusted operator group. It has no
Internet listener. Access to the socket grants the ability to change VM power
policy and service recovery. The Function key is read from a systemd encrypted
credential and is never returned by the API.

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
python3 monitorctl.py disable-service AIJE krea2pipe
python3 monitorctl.py enable-service AIJE krea2pipe
python3 monitorctl.py enable-service AIJE imago
python3 monitorctl.py set-services AIJE imago
python3 monitorctl.py control AIJE managed
python3 monitorctl.py unlock-recovery AIJE
```

The equivalent HTTP routes on the Unix socket are:

- `GET /v1/vms`
- `PUT /v1/vms/{vm}/services` with `{"services":["imago"]}` to atomically replace the set
- `PUT /v1/vms/{vm}/services/{service}` to add or enable monitoring
- `DELETE /v1/vms/{vm}/services/{service}` to disable monitoring
- `PUT /v1/vms/{vm}/control` for the existing VM power-control modes
- `POST /v1/vms/{vm}/unlock-recovery` and `POST /v1/vms/{vm}/enable`

`PUT` of an additional service uses a `systemd_only` work check. Re-enabling a
service from deployment configuration retains its configured work check.
Replacing the set makes it authoritative, so later deployment changes do not
silently add another monitored service.
These routes do not execute guest commands directly and do not change the VM's
power-control mode. The service list is kept in the same process-safe control
model for either backend. Function writes use Blob ETags; local writes use a
file lock and atomic replacement. A missing, corrupt or inaccessible control
file is an error, not an empty set of controls.

Enabling a service authorizes its action owner to restart that unit and apply
the configured failure policy on later polls. Treat access to the gateway and
the Function key as privileged. Service changes are rejected while a queue
shutdown reservation or empty-queue observation is pending for that VM.

Existing separately authorised guest-command routes are not proxied by the
first version of this gateway.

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
