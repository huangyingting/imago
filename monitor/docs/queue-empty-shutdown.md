# Automatic queue-empty shutdown

## Scope and eligibility

The `imago-queue-stop.timer` on the local monitor host checks the VMs currently managed by the
local `imago-monitor` or the Azure Function monitor every five minutes. It does
not add VMs that an operator has already removed or suspended. A VM configured
in both monitors is skipped until that overlap is resolved. Function VMs in
`observe` or `suspended` mode, or already locked out or disabled, are not
changed by this policy. For local VMs, this queue-empty policy also applies to
VMs whose service-recovery policy uses `observe_only`.

By default, only VMs with Imago service monitoring enabled are eligible.
`IMAGO_QUEUE_STOP_ADDITIONAL_VMS` can explicitly opt managed VMs into this
policy without enabling their service monitoring. The same drain proof,
coordination and control-generation checks apply to these VMs.

## Empty-queue verification

A VM becomes a shutdown candidate only after two empty checks at least five
minutes apart, with the same imago instance. Each check requires:

- A ready imago source-mode status with zero pending prompts and no source
  or submitted job currently running.
- Zero queued and running submitted jobs. Idle generation does not block
  shutdown.
- The current prompt files and their metadata to match the active source
  index, and the index itself to contain zero pending prompts. The status and
  job APIs are checked again after the scan.
- No scheduled prompt assignment to that VM since the first empty check or in
  the previous five minutes.

An unavailable API, SSH failure, unrecognized source configuration, malformed
response, changed file or inconsistent index is indeterminate and never counts
as an empty queue. The watcher checks again before requesting shutdown.

## Coordination with prompt distribution

The scheduled `t2i-prompt-distributor` runs through a coordination wrapper. The
wrapper and watcher share an exclusive lock; the wrapper records assignments
before copying and excludes VMs with a durable shutdown reservation. This
prevents scheduled distribution from assigning files during or after the
shutdown decision. Manual copies or submissions made outside this coordinated
service are not serialized with it.

## Shutdown execution

For local-monitor VMs, the watcher rechecks the queue and writes `suspended`
with desired power `deallocated` to the configured local control file. The VM
entry stays in the monitor configuration; the daemon alone performs the Azure
action. A missing local `global.control_file` fails closed. A reservation
survives interruptions and keeps the VM out of scheduled prompt distribution
while an incomplete action is retried.

For Azure Function VMs, the watcher requests the same `suspended` control with
desired power `deallocated`. The timer performs and retries the deallocation.
Both deployments use per-VM `expected_generation` so an operator change made
during a probe is not overwritten. Both wait for the owner's acknowledged
generation and `PowerState/deallocated` before retiring the reservation.
Manual work added after the request is outside the distribution lock and may
arrive before the VM powers off.

The coordination state is `/var/lib/imago-queue-stop/state.json`; scheduled
assignment times are in its `assignments/last.json` sibling.

## Configuration and credentials

The Function key is stored as a host-encrypted systemd credential. The watcher
reads `/etc/imago-monitor/config.yaml` and its access settings from
`/etc/imago-monitor/queue-stop.env` (template:
`systemd/queue-stop.env.example`):

| Variable | Meaning |
|---|---|
| `IMAGO_QUEUE_STOP_FUNCTION_URL` | Function management API base, such as `https://<function-app>.azurewebsites.net/api` (required) |
| `IMAGO_QUEUE_STOP_ACCOUNT` | Local operator account that owns the Azure CLI sign-in and the probe SSH key (required) |
| `IMAGO_QUEUE_STOP_SSH_DOMAIN` | DNS suffix; a guest is reached as `<vm-name>.<domain>` with the VM name in lower case (required) |
| `IMAGO_QUEUE_STOP_SSH_PORT` | Guest SSH port (default 22) |
| `IMAGO_QUEUE_STOP_SSH_USER` | Guest login (default: the operator account) |
| `IMAGO_QUEUE_STOP_SSH_KEY`, `IMAGO_QUEUE_STOP_KNOWN_HOSTS` | Default to `~<operator>/.ssh/imago-queue-stop` and `~<operator>/.ssh/imago-queue-stop-known-hosts` |
| `IMAGO_QUEUE_STOP_ADDITIONAL_VMS` | Optional comma-separated names of managed VMs eligible even when Imago service monitoring is disabled |
| `IMAGO_QUEUE_STOP_ENTRA_SCOPE` | Optional Entra scope; when set, the watcher calls the Function with an Azure CLI access token for that scope instead of the Function key |
| `IMAGO_MONITOR_CONFIG` | Monitor configuration path |

## Probe key and distributor wiring

The watcher refuses to start without the required values. The probe key is
restricted on each guest to the fixed, root-owned queue-proof program; it
cannot provide a shell or transfer files. Guest host keys are obtained through
authenticated Azure RunCommand and pinned in the known-hosts file. The SSH
files must be readable by the operator account. The proof program runs
Imago's own check, `/usr/local/libexec/imago-service --check-source-drained`,
which the Imago installer provides. It reads the service status and job
counts, checks the source index read-only against the configured prompt
files, and reads the status again; it prints
`{"empty": <bool>, "instance_id": "<id>"}` and fails when it cannot decide.
Re-running the probe installer replaces an earlier proof program. VMs whose
monitored service is not Imago are excluded unless explicitly opted in.

The restricted probe key is installed by the
`.github/workflows/install-imago-queue-probes.yml` workflow. It reads two
repository secrets: `IMAGO_QUEUE_PROBE_USER`, the guest account that receives
the key, and `IMAGO_QUEUE_PROBE_TARGETS`, a JSON list such as
`[{"vm": "<VM-NAME>", "subscription": "<subscription-id>", "resource_group":
"<resource-group>"}]` (`resource_group` defaults to the VM name). The job log
masks these values and reports each target by its position in that list.

The scheduled distributor runs through the
`systemd/t2i-distributor-queue-stop.conf` drop-in, which reads
`PROMPT_DISTRIBUTOR_PYTHON` and `IMAGO_PROMPT_DISTRIBUTOR_SCRIPT` from
`/etc/imago-monitor/distributor.env`.

The prompt distributor needs a separate credential with permission to transfer
files; the read-only queue proof key cannot be used for that purpose. A missing
or invalid distribution credential causes delivery to fail rather than making
the queue proof key writable. The watcher fails closed if its state or Function
inventory cannot be read.

## Operations and recovery

Inspect status and logs with:

```bash
systemctl status imago-queue-stop.timer imago-queue-stop.service
journalctl -u imago-queue-stop.service --since '1 hour ago'
sudo cat /var/lib/imago-queue-stop/state.json
```

To pause the policy without changing VM state, run
`sudo systemctl disable --now imago-queue-stop.timer`. To return a VM to normal
monitoring, set its local or Function control to `managed`. The watcher
releases its distribution reservation when it observes that operator action.
The automatic empty-queue policy still applies after
monitoring is restored.
