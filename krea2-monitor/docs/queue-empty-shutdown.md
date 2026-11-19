# Automatic queue-empty shutdown

The AgentOS `krea2-queue-stop.timer` checks the VMs currently managed by the
local `krea2-monitor` or the Azure Function monitor every five minutes. It does
not add VMs that an operator has already removed or suspended. A VM configured
in both monitors is skipped until that overlap is resolved. Function VMs in
`observe` or `suspended` mode, or already locked out or disabled, are not
changed by this policy. For local VMs, this queue-empty policy also applies to
VMs whose service-recovery policy uses `observe_only`.

A VM becomes a shutdown candidate only after two empty checks at least five
minutes apart, with the same krea2pipe instance. Each check requires:

- A ready krea2pipe source-mode status with zero pending prompts and no source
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

The scheduled `t2i-prompt-distributor` runs through a coordination wrapper. The
wrapper and watcher share an exclusive lock; the wrapper records assignments
before copying and excludes VMs with a durable shutdown reservation. This
prevents scheduled distribution from assigning files during or after the
shutdown decision. Manual copies or submissions made outside this coordinated
service are not serialized with it.

For local-monitor VMs, the watcher backs up and removes the VM's entry, restarts
and validates the monitor, rechecks the queue, then requests Azure
deallocation. If work appeared before shutdown, it restores the entry. A
reservation survives interruptions and keeps the VM out of scheduled prompt
distribution while an incomplete action is retried.

For Azure Function VMs, the watcher requests `suspended` control with desired
power `deallocated`. This stops monitoring and lets the Function timer perform
and retry the deallocation. The Function applies that request asynchronously,
so manual work added after the request is outside the distribution lock and may
arrive before the VM powers off.

The coordination state is `/var/lib/krea2-queue-stop/state.json`; scheduled
assignment times are in its `assignments/last.json` sibling. The Function key
is stored as a host-encrypted systemd credential. The watcher fails closed if
its state or Function inventory cannot be read. Inspect status and logs with:

```bash
systemctl status krea2-queue-stop.timer krea2-queue-stop.service
journalctl -u krea2-queue-stop.service --since '1 hour ago'
sudo cat /var/lib/krea2-queue-stop/state.json
```

To pause the policy without changing VM state, run
`sudo systemctl disable --now krea2-queue-stop.timer`. To return a VM to normal
monitoring, restore its local monitor entry or set its Function control to
`managed`. The watcher releases its distribution reservation when it observes
that operator action. The automatic empty-queue policy still applies after
monitoring is restored.
