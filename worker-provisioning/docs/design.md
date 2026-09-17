# Design

## Purpose

Worker provisioning turns an Azure GPU VM and four empty managed disks into a
repeatable Krea 2 execution host. It creates infrastructure, configures an
Ubuntu guest, validates GPU and storage readiness, installs ComfyUI and its
assets, and finally hands application installation to the Krea2Pipe-owned
installer.

The system optimizes for safe reruns and explicit failure rather than silently
repairing unknown state. A failed run should leave enough evidence and partial
artifacts for an operator to diagnose and resume without wiping data or
publishing unverified software.

## Design goals

### Keep ownership boundaries explicit

The system has three owners:

1. **Bicep owns Azure resources:** VM, OS disk, four data disks, VNet, public
   IP, NIC, dual NSGs, first-boot SSH bootstrap, and managed identity.
2. **Ansible owns guest configuration:** packages, CUDA, RAID, developer tools,
   shell, Caddy binary/unit, ComfyUI, custom nodes, models, and service startup.
3. **Krea2 owns the application service:** worker provisioning updates the
   monorepo checkout and calls `install-krea2pipe-service.sh` last.

This prevents Bicep from becoming a guest configuration system and prevents
worker provisioning from duplicating application runtime policy.

### Protect data before maximizing automation

RAID creation and filesystem creation are the only intentionally destructive
storage operations. RAID creation requires both:

- all four stable Azure LUN paths to resolve to unique, provably empty block
  devices; and
- explicit `raid_allow_create: true` permission.

The playbook refuses mounted members, partitions, child devices, filesystem or
unknown signatures, holder devices, and mixed empty/RAID-member sets. It never
uses `mdadm --force` or `wipefs -a`.

Filesystem creation normally requires proof that the current run created the
array from those empty members. Formatting an existing array requires the
separate `raid_allow_format_existing: true` recovery opt-in. Existing RAID
members are assembled and verified rather than recreated. A mounted `/data`
must match the expected filesystem UUID and type before later software can
write there.

### Make `/data` a hard application boundary

Large, replaceable, or persistent worker content belongs on the four-disk data
volume:

- `/data/ComfyUI` and its virtual environment;
- `/data/ComfyUI/models` and custom nodes;
- `/data/hf/cache`;
- `/data/krea2-source`; and
- the Krea2Pipe installation under `/data/krea2`.

RAID configuration precedes every data-consuming task. ComfyUI and Krea2Pipe
explicitly require the mount. This prevents a missing array from silently
filling the OS disk.

The four Azure data disks use `deleteOption: Detach`, so replacing the VM does
not automatically delete their data. The OS disk and NIC are replaceable.

### Separate integrity from availability

RAID 0 combines capacity and throughput but provides no redundancy. Losing one
member loses the array. This is acceptable only because the contents are
reconstructible from source repositories and manifests, or otherwise protected
by an external backup policy.

The filesystem uses `nofail` so Ubuntu can boot without the array. Services
must still depend on or verify `data.mount`; bootability must not become
permission to write workload data to the OS disk.

### Verify before publishing

Model files are never trusted solely because a download command succeeded.
Each manifest entry has an exact byte count and SHA-256. Downloads use a
resumable `.part` path, and the final name appears only after both values match.
Existing final files are revalidated on every provisioning run; corrupt files
remain in place until a fully downloaded and verified replacement can be
atomically published.

Pinned tool archives and Caddy builds are similarly verified before replacing
installed paths. This creates a consistent rule: consumers should see either
the previous valid artifact or the new verified artifact, not an incomplete
one.

### Fail on source drift instead of discarding work

ComfyUI and every custom node use reviewed full Git commit IDs. Ansible uses
`force: false` and requires local `HEAD` to equal the configured immutable
revision. The monorepo checkout still follows its remote default branch,
requires local `HEAD` to equal `origin/HEAD`, and fails on local drift.

Provisioning does not force-reset local modifications or hide a divergent
state. An operator must resolve drift explicitly, and third-party runtime code
advances only through a reviewed repository change.

Pinned components use a different policy:

- Go archive version, size, and SHA-256;
- Oh My Zsh and plugin commits;
- NVM, xcaddy, Caddy, and caddy-security versions;
- ComfyUI and custom-node Git commits;
- model URLs/revisions, sizes, and SHA-256 values.

### Bound public exposure

The generic infrastructure opens only:

- SSH TCP <ssh-port> from an operator-supplied IPv4 CIDR;
- HTTP TCP 80 from the Internet; and
- HTTPS TCP 443 from the Internet.

TCP 22 and 8080 are absent from both subnet and NIC NSGs. ComfyUI binds only to
`127.0.0.1:8080`; Caddy is the intended public edge. Caddy is installed and
enabled, but the operator owns its configuration and it cannot start without
`/etc/caddy/Caddyfile`.

### Keep secrets ephemeral

The deployment accepts the Civitai token as a PowerShell `SecureString`, stages
it in a mode-0600 WSL temporary directory, references only its path from the
ephemeral inventory, creates short-lived guest header files with `no_log`, and
removes both controller and guest temporary material.

SSH private keys and optional certificates follow the same temporary staging
boundary. Neither belongs in the repository or persistent inventory generated
by the deployment wrapper.

### Support interruption and rerun

Provisioning can be interrupted by Spot eviction, network failure, a required
CUDA reboot, a large model transfer, or upstream Git changes. Tasks therefore
prefer idempotent modules, exact state checks, resumable downloads, and
post-action verification.

Idempotent does not mean immutable:

- rolling Git repositories may advance on every run;
- Python requirements may resolve newer dependency versions;
- Node.js 24 resolves the current remote Node 24 release;
- CUDA package state follows the configured NVIDIA repository; and
- service handlers restart services only when their runtime inputs change;
  ComfyUI persists that restart intent until validation and restart both
  succeed, so a failed provisioning run cannot lose it.

Operators should treat a provisioning run as a controlled rolling update, not
as a bit-for-bit image rebuild.

## Key design decisions

### Why Bicep does not install the guest

Azure custom data is create-only and first-boot focused. Bicep uses it only to
move SSH from port 22 to <ssh-port> and verify the listener. Normal package and
application configuration belongs in Ansible where it can be rerun, tested,
and ordered against storage and reboots.

The template creates no VM extension. This removes a second guest-execution
mechanism and avoids overlapping ownership with SSH/Ansible.

### Why create-only properties are conditional

Standard security type and custom data are supplied only when the VM does not
already exist. Azure treats these properties as immutable or create-only; the
PowerShell wrapper probes for the VM and disables them on incremental updates.

### Why SSH has two NSGs

The same rule set is attached at subnet and NIC scopes. The effective exposure
is explicit at both boundaries and contract tests ensure they remain aligned.
This duplication increases review burden, so changes must update the shared
Bicep rule array rather than one scope independently.

### Why Caddy configuration is manual

DNS names, certificate policy, identity provider settings, and authorization
rules are environment-specific and may contain secrets. Provisioning owns a
verified binary and hardened unit, while operators own `/etc/caddy/Caddyfile`
and optional `/etc/caddy/caddy.env`.

`ConditionPathExists` allows the service to be enabled without producing a
failed unit before configuration exists.

### Why Krea2Pipe is installed last

The application expects data, models, CUDA, and its service prerequisites to be
ready. Running the application installer last ensures it sees the completed
worker contract and prevents worker provisioning from redefining its systemd
recovery behavior.

## Safety invariants

1. RAID is configured before Caddy, ComfyUI, custom nodes, models, and Krea2.
2. First-time RAID creation requires explicit permission and four empty disks.
3. Unknown or mixed disk state is never wiped or forced into an array.
4. `/data` must be mounted before ComfyUI or Krea2 source installation.
5. Final model paths contain only size- and SHA-256-verified data.
6. Authenticated model URLs never contain tokens.
7. Temporary token/header files are removed even after failures.
8. Git updates do not force-reset local changes.
9. ComfyUI listens only on loopback; public 8080 is not opened.
10. Caddy cannot start until an operator supplies a Caddyfile.
11. LoRA collection sidecars are published only after their weights verify.
12. Krea2Pipe's application-owned installer is the final imported task.
13. A newly installed NVIDIA driver is verified only after reboot; a deferred
    reboot ends the play before storage/application work continues.
14. SSH port 22 is disabled and port <ssh-port> is verified during first boot.
15. Data disks detach rather than delete when the VM is removed.

## Non-goals

Worker provisioning does not:

- schedule jobs or monitor service health after provisioning;
- guarantee Spot capacity or prevent eviction;
- provide RAID redundancy or backups;
- configure Caddy DNS, TLS, reverse proxy, or authentication policy;
- pin ComfyUI, custom nodes, Krea2 source, Node 24 patch releases, or every
  Python dependency to immutable revisions;
- preserve arbitrary local Git changes while also guaranteeing an update;
- expose ComfyUI directly to the Internet;
- support Windows, non-Debian guests, non-`azureuser` application installation,
  or non-x86-64 pinned toolchains; or
- perform an automatic destructive rollback of disks or data.

## Change policy

Changes to disk discovery, RAID decisions, task ordering, model publication,
secret staging, network rules, or service ownership are contract-sensitive.
They require updates to `tests/test_raid_contract.py` and the relevant
engineering documents.

Manifest changes require source-license review, immutable URLs where possible,
exact size/checksum verification, storage-capacity review, and a successful
worker-side installation test.
