# Operations

This runbook covers deployment, verification, maintenance, and recovery. Read
[Security](security.md) before changing network exposure or credential handling,
and [Provisioning flow](provisioning-flow.md) before using tag-limited runs.

## Prerequisites

### Controller

- Windows PowerShell
- Azure CLI authenticated to the target subscription
- WSL with either `ansible-playbook` or `uvx`
- OpenSSH public/private key pair; optional OpenSSH certificate
- trusted IPv4 CIDR for SSH
- Civitai token when production model downloads are enabled

The generic deployment accepts OpenSSH and RFC4716 public keys. Private key and
certificate paths must remain outside the repository.

### Azure

Confirm before deployment:

- selected VM SKU exists in the region;
- Spot or regular quota is sufficient;
- Spot capacity is currently available when using Spot;
- the operator can create the VM, network, disks, identity, and resource group
  deployment; and
- the chosen `10.44.0.0/16` address space does not conflict with connected
  networks.

### Storage sizing

The default four 128 GiB disks provide about 512 GiB raw RAID 0 capacity. The
pinned model manifest requires about 207.8 GiB before applications,
virtual environments, caches, partial downloads, and generated output.

Four 16 GiB smoke-test disks cannot hold the production model bundle. Pair that
size only with `-SkipModelDownloads`.

## Validate the repository

Configure the repository Python environment before running contract tests, then
execute:

```powershell
Set-Location infra
python -m unittest discover -s tests -v
```

Also run `git diff --check`. The contract suite is static: it validates cross-file
invariants but does not provision Azure or execute GPU workloads.

Before a live deployment, review changes to:

- Bicep parameters/resources and both NSG attachments;
- PowerShell secret staging and cleanup;
- playbook import order;
- RAID decision shell;
- model/custom-node manifests;
- service templates; and
- the application-owned Imago installer revision that the rolling checkout
  will use.

## Generic deployment

Use `infra/deploy.ps1` with explicit subscription, resource group, location,
VM name/size, SSH key, and source CIDR. Supply the Civitai token as a
`SecureString` for a complete production worker.

Important switches:

| Parameter | Meaning |
| --- | --- |
| `VmPriority` | `Spot` by default; `Regular` for capacity-independent runs |
| `DataDiskSizeGB` | Size of each of four disks |
| `OsDiskSizeGB` | Premium SSD OS disk size; defaults to 64 GiB |
| `DataDiskStorageAccountType` | Standard HDD, Standard SSD, or Premium SSD |
| `SshPrivateKeyFile` | Override private key derived by removing `.pub` |
| `SshCertificateFile` | Optional OpenSSH user certificate |
| `AllowExistingRaidFormat` | One-run recovery permission to format an existing array with no recognizable filesystem |
| `SkipModelDownloads` | Intentional asset-free guest setup |
| `SkipGuestConfiguration` | Infrastructure only; no Ansible |

`SkipRaidConfiguration` remains an alias for `SkipGuestConfiguration`; do not
interpret it as “configure everything except storage.”

## VM01 deployment profile

`infra/deploy-vm01.ps1` supplies fixed VM01 values and delegates to the generic
wrapper. It prompts securely for Civitai token unless guest or model setup is
skipped.

Before use, review every fixed value, especially:

- target subscription and region;
- H100 Spot capacity/quota;
- `C:\path\to\worker-key.pub` and `.pem` ownership;
- the required trusted SSH source CIDR; and
- cost/security exception tags.

Narrow SSH to a trusted CIDR whenever practical. Treat the profile as a named
exception, not a template for new workers.

## VM02 deployment profile

`infra/deploy-vm02.ps1` supplies fixed VM02 values for a regional, non-zonal
`Standard_NC40ads_H100_v5` Spot worker in Malaysia West and delegates to the
generic wrapper. It prompts securely for a Civitai token unless guest or model
setup is skipped.

Before use, review current H100 Spot quota and capacity, ownership of
`C:\path\to\worker-key.pub` and `.pem`, and the Internet-wide SSH exception
(`0.0.0.0/0`). No availability zone or set is selected. ARM validation does not
reserve capacity, so a validated deployment may still fail at allocation time.

## VM06 deployment profile

`infra/deploy-vm06.ps1` uses the same regional, non-zonal Malaysia West H100
Spot worker contract as VM02, but targets subscription
`***REMOVED-SUBSCRIPTION***` and names both the resource group and VM
`VM06`. It delegates deployment and guest provisioning to `infra/deploy.ps1`.

Before use, confirm the CLI is authenticated to the intended tenant, verify
H100 Spot quota and live capacity, confirm ownership of `C:\path\to\worker-key.pub` and
`.pem`, and review the explicit `0.0.0.0/0` SSH exception.

## Post-deployment verification

A successful script exit is necessary but perform independent checks.

### Azure resources

Confirm:

- expected VM SKU, priority, region, and Standard security type;
- no availability zone/set unless design changed intentionally;
- system-assigned identity exists with only intended roles;
- four data disks at LUNs 0-3 with expected SKU/size and detach policy;
- OS disk delete policy;
- subnet and NIC NSGs both allow only intended <ssh-port>/80/443 rules;
- no inbound 22 or 8080 rule;
- public IP and SSH source CIDR are correct; and
- no VM extensions were created.

### Guest base and GPU

```bash
ss -H -ltn
nvidia-smi
cloud-init status --long
```

SSH should listen on <ssh-port> and not 22. `nvidia-smi` must report the expected
GPU and active driver.

### RAID and mount

```bash
sudo mdadm --detail /dev/md/imago-data
findmnt /data
lsblk -o NAME,TYPE,SIZE,FSTYPE,MOUNTPOINTS
sudo systemctl status data.mount
```

Require RAID level 0, four active expected members, ext4, and `/data` mounted by
the persisted filesystem UUID.

### Repositories and assets

Confirm ComfyUI and custom-node `HEAD` values match their configured revisions,
and Imago source `HEAD` matches `origin/HEAD`. Then run:

```bash
/data/ComfyUI/.venv/bin/python -m pip check
/data/ComfyUI/.venv/bin/python -c 'import torch; print(torch.cuda.get_device_name(0))'
```

For model assurance, compare final file sizes and hashes to `models.yml`, or
rerun the model tag so Ansible performs the same verification.

### Services

```bash
systemctl is-enabled comfy.service
systemctl is-active comfy.service
systemctl is-enabled imago.service
systemctl is-active imago.service
ss -H -ltn 'sport = :8080'
```

ComfyUI should report `disabled` and `inactive` by default, with no 8080
listener. To opt in for a provisioning run, pass
`-e comfyui_service_enabled=true`; when enabled, the 8080 listener must be
loopback-only. Caddy should be enabled but may be inactive until configured.

## Caddy activation

Provisioning intentionally stops before edge configuration.

1. Create `/etc/caddy/Caddyfile` with reviewed DNS, TLS, authentication, and
   proxy policy.
2. If needed, create `/etc/caddy/caddy.env` with restrictive root/caddy
   ownership and permissions.
3. Validate as the service user without dumping the environment.
4. Start Caddy and inspect logs/listeners.

```bash
sudo -u caddy env \
  HOME=/var/lib/caddy \
  XDG_CONFIG_HOME=/var/lib/caddy/.config \
  XDG_DATA_HOME=/var/lib/caddy/.local/share \
  /usr/bin/caddy validate --config /etc/caddy/Caddyfile
sudo systemctl start caddy
sudo systemctl status caddy
sudo journalctl -u caddy --since today
```

Add `--envfile /etc/caddy/caddy.env` to validation when used. Do not add
`--environ`, which prints environment values.

For unattended Imago MCP clients, follow the
[MCP API-key reverse-proxy runbook](mcp-reverse-proxy.md). It includes the
pinned `caddy-security` syntax, key generation, three-boundary verification,
rotation, revocation, and the OAuth compatibility limit.

## Routine maintenance

### Full convergence

Rerun the generic deployment to reconcile Azure and the full guest. Expect
rolling repositories and some dependencies to advance. Record the repository
commit and resulting upstream revisions in the change record.

### Scoped Ansible maintenance

For an existing worker, copy and edit the ignored inventory or reuse a securely
constructed ephemeral one. Tags are useful for focused work, but dependencies
must already be healthy.

Common examples:

- `--tags models` to revalidate/download model assets;
- `--tags custom-nodes` to update nodes and run `pip check`;
- `--tags caddy` to rebuild/verify the binary and unit;
- `--tags comfyui,services` to update ComfyUI and enforce its disabled state
  (add `-e comfyui_service_enabled=true` to start it); and
- `--tags imago` to update application source and invoke its installer.

Do not use application tags on a worker whose `/data` or CUDA state is unknown.

### Updating sources

Because ComfyUI, custom nodes, and Imago source track default branches, inspect
upstream release notes before routine convergence. Local changes cause a
failure rather than being reset. Commit/preserve or remove those changes
explicitly, then rerun.

### Updating manifests

Follow [Manifests](manifests.md). Review license/source, update contract tests,
verify on a disposable worker, and recalculate storage requirements.

## Failure matrix

| Failure | Interpretation | Safe response |
| --- | --- | --- |
| Azure SKU/Spot allocation unavailable | Capacity, not guest failure | Retry later, select available SKU/region, or use Regular priority |
| SSH timeout after deployment | Cloud-init, NSG/CIDR, key, or VM boot issue | Check boot diagnostics, effective NSGs, source IP, and port <ssh-port> |
| CUDA installed with reboot disabled | Intentional pause | Restart VM externally and rerun full playbook |
| `nvidia-smi` fails after reboot | Driver/GPU/kernel issue | Inspect kernel modules and package logs; do not continue to app tasks |
| RAID refuses a member | Existing/mixed/unknown data detected | Inspect disks; never add force/wipe flags to bypass the guard |
| `/data` not mounted or wrong UUID | Storage contract broken | Repair/assemble array and mount before any application rerun |
| Git checkout does not match its configured revision or `origin/HEAD` | Local change or divergent state | Inspect and resolve explicitly; do not force-reset through Ansible |
| `pip check` fails | Shared custom-node dependency conflict | Reconcile node requirements or manifest; do not start service as “fixed” |
| Model checksum fails | Corrupt/mutable/wrong artifact | Verify source; retain/resume partial or update reviewed manifest |
| Civitai token file rejected | Missing, empty, or unsafe permissions | Create protected 0400/0600 controller file or restage securely |
| ComfyUI listener timeout | Import, model/node, CUDA, or unit failure | Inspect `journalctl -u comfy` and run ComfyUI environment checks |
| Imago installer rollback/failure | Application preflight/runtime issue | Use application installer logs/docs; worker provisioning does not redefine unit |
| Caddy inactive with no Caddyfile | Expected unconfigured state | Create/validate operator configuration, then start |

## RAID incident response

RAID 0 has no degraded safe mode comparable to redundant RAID levels. If any
member is lost, assume the filesystem is lost unless specialist recovery proves
otherwise.

When RAID setup fails:

1. stop ComfyUI and Imago if running;
2. capture `lsblk`, `blkid`, `wipefs -n`, `mdadm --examine`, `mdadm --detail`,
   `findmnt`, and holder-device output;
3. verify Azure LUN-to-disk mapping;
4. do not run `mdadm --create`, `--force`, `wipefs -a`, or `mkfs` against disks
   with needed data;
5. restore/reattach the correct four members when possible; or
6. replace the array and rebuild only after accepting data loss and confirming
   restore/reconstruction sources.

Detached disks survive VM deletion, so a replacement VM can reattach the
existing four disks. The playbook should classify them as RAID members and
assemble them. Back up before attempting unusual recovery.

## Model download recovery

Interrupted downloads remain as `.part` and normally resume. An oversized
partial is removed. A server that rejects range resume causes curl status 33;
the task discards the partial and starts again.

If a full-size partial fails SHA-256, investigate the source before changing the
manifest. Free-space checks account for the existing partial but concurrent
writers can still exhaust the filesystem.

## Service diagnostics

```bash
sudo systemctl status data.mount comfy.service imago.service caddy.service
sudo journalctl -u comfy.service --since today
sudo journalctl -u imago.service --since today
sudo journalctl -u caddy.service --since today
```

For ComfyUI, run imports as `azureuser` inside `.venv`. For Imago, use its
application-owned installer/preflight and engineering docs. For monitor-driven
recovery lockout, use the monitor operations runbook rather than modifying the
guest unit to hide failure.

## Rebuild and rollback

### Guest configuration rollback

Ansible is convergence-oriented, not a general rollback engine. A safe rollback
requires a reviewed repository revision plus compatible upstream artifacts.
Because rolling repositories may have advanced, checking out an older worker
provisioning commit does not automatically restore old ComfyUI/node revisions.

Before rollback:

- preserve `/data` or the four detached disks;
- record current Git revisions and package versions;
- confirm older manifests still reference available immutable assets;
- confirm application installer/state compatibility; and
- test on a disposable or cloned worker where possible.

### VM replacement

The intended recovery path for an irreparably drifted OS is often:

1. stop workload services;
2. record/backup data and disk IDs;
3. detach or preserve the four data disks;
4. replace the VM/OS disk and reconnect the expected LUNs;
5. run full provisioning;
6. allow RAID assembly, never creation, for existing members; and
7. verify data and services before restoring traffic.

Bicep's detach policy protects disks from automatic VM deletion but does not
reattach arbitrary existing disks to a newly named deployment by itself; plan
the replacement explicitly.

### Retirement

Deleting the VM leaves data disks. Inventory and delete them deliberately only
after retention, backup, and legal requirements are satisfied. Revoke keys,
remove DNS, disable public endpoints, remove managed-identity role assignments,
and rotate credentials that were usable from the worker.

## Definition of operationally ready

A worker is ready only when:

- infrastructure and contract tests passed;
- SSH/network policy is independently verified;
- GPU and `/data` are healthy;
- model/custom-node manifests converged or downloads were intentionally skipped
  and the worker is labeled non-production;
- ComfyUI and Imago are enabled and active;
- ComfyUI is loopback-only;
- Caddy is either intentionally inactive or configured and validated;
- monitor configuration references the correct VM/service and starts in
  observation mode where appropriate; and
- the deployment record captures source commit, Azure resource identity, and
  noteworthy rolling upstream revisions.
