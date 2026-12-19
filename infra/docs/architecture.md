# Architecture

## System context

Worker provisioning spans an Azure control plane, a Windows/WSL controller,
and an Ubuntu GPU guest. The resulting worker hosts private ComfyUI and
Imago services, with optional public access mediated by operator-configured
Caddy.

```mermaid
flowchart LR
    Operator[Operator] --> PS[PowerShell deploy.ps1]
    PS --> CLI[Azure CLI]
    PS --> WSL[WSL Ansible]
    CLI --> ARM[Azure Resource Manager]
    ARM --> Azure[VM, disks, VNet, NSGs, public IP]
    WSL -->|SSH <ssh-port>| Guest[Ubuntu GPU worker]
    Guest --> RAID[RAID 0 mounted at /data]
    RAID --> Comfy[ComfyUI 127.0.0.1:8080]
    RAID --> Krea[Imago service]
    Internet[Internet 80/443] --> Caddy[Caddy operator configuration]
    Caddy --> Comfy
    Monitor[imago-monitor] -->|Azure VM control + RunCommand| Guest
```

## Layer ownership

### Azure infrastructure

`infra/azure/main.bicep` creates regional, non-zonal resources:

- a Standard static public IP;
- a `10.44.0.0/16` VNet and `10.44.0.0/24` worker subnet;
- one subnet NSG and one NIC NSG using the same rules;
- a NIC with dynamic private IP and attached public IP;
- four empty managed data disks;
- an Ubuntu 24.04 x64 Gen2 VM with a 64 GiB Premium SSD OS disk by default
  (configurable, e.g. 128 GiB for VM05); and
- a system-assigned managed identity.

The default VM priority is Spot with `Deallocate` eviction and `maxPrice: -1`.
Regular priority is supported for capacity-independent tests. The template does
not select a zone or availability set.

Each data disk defaults to 128 GiB Standard SSD LRS, uses SCSI LUN 0 through 3,
disables public network access, and detaches on VM deletion. Supported SKU
overrides are Standard HDD, Standard SSD, and Premium SSD.

### First-boot bootstrap

Cloud-init writes and runs one SSH configuration script. It:

1. writes `Port <ssh-port>` under `sshd_config.d`;
2. validates effective sshd configuration;
3. disables Ubuntu's `ssh.socket` when present;
4. enables and restarts `ssh.service`;
5. verifies a listener on <ssh-port>; and
6. fails if port 22 still listens.

No Azure VM extension executes guest configuration. Standard security type and
custom data are enabled only for initial creation because Azure does not permit
normal in-place updates to those properties.

### Deployment controller

`infra/deploy.ps1` is the operational bridge:

- validates parameters and SSH key material;
- converts RFC4716 public keys to OpenSSH in memory;
- selects the Azure subscription and creates the resource group;
- determines whether the VM already exists;
- writes a temporary ARM parameter file;
- deploys Bicep and reads output public IP/SSH port;
- stages private key, optional SSH certificate, and Civitai token in a WSL
  temporary directory;
- writes an ephemeral JSON Ansible inventory;
- runs `ansible-playbook`, or `uvx --from ansible-core ansible-playbook`; and
- removes temporary Windows and WSL files in `finally` paths.

The controller rejects an existing VM unless all four attachments have the
exact expected disk IDs, names, LUNs, sizes, and SKUs. The generated inventory
grants `raid_allow_create: true` only to initialize proven-empty members.
Formatting an already-created array requires the separate, default-false
`raid_allow_format_existing` recovery opt-in.

### Guest configuration

`ansible/worker.yml` is a flat ordered play. It waits for SSH and cloud-init,
gathers facts, asserts Debian-family Linux with `azureuser`, records account
paths, and imports focused task files.

The flat structure is intentional: ordering is a core safety property and the
tasks are not reused as independent roles.

## Guest filesystem layout

```text
/
├── etc/
│   ├── caddy/                       # operator-owned Caddyfile/env
│   ├── mdadm/mdadm.conf             # persisted array definition
│   ├── systemd/system/
│   │   ├── caddy.service
│   │   ├── comfy.service
│   │   └── imago.service        # application-owned installer
│   └── fstab                        # /data by filesystem UUID
├── usr/
│   ├── bin/caddy                    # verified custom Caddy binary
│   └── local/go                     # pinned Go toolchain
├── var/lib/caddy/                   # unprivileged Caddy state
└── data/                            # ext4 on /dev/md/imago-data
    ├── ComfyUI/
    │   ├── .venv/
    │   ├── custom_nodes/
    │   ├── models/
    │   └── run.sh
    ├── hf/cache/
    ├── imago/
    │   ├── imago.toml               # active configuration
    │   ├── media/                   # generated images (source, jobs, idle, evaluations)
    │   ├── prompts/                 # source prompt inputs
    │   ├── state/                   # recipes and SQLite queues
    │   ├── training/                # optional training workspace
    │   └── runtime/                 # releases, current, bin, cache, logs, source checkout
```

The data mount persists by filesystem UUID in `/etc/fstab`; the RAID definition
persists by mdadm UUID. `data.mount` is started and verified before downstream
tasks.

## Service architecture

### ComfyUI

ComfyUI runs as `azureuser` from `/data/ComfyUI/.venv`. `run.sh` binds only to
`127.0.0.1:8080`. The hardened unit:

- starts after cloud-init, `data.mount`, local filesystems, and NVIDIA
  persistence;
- wants the data mount and NVIDIA persistence service;
- restarts on failure after 30 seconds with a five-start/five-minute limit;
- uses `ProtectSystem=strict`, `ProtectHome=true`, `PrivateTmp=true`, and
  `NoNewPrivileges=true`; and
- permits writes only under `/data/ComfyUI`.

The service is created and started only after ComfyUI, custom nodes, and model
assets are installed.

### Caddy

Caddy is built from pinned Caddy, xcaddy, and caddy-security versions. It runs
as a dedicated `caddy` user with state under `/var/lib/caddy` and only the
capabilities required for network binding/administration.

Provisioning enables the unit but does not create a Caddyfile or start the
service. `ConditionPathExists=/etc/caddy/Caddyfile` keeps the unconfigured unit
from failing at boot. Public ports 80 and 443 are available for an operator to
configure TLS, identity, and reverse proxying to loopback ComfyUI.

### Imago

The final Ansible task updates `/data/imago/runtime/source` to `origin/HEAD` and invokes
`app/deploy/install-imago-service.sh` with a pinned `uv` installer
version. The external installer owns:

- `/data/imago` application installation;
- `/data/ComfyUI/models` integration;
- GPU/data preflight behavior;
- the `imago.service` unit; and
- bounded local recovery policy.

Worker provisioning verifies the resulting unit is enabled and active but does
not reproduce its service definition.

## Software and source policy

| Component | Update policy |
| --- | --- |
| Ubuntu image | Azure `latest` for Ubuntu 24.04 server at VM creation |
| CUDA | Current `cuda` package from configured NVIDIA Ubuntu 24.04 repository |
| Go | Pinned version, archive byte size, and SHA-256 |
| NVM | Pinned installer version; installed once if absent |
| Node.js | Current remote release in major line 24 |
| GitHub Copilot CLI | Installed globally when absent; not version-pinned |
| Oh My Zsh/plugins | Pinned Git commits, no force reset |
| Caddy/xcaddy/security | Pinned versions, built and verified |
| ComfyUI | Reviewed full Git commit, no force reset |
| Custom nodes | Reviewed full Git commits, no force reset |
| Models/LoRA | Immutable/revisioned URL where available, exact size and SHA-256 |
| Imago source | Rolling remote default branch, no force reset |
| Imago `uv` | Version passed to application installer |

This hybrid model should be visible in change reviews: not every successful
rerun produces an identical machine.

## Network boundaries

The shared NSG rule set is applied at subnet and NIC scopes:

| Port | Source | Purpose |
| ---: | --- | --- |
| <ssh-port>/TCP | Operator-supplied IPv4 CIDR | SSH/Ansible |
| 80/TCP | Internet | Optional Caddy HTTP handling |
| 443/TCP | Internet | Optional Caddy HTTPS |
| 8080/TCP | Not allowed | ComfyUI is loopback-only |
| 22/TCP | Not allowed | First-boot bootstrap moves SSH |

The public IP is intentional. Operators should restrict SSH to a trusted `/32`
or narrow CIDR. The VM01 and VM03 profiles require an operator-supplied
source CIDR and have no Internet-wide default. The VM02 profile's `0.0.0.0/0`
value is a documented exception, not a recommended generic setting.

## Identity boundaries

The Azure VM receives a system-assigned managed identity, but guest
provisioning authenticates over SSH. The current Bicep does not assign Azure
RBAC roles to the VM identity; downstream workloads must receive only the
roles they actually require through separately reviewed infrastructure.

GitHub CLI and Copilot authentication are interactive and per-user. The
playbook installs clients but stores no GitHub token.

Civitai authentication exists only for model acquisition and travels through
an ephemeral controller file and ephemeral guest header file.

## Integration with monitoring

Worker provisioning establishes the guest-side contract consumed by
`imago-monitor`:

- an Azure VM with VM Agent/RunCommand support;
- a configured `imago.service`;
- bounded systemd restart behavior;
- durable data/model paths; and
- a service that can report active/failed state.

Monitoring owns later VM start/deallocate and service recovery. Provisioning
should not attempt to duplicate cloud recovery or monitor state.

## Contract tests

`tests/test_raid_contract.py` is a cross-file static contract suite. It protects
infrastructure defaults, SSH/network policy, credential staging, RAID guards,
task order, pinned tools, Git behavior, manifest entries, model publication,
service hardening, and application handoff.

It does not replace a live Azure/GPU smoke test. Static tests can prove that the
intended commands and ordering exist, not that a chosen SKU has capacity or a
third-party repository remains compatible.
