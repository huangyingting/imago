# Provisioning flow

## End-to-end sequence

A normal deployment has two phases: Azure resource reconciliation followed by
Ansible guest reconciliation.

```mermaid
flowchart TD
    Input[Validate deployment parameters and SSH material] --> Preflight[Find Azure CLI, WSL, Ansible or uvx]
    Preflight --> RG[Select subscription and create/update resource group]
    RG --> Exists{VM already exists?}
    Exists -->|No| CreateFlags[Include Standard security and cloud-init]
    Exists -->|Yes| UpdateFlags[Omit create-only properties]
    CreateFlags --> ARM[Deploy Bicep]
    UpdateFlags --> ARM
    ARM --> Outputs[Read public IP and SSH port]
    Outputs --> Stage[Stage ephemeral key, certificate, token, and inventory]
    Stage --> Play[Run ansible/worker.yml]
    Play --> Verify[Verify services and listeners]
    Verify --> Cleanup[Remove temporary controller material]
```

`-SkipGuestConfiguration` intentionally stops after Azure deployment; it does
not run a partial guest play without RAID.

## Controller preflight

`infra/deploy.ps1` validates:

- subscription GUID, resource group, region, VM name, and VM size;
- Spot or Regular priority;
- disk size and allowed storage SKU;
- an administrator account name and an SSH port of 1024 or higher;
- OpenSSH or RFC4716 Ed25519/RSA public key;
- an IPv4 CIDR for SSH exposure;
- matching private key when guest configuration is enabled;
- optional OpenSSH certificate path;
- non-empty Civitai `SecureString` unless model downloads are skipped;
- WSL availability; and
- `ansible-playbook` or fallback `uvx` availability inside WSL.

RFC4716 public keys are converted in memory with `ssh-keygen`; the source file
is not modified. If the private key path is omitted, a public path ending in
`.pub` is mapped to the same path without that suffix.

Preflight occurs before resource creation where practical, reducing the chance
of creating an inaccessible VM.

## Azure reconciliation

The script selects the subscription and creates or updates the resource group.
It probes for the VM to decide whether to supply:

- `applyStandardSecurityType`; and
- `applyBootstrapCustomData`.

Both are true for creation and false for updates. A temporary UTF-8 ARM
parameter file carries the public key and deployment settings, then is deleted
in a `finally` block.

The Bicep deployment creates or reconciles network, public IP, four disks, NIC,
and VM. It outputs the public IP, admin username, VM identity principal ID,
priority, disk settings, LUN list, and SSH port. The wrapper refuses an output
port other than the requested `SshPort`.

## First boot

Cloud-init changes SSH before Ansible connects. Ansible then:

1. waits up to ten minutes for connection;
2. gathers facts;
3. waits for cloud-init to report completion;
4. requires Linux and Debian-family packaging; and
5. records the administrator home and primary group.

## Temporary controller boundary

The wrapper creates a WSL temporary directory and stages:

- SSH private key as mode 0600;
- optional SSH certificate as mode 0644; and
- optional Civitai token using `umask 077`.

The ephemeral inventory contains paths to these files, not secret values. SSH
uses `StrictHostKeyChecking=accept-new` and a repository-local ignored
`known_hosts` file. Windows inventory and WSL temporary files are removed after
Ansible succeeds or fails.

## Guest task order

The playbook imports tasks in this exact order:

```mermaid
flowchart TD
    System[1. System dependencies] --> NVIDIA[2. NVIDIA CUDA]
    NVIDIA --> RAID[3. RAID and /data]
    RAID --> Dev[4. Go, NVM, Node, Copilot]
    Dev --> Shell[5. Zsh and plugins]
    Shell --> Caddy[6. Caddy binary and unit]
    Caddy --> Comfy[7. ComfyUI and CUDA Python environment]
    Comfy --> Nodes[8. Custom nodes]
    Nodes --> Models[9. Verified model assets]
    Models --> ComfySvc[10. Enforce ComfyUI service state]
    ComfySvc --> Krea[11. Install imago last]
```

The numbered list counts imported task groups after preflight. Tags use the
same boundaries: `system`, `nvidia`, `raid`, `developer-tools`, `shell`,
`caddy`, `comfyui`, `custom-nodes`, `models`, `services`, and `imago`.

### 1. System dependencies

Installs compiler/build tools, current kernel headers, Python development and
venv support, Git, GitHub CLI, `curl`, `wget`, `rsync`, `zsh`, PCI tools, and
TLS/build dependencies. It verifies `gh` is executable.

The playbook does not perform a broad distribution upgrade or autoremove.

### 2. NVIDIA CUDA

The task requires an NVIDIA PCI device. It converges the NVIDIA Ubuntu 24.04
keyring and the `cuda`/`nvidia-open` packages independently of whether
`nvidia-smi` already works, so a driver-only or partially installed image is
repaired. When package state changes, default behavior reboots through Ansible,
reconnects, and retries `nvidia-smi`. If `nvidia_manage_reboot: false`, the
play explains the required external reboot and ends before RAID or application
tasks. The operator must restart the VM and rerun the playbook.

### 3. RAID and `/data`

The task waits for `/dev/disk/azure/scsi1/lun0` through `lun3`, resolves stable
paths, and requires four unique block devices.

It then chooses one state:

- **active:** `/dev/md/imago-data` already exists;
- **assemble:** every member has a Linux RAID signature;
- **create:** every member is provably empty; or
- **refuse:** mixed or unknown state.

Creation additionally requires `raid_allow_create: true`. The task creates RAID
0 with metadata 1.2 and a 512 KiB chunk and records that this run created it.
It creates ext4 only with that fresh-array proof. An existing array with no
recognizable filesystem is refused unless the operator supplies the separate
one-run `raid_allow_format_existing: true` recovery opt-in. The task then
persists mdadm/fstab by UUID, starts `data.mount`, and verifies mounted
UUID/type.

### 4. Developer tools

Requires x86-64, installs exact Go from a size- and SHA-256-verified archive,
exposes `go` and `gofmt` system-wide, installs NVM for the administrator, resolves the
current Node.js 24 release, and installs GitHub Copilot CLI if absent.

No GitHub authentication token is installed. Operators authenticate `gh` and
Copilot interactively.

### 5. Shell

Checks out pinned Oh My Zsh and plugin commits without force reset, writes the
managed `.zshrc`, selects the `agnoster` theme, disables automatic Oh My Zsh
updates, configures `/data/hf/cache` and NVM, sets Zsh as login shell, and
validates syntax/environment.

### 6. Caddy

Requires x86-64 and the pinned Go toolchain. It installs pinned xcaddy, builds
pinned Caddy with pinned caddy-security only when installed versions/modules do
not match, verifies the new binary, and atomically installs it.

The task creates the unprivileged account/directories, installs the hardened
unit, and enables it. It does not create a Caddyfile or start/restart the unit.

### 7. ComfyUI

Disables and stops an existing `comfy.service` when the default is in effect,
requires `/data`, checks out the reviewed ComfyUI commit without force reset,
and requires local `HEAD` to match.

It creates `.venv`, installs current CUDA 13.0 PyTorch wheels plus ComfyUI
requirements, writes a loopback-only `run.sh`, and executes a PyTorch CUDA
availability check.

### 8. Custom nodes

Validates manifest version, exact count, unique/safe destinations, GitHub HTTPS
repositories, and full immutable revisions. Each repository is cloned or
updated recursively without force reset, checked against its requested origin
and reviewed commit, and has a root `requirements.txt` installed into the
shared ComfyUI virtual environment. A final `pip check` rejects dependency
conflicts.

### 9. Models

Skipped only when `model_downloads_enabled` is false. The task validates the
reference-worker manifest schema, rejects duplicate destinations, and checks paths,
sizes, hashes, authentication values, and the protected controller token file.
Each asset is revalidated, resumed through `.part`, checked, and atomically
published. Versioned LoRA collection sidecars are copied only after every
requested weight has passed verification, making first deployment and later
repair runs use the same catalog. See [Manifests](manifests.md).

### 10. ComfyUI service

Installs the hardened unit and leaves it disabled and stopped by default.
Set `comfyui_service_enabled=true` to enable it and restart it when ComfyUI,
custom-node, dependency, launcher, or unit content changed. Restart intent is
persisted on the data volume before later validation, retained across failed
provisioning runs, and cleared after the service state is enforced. When
enabled, the play waits up to ten minutes for `127.0.0.1:8080` and verifies
active state.

### 11. Imago handoff

Requires `/data`, updates the persistent monorepo checkout without
force reset, verifies `HEAD == origin/HEAD`, invokes the application installer
with `IMAGO_SERVICE_USER` set to the administrator account,
and requires `imago.service` to be enabled and active.

This is the final imported task by contract.

## Rerun behavior

A full rerun is the normal convergence mechanism. Expected changes include:

- rolling source repositories advancing;
- package dependencies updating within unconstrained ranges;
- services restarting only after their environment changes; and
- invalid model files being replaced.

Expected no-op/reuse behavior includes:

- existing healthy RAID assembled or reused;
- valid model files retained;
- matching Go/Caddy builds retained;
- existing venv retained; and
- pinned Git checkouts retained when unchanged.

A failed Git update caused by local modifications is intentional. Resolve or
preserve the changes manually; do not add force reset merely to make the
playbook green.

## Tag-limited runs

Tags are useful for diagnosis but do not remove dependencies. For example:

- `comfyui` assumes CUDA and `/data` already exist;
- `custom-nodes` assumes the ComfyUI checkout and virtual environment exist;
- `models` assumes `/data/ComfyUI/models` is safe and token material is
  available when required;
- `services` assumes all application files/assets are complete; and
- `imago` assumes models, CUDA, and data preflight can succeed.

Use a full playbook for first provisioning. Use tags only on an already
converged worker after reviewing task prerequisites.

## Completion contract

A successful full run means:

- Azure resources exist with expected network and disk policy;
- SSH is reachable on the configured port and not 22;
- NVIDIA driver/toolkit is active;
- `/data` is the verified four-member RAID 0 mount;
- requested tools and shell configuration are installed;
- Caddy binary/unit is ready but operator configuration may still be absent;
- ComfyUI, custom nodes, dependencies, and requested models are installed;
- ComfyUI listens on loopback and its service is active; and
- Imago's application-owned service is enabled and active.

Caddy active state is intentionally not part of completion until the operator
supplies and validates its configuration.
