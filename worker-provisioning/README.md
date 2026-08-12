# Worker provisioning

This component will automate creation and configuration of Krea 2 worker VMs.
It stays separate from the application and monitor so each has one owner:

- `infra/` creates Azure worker resources such as the VM, data disks, network,
  and managed identity.
- `ansible/` configures the Linux guest over SSH: build dependencies, CUDA,
  RAID and `/data`, developer tools, ComfyUI, and its pinned model assets. The
  krea2 service remains a later provisioning step.
- `models.yml` records model URLs, destinations, exact sizes, and SHA-256
  checksums. Model binaries do not belong in Git.

Bicep creates only Azure resources and the minimum first-boot SSH bootstrap.
All normal guest packages and applications belong in Ansible. The template
contains no VM extensions: cloud-init moves SSH to TCP <ssh-port> on first boot,
while Ansible installs CUDA, Node.js, GitHub Copilot CLI, ComfyUI, and models.

The krea2 systemd unit remains owned by
`../krea2/deploy/install-krea2pipe-service.sh`. Provisioning will invoke that
installer rather than copy or recreate its service definition.

## Current scaffold

`infra/main.bicep` creates a regional, non-zonal worker with:

- Spot priority, `Deallocate` eviction policy, and no maximum-price cap beyond
  the pay-as-you-go price.
- Ubuntu 24.04 LTS x64 Gen2 (`Canonical:ubuntu-24_04-lts:server:latest`).
- Explicit Standard security type, with no availability zone or availability
  set (Azure portal: no infrastructure redundancy required).
- Four 128 GiB Standard HDD LRS data disks on LUNs 0 through 3. Data disks use
  `Detach` on VM deletion so accidental VM replacement does not delete data.
  `DataDiskStorageAccountType` can explicitly select Standard SSD or Premium
  SSD when workload performance justifies the added cost.
- A SCSI disk controller, providing stable Azure LUN paths under
  `/dev/disk/azure/scsi1/` for guest automation.
- A system-assigned managed identity and a public IP. SSH listens on TCP <ssh-port>
  and is restricted to a caller-provided CIDR by separate NSGs attached at both
  the subnet and NIC levels; TCP 22 is not allowed.
- No Azure VM extensions. Create-only cloud-init disables Ubuntu 24.04's
  `ssh.socket`, configures `ssh.service` for TCP <ssh-port>, and verifies TCP 22 is
  no longer listening.

Deploy from PowerShell, choosing the region and VM size:

```powershell
$civitaiToken = Read-Host 'Civitai API token' -AsSecureString

.\worker-provisioning\infra\deploy.ps1 `
  -SubscriptionId '<subscription-id>' `
  -ResourceGroup 'rg-example-worker' `
  -Location 'southeastasia' `
  -VmName 'krea2-worker-01' `
  -VmSize 'Standard_NC24ads_A100_v4' `
  -SshPublicKeyFile "$HOME\.ssh\id_ed25519.pub" `
  -SshSourceAddressPrefix '<your-public-ip>/32' `
  -CivitaiToken $civitaiToken
```

Spot capacity and the selected VM size must be available in the chosen region.
`VmPriority` defaults to `Spot`; each data disk defaults to 128 GiB and
`Standard_LRS` HDD. For a small model-free smoke test, pass
`-DataDiskSizeGB 16` together with `-SkipModelDownloads`; four 16 GiB disks
cannot hold the pinned model bundle. Use `-DataDiskStorageAccountType
StandardSSD_LRS` only when SSD is intentional.
The script derives the private key path by removing `.pub`, preflights Ansible
in WSL before creating Azure resources, deploys the VM, waits for SSH, and runs
the full guest playbook automatically. Specify `-SshPrivateKeyFile` when the private
key uses another path. For an OpenSSH certificate, also pass
`-SshCertificateFile`; the private key is still required. Use
`-SkipGuestConfiguration` only when an infrastructure-only deployment is
intentional. The older `-SkipRaidConfiguration` name remains as an alias. The
deployment reads port <ssh-port> from the Bicep outputs and passes it to Ansible
automatically. Standard security type and cloud-init custom data are supplied
only when creating a VM because Azure treats both properties as create-only.
The Civitai token is accepted as a PowerShell `SecureString`, written only to a
mode-0600 temporary WSL file, referenced by the ephemeral Ansible inventory,
and removed with the staged SSH credentials. It is never stored in this
repository or placed in a download URL. Use `-SkipModelDownloads` only when an
asset-free guest setup is intentional.

The live smoke profile validated on August 12, 2026 used Korea Central,
`Standard_NC4as_T4_v3`, Spot priority, and four 16 GiB `Standard_LRS` HDDs.
The SKU supplied one Tesla T4, 4 vCPUs, 28 GiB RAM, and support for eight data
disks. Spot deployments consume the regional low-priority vCPU quota; this can
be available even when the pay-as-you-go NCASv3_T4 family quota is zero.

Install Ansible or `uv` in WSL before running the deployment. When only `uv`
is present, the script runs `ansible-core` ephemerally through `uvx`. To install
Ansible persistently on Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y ansible-core
```

The template attaches the disks but does not modify their contents. Ansible
performs all guest configuration after Azure returns the public IP.

The Ansible playbook verifies SSH, privilege escalation, and the supported
guest operating system, then creates or assembles `/dev/md/krea2-data` as RAID
0 across LUNs 0 through 3. It creates ext4, persists the array in
`/etc/mdadm/mdadm.conf`, persists the filesystem by UUID in `/etc/fstab`, and
starts the generated `data.mount` unit.

The playbook also installs:

- Essential build tools, the active kernel headers, `python3-dev`, Python venv
  support, Git, curl, wget, and related runtime packages.
- The NVIDIA CUDA repository keyring for Ubuntu 24.04 and the `cuda` package.
  This is the repeatable equivalent of the proven manual `cuda-keyring` plus
  `apt install cuda` procedure. It intentionally does not run a broad
  `apt upgrade` or `apt autoremove`.
- NVM `v0.40.6`, Node.js 24, and `@github/copilot` for the administrator
  account. NVM is per-user under `~/.nvm`; no GitHub token is stored. Run
  `copilot` and use `/login` interactively when authentication is needed.
- Pinned ComfyUI `v0.32.0` at `/data/ComfyUI`, with its Python environment at
  `/data/ComfyUI/.venv` and current official NVIDIA PyTorch wheels from the
  CUDA 13.0 (`cu130`) index.
- Eleven pinned model assets under `/data/ComfyUI/models`: Moody Krea 2 Mix and
  Krea 2 Turbo BF16 in `diffusion_models`, the Qwen image VAE in `vae`, Qwen3-VL
  4B BF16 and Qwen3-VL 4B Abliterated ComfyUI v1.0 in `text_encoders`, three
  image upscalers in `upscale_models`, and the SeedVR2 7B FP16, mixed-FP8 7B,
  and FP16 VAE files in `SEEDVR2`. Together they require 92,010,542,460 bytes
  (about 85.7 GiB), excluding temporary and application files. The SeedVR2
  files are ready for the separate `ComfyUI-SeedVR2_VideoUpscaler` custom node;
  this provisioning component does not install that node.

Model downloads run directly on the worker with redirect handling, retries,
and `.part` resume support. A file is atomically published to its final name
only after its exact byte size and SHA-256 match `models.yml`. Existing final
files are revalidated, corrupt files are removed, and secrets are suppressed
from Ansible output. The Civitai asset uses the official Bearer authorization
header; the ten other assets are public downloads pinned to source revisions.

On the first CUDA installation, Ansible reboots the VM and reconnects before
verifying `nvidia-smi`. `nvidia_manage_reboot` defaults to `true`. Set it to
`false` only for a controlled external reboot, such as an Azure Run Command
smoke test. In that mode the play ends cleanly after CUDA installation;
restart the VM and rerun the playbook to complete RAID, developer tools, and
ComfyUI.

Copy `ansible/inventory.example.yml` to the ignored `ansible/inventory.yml`,
update the connection values, and create the controller-side Civitai token file
referenced by the inventory with mode 0600. Then run from WSL or another Linux
environment with Ansible installed:

```bash
cd worker-provisioning/ansible
ansible-playbook worker.yml
```

`raid_allow_create: true` is the explicit one-time permission to initialize
new disks. Even with permission, the task refuses disks containing partitions,
filesystems, mounts, holder devices, unknown signatures, or a mixture of empty
and RAID-member disks. It never uses `mdadm --force` or wipes existing data.
Later runs verify or assemble the same array and remain idempotent.

RAID 0 provides about 512 GiB raw capacity and aggregate throughput, but no
redundancy: losing any member loses the whole array. The `nofail` mount option
allows Ubuntu to boot when the array is unavailable; `krea2pipe` then waits and
retries `data.mount` instead of writing to the OS disk.

Both regular SSH keys and OpenSSH certificates are supported by the inventory
example. The deployment also converts RFC4716 (`BEGIN SSH2 PUBLIC KEY`) public
keys to OpenSSH format in memory. Private keys and issued certificates must
remain outside this repository. For direct access outside Ansible, connect
with `ssh -p <ssh-port>`.

## Provisioning order

Guest automation runs in this order:

1. Create the worker VM and attach data disks with `infra/deploy.ps1`.
2. Connect with Ansible over SSH.
3. Install system/build dependencies and the NVIDIA CUDA stack; reboot once
  when the driver is first installed.
4. Safely create or assemble RAID 0 and mount it at `/data`.
5. Install NVM, Node.js 24, and GitHub Copilot CLI for the administrator.
6. Install pinned ComfyUI and verify PyTorch can access CUDA.
7. Download and verify the pinned ComfyUI model assets.
8. A later task can invoke the krea2-owned service installer.

The Ansible implementation stays flat: `worker.yml` imports `tasks/system.yml`,
`tasks/nvidia.yml`, `tasks/raid.yml`, `tasks/developer-tools.yml`, and
`tasks/comfyui.yml`, then `tasks/models.yml`. Add roles only when tasks are
genuinely reused. RAID must remain before ComfyUI and models so large assets
cannot accidentally land on the OS disk.

RAID automation identifies Azure disks by stable LUN paths, refuses unknown
existing data, and requires an explicit opt-in before first-time destructive
initialization. It follows the durable parts of Microsoft's Linux RAID guidance
(`mdadm`, UUID-based `fstab`, and mount verification) while replacing its old
`/dev/sdX` assumptions with Azure LUN paths.

Model data is downloaded directly by the worker, never relayed through Git.
