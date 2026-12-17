# Worker provisioning

This component will automate creation and configuration of Krea 2 worker VMs.
It stays separate from the application and monitor so each has one owner:

- `infra/` creates Azure worker resources such as the VM, data disks, network,
  and managed identity.
- `ansible/` configures the Linux guest over SSH: build dependencies, CUDA,
  RAID and `/data`, developer tools, Zsh, Caddy, ComfyUI,
  rolling custom-node sources, and pinned model assets. The krea2 service
  installer runs as the final provisioning step.
- `custom-nodes.yml` records custom-node repository URLs and destination names.
- `models.yml` records the VM02-derived model URLs, destinations, exact sizes,
  and SHA-256 checksums. Versioned LoRA sidecars live under `lora-catalog/`;
  model binaries do not belong in Git.

Bicep creates only Azure resources and the minimum first-boot SSH bootstrap.
All normal guest packages and applications belong in Ansible. The template
contains no VM extensions: cloud-init moves SSH to TCP <ssh-port> on first boot,
while Ansible installs CUDA, Go, Node.js, GitHub CLI, GitHub Copilot CLI, Zsh
with Oh My Zsh, a custom Caddy service, ComfyUI, and its custom-node sources
and models.

The krea2 systemd unit remains owned by
`../krea2/deploy/install-krea2pipe-service.sh`. Provisioning updates the
persistent monorepo checkout at `/data/krea2-source` from its remote default
branch and invokes that installer last rather than copy or recreate its service
definition.

## Engineering documentation

The focused engineering guides complement this deployment-oriented README:

- [Documentation index](docs/README.md) — reading order, terminology, and
  source-of-truth ownership.
- [Design](docs/design.md) — goals, safety invariants, reproducibility choices,
  and non-goals.
- [Architecture](docs/architecture.md) — Azure, controller, guest, filesystem,
  service, network, and identity boundaries.
- [Provisioning flow](docs/provisioning-flow.md) — exact Azure-to-Ansible task
  sequence, reboot/resume behavior, and completion contract.
- [Manifests](docs/manifests.md) — custom-node and model schemas, validation,
  integrity checks, and update workflow.
- [Security](docs/security.md) — exposed surfaces, secret lifecycle,
  supply-chain posture, and exceptional named deployment profiles.
- [Operations](docs/operations.md) — deployment verification, maintenance,
  incident response, rebuild, and retirement.

Azure resources are owned by Bicep, guest configuration by Ansible, requested
nodes and assets by their manifests, `krea2pipe.service` by the application
installer, and Caddy DNS/TLS/authentication policy by the operator.

## Current scaffold

`infra/main.bicep` creates a regional, non-zonal worker with:

- Spot priority, `Deallocate` eviction policy, and no maximum-price cap beyond
  the pay-as-you-go price.
- Ubuntu 24.04 LTS x64 Gen2 (`Canonical:ubuntu-24_04-lts:server:latest`).
- Explicit Standard security type, with no availability zone or availability
  set (Azure portal: no infrastructure redundancy required).
- Four 128 GiB Standard SSD LRS data disks on LUNs 0 through 3. Data disks use
  `Detach` on VM deletion so accidental VM replacement does not delete data.
  `DataDiskStorageAccountType` can explicitly select Standard HDD or Premium
  SSD when a deployment needs a different cost/performance profile.
- A SCSI disk controller, providing stable Azure LUN paths under
  `/dev/disk/azure/scsi1/` for guest automation.
- A system-assigned managed identity and a public IP. SSH listens on TCP <ssh-port>
  and is restricted to a caller-provided CIDR by separate NSGs attached at both
  the subnet and NIC levels; TCP 22 is not allowed. Public TCP 80 and 443 are
  allowed through both NSGs for Caddy HTTP-to-HTTPS handling and HTTPS. TCP
  8080 is not exposed by either NSG.
- No Azure VM extensions. Create-only cloud-init disables Ubuntu 24.04's
  `ssh.socket`, configures `ssh.service` for TCP <ssh-port>, and verifies TCP 22 is
  no longer listening.

Deploy from PowerShell, choosing the region and VM size:

```powershell
$civitaiToken = Read-Host 'Civitai API token' -AsSecureString
$huggingFaceToken = Read-Host 'Hugging Face read token' -AsSecureString

.\worker-provisioning\infra\deploy.ps1 `
  -SubscriptionId '<subscription-id>' `
  -ResourceGroup 'rg-example-worker' `
  -Location 'southeastasia' `
  -VmName 'krea2-worker-01' `
  -VmSize 'Standard_NC24ads_A100_v4' `
  -SshPublicKeyFile "$HOME\.ssh\id_ed25519.pub" `
  -SshSourceAddressPrefix '<your-public-ip>/32' `
  -CivitaiToken $civitaiToken `
  -HuggingFaceToken $huggingFaceToken
```

Spot capacity and the selected VM size must be available in the chosen region.
`VmPriority` defaults to `Spot`; each data disk defaults to 128 GiB and
`StandardSSD_LRS`. For a small model-free smoke test, pass
`-DataDiskSizeGB 16` together with `-SkipModelDownloads`; four 16 GiB disks
cannot hold the pinned model bundle. Use `-DataDiskStorageAccountType
Standard_LRS` only when Standard HDD storage is intentional.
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
`DataDiskSizeGB` is also creation-time policy for this wrapper. A later size
change is rejected because Azure disk growth alone would leave the guest RAID
and filesystem at their previous size; use a separately reviewed grow
procedure instead. Existing workers must also retain the exact four managed
disk identities, LUNs, sizes, and SKUs expected by the template; deployment
stops before ARM reconciliation if any attachment has drifted.
The Civitai token is accepted as a PowerShell `SecureString`, written only to a
mode-0600 temporary WSL file, referenced by path from the ephemeral Ansible
inventory, and removed with the staged SSH credentials. It is never stored in
this repository or placed in a download URL. Use `-SkipModelDownloads` only
when an asset-free guest setup is intentional.

### VM01 deployment profile

`infra/deploy-vm01.ps1` contains the fixed VM01 deployment values:

- Subscription `***REMOVED-SUBSCRIPTION***`
- Resource group and VM name `VM01`
- Indonesia Central (`indonesiacentral`)
- `Standard_NC40ads_H100_v5`
- Spot priority with `Deallocate` eviction behavior
- Regional, non-zonal deployment with no infrastructure redundancy
- Four 128 GiB `StandardSSD_LRS` disks
- Administrator `azureuser`
- RFC4716 public key `C:\path\to\worker-key.pub` and matching private key
  `C:\path\to\worker-key.pem`
- SSH TCP <ssh-port> allowed only from the operator-supplied IPv4 CIDR
- VM tags `CostControl=Ignore` and `SecurityControl=Ignore`
- Standard security with no zone, availability set, or VM extension

The profile requires a trusted public CIDR and securely prompts for the Civitai
token unless `-SkipModelDownloads` or `-SkipGuestConfiguration` is selected:

```powershell
.\worker-provisioning\infra\deploy-vm01.ps1 `
  -SshSourceAddressPrefix '203.0.113.10/32'
```

Before running it, authenticate Azure CLI to a tenant in which the configured
subscription is visible and confirm that Indonesia Central has both quota and
capacity for `Standard_NC40ads_H100_v5`.

### VM05 deployment profile

`infra/deploy-vm05.ps1` provisions `VM05` in Indonesia Central with Spot
`Standard_NC40ads_H100_v5`, four 256 GiB Standard SSD data disks (about 1 TiB
RAID 0), and a 128 GiB Premium SSD OS disk. It uses `azureuser`, restricts SSH
to the supplied CIDR, and does not change the OS disk size of other profiles.
Authenticate as `<operator-account>` in the <tenant-name> tenant. The profile
defaults to that account's `<subscription-name>` subscription
(`***REMOVED-SUBSCRIPTION***`); override it with `-SubscriptionId`
if necessary:

```powershell
az login --tenant ***REMOVED-TENANT*** --use-device-code
az account list --query "[].{name:name,id:id,tenant:tenantId}" -o table
.\worker-provisioning\infra\deploy-vm05.ps1 `
  -SshSourceAddressPrefix '203.0.113.10/32' `
  -SkipModelDownloads
```

`-SkipModelDownloads` is intentional when copying all model assets from VM01
instead of downloading them: copy `/data/ComfyUI/models/` from VM01 to the
same path on VM05 after `/data` is mounted, retaining hidden catalog sidecars.
Use `rsync -aH --partial --info=progress2` from a host that can reach both VMs,
then rerun the profile without `-SkipModelDownloads` to verify all assets
against the manifest (this requires the Civitai and Hugging Face tokens).

### VM03 deployment profile

`infra/deploy-vm03.ps1` contains the fixed Southeast Asia A100 worker values:

- Subscription `***REMOVED-SUBSCRIPTION***`
- Resource group and VM name `VM03`
- Southeast Asia (`southeastasia`)
- `Standard_NC24ads_A100_v4`
- Spot priority with `Deallocate` eviction behavior
- Regional, non-zonal deployment with no infrastructure redundancy
- Four 128 GiB `StandardSSD_LRS` disks
- Administrator `azureuser`
- RFC4716 public key `C:\path\to\worker-key.pub` and matching private key
  `C:\path\to\worker-key.pem`
- SSH TCP <ssh-port> allowed only from the operator-supplied IPv4 CIDR
- VM tags `Region=SoutheastAsia` and `Workload=Krea2`

Run the profile after authenticating to tenant
`***REMOVED-TENANT***`:

```powershell
.\worker-provisioning\infra\deploy-vm03.ps1 `
  -SshSourceAddressPrefix '203.0.113.10/32'
```

The profile requires an explicit trusted IPv4 CIDR and uses public-key
authentication. It securely prompts for the Civitai token unless
`-SkipModelDownloads` or `-SkipGuestConfiguration` is selected.

### VM02 deployment profile

`infra/deploy-vm02.ps1` contains the fixed Malaysia West H100 worker values:

- Subscription `***REMOVED-SUBSCRIPTION***`
- Resource group and VM name `VM02`
- Malaysia West (`malaysiawest`)
- `Standard_NC40ads_H100_v5`
- Spot priority with `Deallocate` eviction behavior
- Regional, non-zonal deployment with no infrastructure redundancy
- Four 128 GiB `StandardSSD_LRS` disks
- Administrator `azureuser`
- RFC4716 public key `C:\path\to\worker-key.pub` and matching private key
  `C:\path\to\worker-key.pem`
- SSH TCP <ssh-port> allowed from all IPv4 addresses (`0.0.0.0/0`)
- VM tags `Region=MalaysiaWest` and `Workload=Krea2`

Run the profile after confirming current H100 Spot quota and capacity:

```powershell
.\worker-provisioning\infra\deploy-vm02.ps1
```

The all-address SSH rule is an intentional operational exception and relies on
public-key authentication. Narrow it to a trusted public CIDR when practical.
The profile securely prompts for the Civitai token unless model downloads or
all guest configuration are explicitly skipped. ARM validation cannot reserve
Spot capacity; allocation can still fail if regional capacity changes.

### VM06 deployment profile

`infra/deploy-vm06.ps1` mirrors the VM02 Malaysia West H100 worker profile for
subscription `***REMOVED-SUBSCRIPTION***`, with resource group and VM
name `VM06`. It uses the same Spot SKU, four 128 GiB `StandardSSD_LRS` data
disks, `azureuser` account, local key paths, Krea2 tags, and Internet-wide SSH
exception.

Run the profile after confirming the active Azure identity, current H100 Spot
quota and capacity, and ownership of the configured key files:

```powershell
.\worker-provisioning\infra\deploy-vm06.ps1
```

As with VM02, narrow the SSH source CIDR when practical. The profile prompts
securely for the Civitai token unless model downloads or all guest
configuration are skipped. When a Hugging Face token is unavailable, pass
`-SkipHuggingFaceModels` to install all public and Civitai-authenticated assets
while explicitly excluding Hugging Face-authenticated entries. Add
`-ModelDownloadsOnly` for subsequent download or verification runs that should
execute only the tagged model tasks instead of reconverging the entire guest.

For historical context only, the smoke profile validated on August 12, 2026
used Korea Central,
`Standard_NC4as_T4_v3`, Spot priority, and four 16 GiB `Standard_LRS` HDDs.
The SKU supplied one Tesla T4, 4 vCPUs, 28 GiB RAM, and support for eight data
disks. Spot deployments consume the regional low-priority vCPU quota; this can
be available even when the pay-as-you-go NCASv3_T4 family quota is zero. This
historical validation profile is not the generic deployment default or the
canonical VM01 profile above.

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
  support, Git, GitHub CLI (`gh`), curl, wget, and related runtime packages.
- The NVIDIA CUDA repository keyring for Ubuntu 24.04, the `cuda` toolkit, and
  the `nvidia-open` driver package.
  This is the repeatable equivalent of the proven manual `cuda-keyring` plus
  `apt install cuda` procedure. It intentionally does not run a broad
  `apt upgrade` or `apt autoremove`.
- Go `1.26.5` for Linux x86-64 from the checksum-pinned official archive. Go is
  installed under `/usr/local/go`, exposed system-wide as `go` and `gofmt`, and
  verified before provisioning continues.
- NVM `v0.40.6`, Node.js 24, and `@github/copilot` for the administrator
  account. NVM is per-user under `~/.nvm`; no GitHub token is stored. Run
  `gh auth login` interactively for GitHub authentication, then run `copilot`
  and use `/login` if Copilot requests its own interactive authentication.
- Zsh as the `azureuser` login shell, pinned Oh My Zsh under `~/.oh-my-zsh`, and
  pinned `zsh-autosuggestions` and `zsh-syntax-highlighting` plugins. The
  managed `~/.zshrc` uses the `agnoster` theme; loads `git`, `kubectl`, and the
  two custom plugins; preserves the local-bin, Hugging Face, and NVM settings;
  and disables automatic Oh My Zsh updates so the verified commits do not
  drift. The terminal client needs a Powerline-compatible font to render every
  `agnoster` prompt glyph correctly.
- Caddy `v2.11.4`, built with Go through xcaddy `v0.4.5` and the pinned
  caddy-security `v1.1.64` module. The verified binary is installed at
  `/usr/bin/caddy`. A hardened `caddy.service` is installed and enabled for the
  unprivileged `caddy` account with state under `/var/lib/caddy`. Ansible does
  not create, validate, or start `/etc/caddy/Caddyfile`; that configuration is
  intentionally owned by the operator.
- ComfyUI at `/data/ComfyUI`, pinned to the reviewed blueprint-worker commit,
  with its Python environment at
  `/data/ComfyUI/.venv` and current official NVIDIA PyTorch wheels from the
  CUDA 13.0 (`cu130`) index. `/data/ComfyUI/run.sh` activates that environment
  and starts ComfyUI only on `127.0.0.1:8080`. Direct public access is not
  supported. The hardened, enabled `comfy.service` starts only after all custom
  nodes and model downloads have completed.
- Twenty-one custom-node repositories under `/data/ComfyUI/custom_nodes`, each
  pinned to the reviewed blueprint-worker commit. Recursive Git submodules are
  initialized at the revisions recorded by the pinned superproject, and every
  checkout is verified against its requested `origin` and revision. Existing
  local modifications are never force-reset. When a repository has a
  root-level `requirements.txt`, its packages are installed into the shared
  `/data/ComfyUI/.venv`; a final `pip check` rejects dependency conflicts.
  If an optional `kernels` package is installed, provisioning constrains it to
  `0.9.0`: newer releases require Hugging Face Hub 1.x, incompatible with the
  pinned custom nodes' Transformers 4.x dependency.
- One hundred seventy-seven pinned model and LoRA assets plus 15 versioned
  catalog sidecars under `/data/ComfyUI/models`. The 18 model assets include
  Moody Krea 2 Mix V5 and
  V7, Krea 2 Turbo BF16, the Qwen image VAE and text encoders, depth control
  and preprocessing assets, four image upscalers, and the three SeedVR2 files.
  The 159 LoRAs include the internal identity-edit, style-reference,
  four-step distillation, and SDA diversity adapters plus complete versioned
  character, human-control, image-control, independent-character, and style
  catalogs. The style catalog retains KreaKult V2 and V0id alongside the
  evaluated D2R Cinematic, Poppet, Filament Art, and Timboris adapters.
  Together the binary assets require 142,277,558,394 bytes (about 132.5 GiB),
  excluding temporary and application files. Provisioning removes the
  superseded `loras/authorized-styles` collection only after the replacement
  weight, catalog, and compatible service are installed.

The cloned custom nodes are Comfyroll, Impact Subpack, rgthree, KJNodes, Use
Everywhere, ComfyUI Essentials, LongCat Image, Ultimate SD Upscale, Latent
Utils, two metadata/image savers, Euler Discrete Scheduler, Simple Prompt
Batcher, VibeVoice, SeedVR2 Video Upscaler, WAS Node Suite, Z-Image Power Nodes,
Conditioning Noise Injection, Impact Pack, Krea Seed Variance Enhancer, and
RES4LYF. Some repositories require additional Python packages or models before
their nodes can load. Root-level Python requirements are installed
automatically, while extra models and repository-specific setup outside
`requirements.txt` still require separate provisioning.

Model downloads run directly on the worker with redirect handling, retries,
and `.part` resume support. A file is atomically published to its final name
only after its exact byte size and SHA-256 match `models.yml`.
Existing final files are revalidated and retained until a verified replacement
is ready, and secrets are suppressed from Ansible output. Seventy-nine assets
require Civitai authentication, 11 require Hugging Face authentication, and
the remaining 87 are public downloads pinned to exact upstream releases.

On the first CUDA installation, Ansible reboots the VM and reconnects before
verifying `nvidia-smi`. `nvidia_manage_reboot` defaults to `true`. Set it to
`false` only for a controlled external reboot, such as an Azure Run Command
smoke test. In that mode the play ends cleanly after CUDA installation;
restart the VM and rerun the playbook to complete RAID, developer tools, and
ComfyUI.

Copy `ansible/inventory.example.yml` to the ignored `ansible/inventory.yml`,
update the connection values, and create the referenced controller-side
Civitai token file with mode 0600. Then run from WSL or another Linux
environment with Ansible installed:

```bash
cd worker-provisioning/ansible
ansible-playbook worker.yml
```

`raid_allow_create: true` is the explicit one-time permission to initialize
new disks. Even with permission, the task refuses disks containing partitions,
filesystems, mounts, holder devices, unknown signatures, or a mixture of empty
and RAID-member disks. It never uses `mdadm --force` or wipes existing data.
Formatting is allowed automatically only when the current run created the
array from those proven-empty members. If a prior run created the array but
stopped before formatting, pass `-AllowExistingRaidFormat` for one reviewed
recovery run; it defaults to false. Later runs verify or assemble the same
array and remain idempotent.

RAID 0 provides about 512 GiB raw capacity and aggregate throughput, but no
redundancy: losing any member loses the whole array. The `nofail` mount option
allows Ubuntu to boot when the array is unavailable; `krea2pipe` then waits and
retries `data.mount` instead of writing to the OS disk.

Both regular SSH keys and OpenSSH certificates are supported by the inventory
example. The deployment also converts RFC4716 (`BEGIN SSH2 PUBLIC KEY`) public
keys to OpenSSH format in memory. Private keys and issued certificates must
remain outside this repository. For direct access outside Ansible, connect
with `ssh -p <ssh-port>`.

## Manual Caddy configuration

Ansible installs the custom Caddy binary and enables `caddy.service`, but it
does not create `/etc/caddy/Caddyfile` or start Caddy. The unit has
`ConditionPathExists=/etc/caddy/Caddyfile`, so a reboot before manual setup does
not create a failed service. Public TCP 80/443 remain open through both Azure
NSGs, while ComfyUI stays private on loopback TCP 8080.

Create `/etc/caddy/Caddyfile` manually, along with an optional
`/etc/caddy/caddy.env` if your configuration references environment values.
Keep configuration and secret files readable by the `caddy` group but not by
other users. Configure DNS, TLS, authentication, and any reverse proxy to
`127.0.0.1:8080` according to the deployment's own requirements.
For Krea2 MCP machine access, use the reviewed
[API-key reverse-proxy template](docs/mcp-reverse-proxy.md); it authenticates
with `caddy-security`, strips credentials before proxying, and leaves
`127.0.0.1:8790` private.

Useful service operations on the worker are:

```bash
sudo systemctl status caddy
sudo journalctl -u caddy --since today
sudo -u caddy env HOME=/var/lib/caddy XDG_CONFIG_HOME=/var/lib/caddy/.config XDG_DATA_HOME=/var/lib/caddy/.local/share /usr/bin/caddy validate --config /etc/caddy/Caddyfile
sudo systemctl start caddy
```

If a manual environment file is used, add `--envfile /etc/caddy/caddy.env` to
the validation command. Do not add `--environ` while troubleshooting because
it prints environment values to logs.

## Provisioning order

Guest automation runs in this order:

1. Create the worker VM and attach data disks with `infra/deploy.ps1`.
2. Connect with Ansible over SSH.
3. Install system/build dependencies, including GitHub CLI, and the NVIDIA
  CUDA stack; reboot once when the driver is first installed.
4. Safely create or assemble RAID 0 and mount it at `/data`.
5. Install Go 1.26.5 system-wide, then NVM, Node.js 24, and GitHub Copilot CLI
  for the administrator.
6. Install pinned Oh My Zsh and plugins, manage `.zshrc`, and set Zsh as the
  administrator login shell.
7. Build pinned Caddy with caddy-security and install its hardened systemd
  service; enable it without creating or starting a Caddyfile.
8. Check out the reviewed ComfyUI commit and verify PyTorch can access CUDA.
9. Check out and verify the reviewed commits for all 21 ComfyUI custom nodes.
10. Download and verify the pinned ComfyUI model and LoRA assets.
11. Install, enable, and start `comfy.service` on loopback TCP 8080.
12. Update the persistent `/data/krea2-source` monorepo checkout to its remote
  default branch and invoke its application-owned installer as the final step,
  enabling and starting `krea2pipe.service`.

The Ansible implementation stays flat: `worker.yml` imports `tasks/system.yml`,
`tasks/nvidia.yml`, `tasks/raid.yml`, `tasks/developer-tools.yml`, and
`tasks/shell.yml`, followed by `tasks/caddy.yml`, `tasks/comfyui.yml`,
`tasks/custom-nodes.yml`, and `tasks/models.yml`. It starts `comfy.service` only
after those assets, then imports `tasks/krea2pipe.yml` last. Add roles only when
tasks are genuinely reused. RAID must remain before ComfyUI, custom nodes,
models, and application installation so data cannot accidentally land on the
OS disk.

RAID automation identifies Azure disks by stable LUN paths, refuses unknown
existing data, and requires an explicit opt-in before first-time destructive
initialization. It follows the durable parts of Microsoft's Linux RAID guidance
(`mdadm`, UUID-based `fstab`, and mount verification) while replacing its old
`/dev/sdX` assumptions with Azure LUN paths.

Model data is downloaded directly by the worker, never relayed through Git.
