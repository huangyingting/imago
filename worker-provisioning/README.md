# Worker provisioning

This component will automate creation and configuration of Krea 2 worker VMs.
It stays separate from the application and monitor so each has one owner:

- `infra/` creates Azure worker resources such as the VM, data disks, network,
  and managed identity.
- `ansible/` configures the Linux guest over SSH: RAID and `/data`, ComfyUI,
  model assets, and the krea2 service.
- `models.yml` records the desired models and LoRAs. Model binaries do not
  belong in Git.

Bicep should create only Azure resources: the VM, data disks, network settings,
managed identity, and Spot configuration. RAID, ComfyUI, models, and services
are guest configuration and belong in Ansible.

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
- Four 128 GiB Premium SSD LRS data disks on LUNs 0 through 3. Data disks use
  `Detach` on VM deletion so accidental VM replacement does not delete data.
- A SCSI disk controller, providing stable Azure LUN paths under
  `/dev/disk/azure/scsi1/` for guest automation.
- A system-assigned managed identity and a public IP. SSH listens on TCP <ssh-port>
  and is restricted to a caller-provided CIDR by separate NSGs attached at both
  the subnet and NIC levels; TCP 22 is not allowed.

Deploy from PowerShell, choosing the region and VM size:

```powershell
.\worker-provisioning\infra\deploy.ps1 `
  -SubscriptionId '<subscription-id>' `
  -ResourceGroup 'rg-example-worker' `
  -Location 'southeastasia' `
  -VmName 'krea2-worker-01' `
  -VmSize 'Standard_NC24ads_A100_v4' `
  -SshPublicKeyFile "$HOME\.ssh\id_ed25519.pub" `
  -SshSourceAddressPrefix '<your-public-ip>/32'
```

Spot capacity and the selected VM size must be available in the chosen region.
`VmPriority` defaults to `Spot` and each data disk defaults to 128 GiB. For a
small regular-VM smoke test, pass `-VmPriority Regular -DataDiskSizeGB 16`.
The script derives the private key path by removing `.pub`, preflights Ansible
in WSL before creating Azure resources, deploys the VM, waits for SSH, and runs
the RAID playbook automatically. Specify `-SshPrivateKeyFile` when the private
key uses another path. For an OpenSSH certificate, also pass
`-SshCertificateFile`; the private key is still required. Use
`-SkipRaidConfiguration` only when an infrastructure-only deployment is
intentional. The deployment reads port <ssh-port> from the Bicep outputs and passes
it to Ansible automatically.

Install Ansible or `uv` in WSL before running the deployment. When only `uv`
is present, the script runs `ansible-core` ephemerally through `uvx`. To install
Ansible persistently on Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y ansible-core
```

The template attaches the disks but does not modify their contents. Ansible
performs the guest-side storage setup after Azure returns the public IP.

The Ansible playbook verifies SSH, privilege escalation, and the supported
guest operating system, then creates or assembles `/dev/md/krea2-data` as RAID
0 across LUNs 0 through 3. It creates ext4, persists the array in
`/etc/mdadm/mdadm.conf`, persists the filesystem by UUID in `/etc/fstab`, and
starts the generated `data.mount` unit.

Copy `ansible/inventory.example.yml` to the ignored `ansible/inventory.yml`,
update the connection values with the public IP returned by the deployment,
and run it from WSL or another Linux environment with Ansible installed:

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

Guest automation will be added in this order:

1. Create the worker VM and attach data disks with `infra/deploy.ps1`.
2. Connect with Ansible over SSH.
3. Safely create or assemble RAID 0 and mount it at `/data`.
4. Install pinned ComfyUI and its dependencies.
5. Download and verify the models and LoRAs in `models.yml`.
6. Invoke the krea2-owned service installer.
7. Verify the mount, GPU, assets, and `krea2pipe.service`.

Keep the Ansible implementation flat while it is small. `worker.yml` can
import `tasks/raid.yml`, `tasks/comfyui.yml`, `tasks/models.yml`,
`tasks/krea2.yml`, and `tasks/verify.yml` as those steps are implemented; add
roles only when tasks are genuinely reused.

RAID automation identifies Azure disks by stable LUN paths, refuses unknown
existing data, and requires an explicit opt-in before first-time destructive
initialization. It follows the durable parts of Microsoft's Linux RAID guidance
(`mdadm`, UUID-based `fstab`, and mount verification) while replacing its old
`/dev/sdX` assumptions with Azure LUN paths.

Long downloads should run directly on the VM and support resume and checksum
validation; model data should never be relayed through Git.
