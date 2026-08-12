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
- A system-assigned managed identity and a public IP with SSH restricted to a
  caller-provided CIDR.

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
The template does not create RAID or format the data disks.

The initial Ansible playbook verifies SSH, privilege escalation, and the
supported guest operating system. Copy `ansible/inventory.example.yml` to the
ignored `ansible/inventory.yml`, update the connection values with the public
IP returned by the deployment, and run it from WSL or another Linux environment
with Ansible installed:

```bash
cd worker-provisioning/ansible
ansible-playbook worker.yml
```

Both regular SSH keys and OpenSSH certificates are supported by the inventory
example. Private keys and issued certificates must remain outside this
repository.

## Provisioning order

Guest automation will be added in this order:

1. Create the worker VM and attach data disks with `infra/deploy.ps1`.
2. Connect with Ansible over SSH.
3. Safely create or assemble RAID and mount it at `/data`.
4. Install pinned ComfyUI and its dependencies.
5. Download and verify the models and LoRAs in `models.yml`.
6. Invoke the krea2-owned service installer.
7. Verify the mount, GPU, assets, and `krea2pipe.service`.

Keep the Ansible implementation flat while it is small. `worker.yml` can
import `tasks/raid.yml`, `tasks/comfyui.yml`, `tasks/models.yml`,
`tasks/krea2.yml`, and `tasks/verify.yml` as those steps are implemented; add
roles only when tasks are genuinely reused.

RAID automation must identify Azure disks by stable LUN paths, refuse unknown
existing data, and require an explicit opt-in before first-time destructive
initialization.

Long downloads should run directly on the VM and support resume and checksum
validation; model data should never be relayed through Git.