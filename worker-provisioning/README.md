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

The initial Ansible playbook only verifies SSH, privilege escalation, and the
supported guest operating system. Copy `ansible/inventory.example.yml` to the
ignored `ansible/inventory.yml`, update the connection values, and run it from
WSL or another Linux environment with Ansible installed:

```bash
cd worker-provisioning/ansible
ansible-playbook worker.yml
```

Both regular SSH keys and OpenSSH certificates are supported by the inventory
example. Private keys and issued certificates must remain outside this
repository.

## Provisioning order

Guest automation will be added in this order:

1. Create the worker VM and attach data disks with Bicep.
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