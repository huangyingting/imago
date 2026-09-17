# Worker provisioning engineering documentation

These documents describe the Azure and Ansible system that builds Krea 2 GPU
workers. They are organized by engineering question so readers can distinguish
resource ownership, guest configuration, data safety, supply-chain behavior,
and day-two operations without reconstructing the process from a long
playbook.

| Document | Primary question | Recommended audience |
| --- | --- | --- |
| [Design](design.md) | Why is provisioning split and constrained this way? | Maintainers, platform engineers, and reviewers |
| [Architecture](architecture.md) | What are the components, boundaries, and resulting worker layout? | Maintainers and platform engineers |
| [Provisioning flow](provisioning-flow.md) | What happens from deployment request to running services? | Maintainers and operators |
| [Manifests](manifests.md) | How are custom nodes and model assets declared and verified? | Maintainers and asset curators |
| [Security](security.md) | What are the trust boundaries, secret paths, and exposed surfaces? | Security reviewers and operators |
| [Operations](operations.md) | How is a worker deployed, verified, maintained, and recovered? | Operators and incident responders |
| [MCP reverse proxy](mcp-reverse-proxy.md) | How is unattended MCP access authenticated, rotated, and revoked? | Operators and security reviewers |

The root [worker provisioning guide](../README.md) remains the quick deployment
reference. Application behavior belongs to the
[Krea2Pipe documentation](../../krea2/docs/README.md), while VM and service
recovery belongs to the
[krea2-monitor documentation](../../krea2-monitor/docs/README.md).

## Suggested reading order

1. Start with [Design](design.md) for goals, ownership, destructive-operation
   policy, and reproducibility decisions.
2. Read [Architecture](architecture.md) for Azure resources, controller/guest
   boundaries, filesystems, services, and application handoff.
3. Follow [Provisioning flow](provisioning-flow.md) for deployment preflight,
   first-boot SSH, CUDA reboot, RAID, assets, and service ordering.
4. Use [Manifests](manifests.md) when adding or updating custom nodes and model
   assets.
5. Review [Security](security.md) before changing NSGs, SSH source ranges,
   secrets, Caddy, download sources, or deployment profiles.
6. Use [Operations](operations.md) for commands, verification, maintenance,
   troubleshooting, and recovery.

## Documentation conventions

- **Controller** means the Windows/PowerShell deployment host and its WSL
  Ansible environment.
- **Worker** means the provisioned Ubuntu GPU VM.
- **Data volume** means `/dev/md/krea2-data`, an ext4 RAID 0 filesystem mounted
  at `/data` across Azure LUNs 0 through 3.
- **Application-owned** means worker provisioning invokes another component's
  installer but does not recreate its service contract. `krea2pipe.service` is
  owned by `krea2/deploy/install-krea2pipe-service.sh`.
- **Pinned** means an immutable version, revision, exact size, or checksum is
  verified. ComfyUI and custom nodes use reviewed commits; krea2 source still
  tracks its remote default branch and fails rather than overwrite local drift.
- **Publish** for a model means atomically moving a size- and SHA-256-verified
  `.part` file to its final path.

## Ownership map

| Layer | Owner | Primary source of truth |
| --- | --- | --- |
| Azure VM, disks, network, identity | Worker infrastructure | [`infra/main.bicep`](../infra/main.bicep) |
| Deployment orchestration and ephemeral credentials | PowerShell wrapper | [`infra/deploy.ps1`](../infra/deploy.ps1) |
| Guest operating system and tools | Ansible | [`ansible/worker.yml`](../ansible/worker.yml) and `ansible/tasks/` |
| Custom-node inventory | Custom-node manifest | [`custom-nodes.yml`](../custom-nodes.yml) |
| Model and LoRA inventory | Model manifest | [`models.yml`](../models.yml) |
| ComfyUI service | Worker provisioning | [`ansible/templates/comfy.service.j2`](../ansible/templates/comfy.service.j2) |
| Caddy binary and unit | Worker provisioning | [`ansible/templates/caddy.service.j2`](../ansible/templates/caddy.service.j2) |
| Caddyfile, DNS, TLS, and access policy | Operator | `/etc/caddy/Caddyfile` and optional `caddy.env` |
| MCP API-key edge policy | Operator | [`ansible/examples/Caddyfile.mcp-api-key`](../ansible/examples/Caddyfile.mcp-api-key) |
| Krea2Pipe runtime and systemd unit | Krea2 application | [`krea2/deploy/install-krea2pipe-service.sh`](../../krea2/deploy/install-krea2pipe-service.sh) |
| Cloud VM/service recovery | Monitor | [`krea2-monitor`](../../krea2-monitor/docs/README.md) |

## Source of truth

The code, manifests, and tests remain authoritative. In particular:

- [`ansible/worker.yml`](../ansible/worker.yml) defines task order and shared
  versions.
- [`ansible/tasks/raid.yml`](../ansible/tasks/raid.yml) defines the destructive
  storage safety contract.
- [`ansible/tasks/download-model.yml`](../ansible/tasks/download-model.yml)
  defines resumable verification and publication.
- [`infra/deploy.ps1`](../infra/deploy.ps1) defines Windows/WSL credential
  staging and infrastructure-to-guest orchestration.
- [`tests/test_raid_contract.py`](../tests/test_raid_contract.py) protects the
  cross-file deployment contract.

When prose and executable behavior disagree, treat the implementation and
passing tests as authoritative and update the documentation in the same
change.
