# Security

## Security model

Worker provisioning builds a publicly addressed GPU VM and runs third-party
software on it. Security therefore depends on narrow network exposure,
ephemeral credentials, explicit ownership boundaries, supply-chain review, and
fail-closed storage handling.

This document describes the current controls and residual risks; it is not a
claim that a default worker is a multi-tenant hardened service.

## Trust boundaries

```mermaid
flowchart LR
    Operator[Operator workstation] -->|Azure CLI token| ARM[Azure control plane]
    Operator -->|Private key / optional certificate| WSL[Ephemeral WSL staging]
    WSL -->|SSH <ssh-port>| VM[Worker admin boundary]
    WSL -->|Civitai token file path| Ansible[Ansible tasks]
    Ansible -->|Temporary Bearer header| Sources[Model source]
    Sources --> Data[/data artifacts]
    Internet[Internet] -->|80/443 only| Caddy[Caddy boundary]
    Caddy -->|127.0.0.1:8080| Comfy[ComfyUI]
```

Primary trust domains are:

- the operator's Azure and local Windows account;
- the WSL distribution used to stage credentials and run Ansible;
- SSH host identity and the `azureuser` account;
- Azure-managed VM/network/disk resources;
- third-party package, Git, and model sources;
- operator-owned Caddy configuration; and
- the application/monitor components installed after provisioning.

## Network exposure

Both subnet and NIC NSGs permit:

- TCP <ssh-port> from `sshSourceAddressPrefix`;
- TCP 80 from `Internet`; and
- TCP 443 from `Internet`.

No rule permits TCP 22 or 8080. Cloud-init disables `ssh.socket`, configures
`ssh.service` for only <ssh-port>, validates effective sshd ports, and fails if 22
still listens.

ComfyUI starts with `--listen 127.0.0.1 --port 8080`. Any public access must
pass through an operator-supplied Caddy policy. Do not modify `run.sh` to bind
all interfaces or add an NSG 8080 rule as a shortcut.

### SSH source policy

The generic deployment requires an explicit IPv4 CIDR. Prefer the operator's
current public `/32` or a controlled VPN/egress range.

The VM01 and VM03 profiles require an operator-supplied source CIDR and have
no Internet-wide default. The VM02 profile uses `0.0.0.0/0` as an explicit
exception. That permits Internet-wide SSH connection attempts and should be
narrowed whenever operationally possible. All three profiles disable password
authentication and require the configured public key, but changing the port
and requiring a key do not replace network access control. Review SSH logs and
rotate the key if its confidentiality is uncertain.

### Public HTTP/HTTPS before Caddy configuration

Ports 80 and 443 are open in Azure from creation, but no Caddy listener starts
until `/etc/caddy/Caddyfile` exists and the operator starts the service. Once
configured, Caddy policy becomes the public security boundary. Review DNS,
TLS, authentication, authorization, proxy headers, rate limits, and request
size/time limits before starting it.

## SSH credentials and host verification

Private keys and certificates remain outside Git. The wrapper copies them to a
new WSL temporary directory, restricts the private key to mode 0600, and removes
the directory in a `finally` block.

Generated SSH arguments use `StrictHostKeyChecking=accept-new` and an ignored
known-hosts file. This protects later connections from silent key changes but
trusts the first observed key. For high-assurance deployments, verify the host
key through an independent channel or prepopulate the expected key.

The VM disables password authentication and provisions the supplied public key
for `azureuser`.

## Civitai token path

The token lifecycle is:

1. entered or supplied as a PowerShell `SecureString`;
2. converted to plaintext only long enough to pipe into WSL under `umask 077`;
3. referenced by file path in ephemeral inventory;
4. read by Ansible from the controller only for authenticated assets;
5. written to a mode-0600 temporary HTTP header file on the worker with
   `no_log: true`;
6. consumed by curl through `--header @file`; and
7. removed in `always`, while the WSL source file is removed in PowerShell
   cleanup.

Tokens are not placed in URLs, command-line inventory values, repository files,
or persistent guest configuration. Operators should still rotate a token if a
controller or worker is suspected to have been compromised during provisioning.

## Azure identity

The VM receives a system-assigned managed identity. The template does not grant
it roles. Treat any later role assignment as a separate privilege decision and
scope it to required resources/actions.

The deployment operator's Azure CLI identity needs permission to create the
resource group resources. It should not be assumed that the worker identity and
deployer identity have the same privileges.

## Disk and data policy

Managed data disks deny public network access and detach on VM deletion. This
protects against accidental deletion during VM replacement but also means data
may outlive compute. Inventory and securely delete detached disks when retiring
a worker.

RAID automation refuses unknown signatures and never wipes. This is a data
safety control, not encryption. The current Bicep does not configure a
customer-managed disk encryption key. Apply organizational disk-encryption and
backup requirements separately.

RAID 0 has no confidentiality or integrity redundancy and no fault tolerance.
Any member loss destroys the filesystem.

## Service hardening

### ComfyUI

The systemd unit uses:

- unprivileged `azureuser` rather than root;
- loopback binding;
- `NoNewPrivileges`;
- private `/tmp`;
- read-only system paths through `ProtectSystem=strict`;
- protected home directories; and
- a single `/data/ComfyUI` writable path.

Custom nodes execute in the same process and trust domain as ComfyUI. Installing
a node is equivalent to authorizing third-party Python code with the service
user's access to ComfyUI data and models.

### Caddy

Caddy runs as a dedicated non-login user with restricted state paths and a
capability bounding set. The unit grants only `CAP_NET_BIND_SERVICE`, which
Caddy needs to bind ports 80 and 443.

An optional `/etc/caddy/caddy.env` is read by systemd. Keep it root-owned,
group-readable only when necessary, and never use diagnostic commands that dump
the complete environment into logs.

### Krea2Pipe

The application installer owns its unit and preflight. Review the application
service documentation when changing its user, writable paths, GPU access, or
restart policy. Worker provisioning should not weaken those controls in a
second unit definition.

## Supply-chain posture

### Strongly pinned inputs

- Go archive URL/version/size/SHA-256;
- Oh My Zsh and plugins by commit;
- Caddy, xcaddy, and caddy-security versions;
- ComfyUI and all custom nodes by reviewed full Git commit;
- model and LoRA URLs, exact sizes, and SHA-256 values.

### Rolling inputs

- Ubuntu image `latest` at creation;
- NVIDIA `cuda` package repository;
- Node.js current 24.x release;
- GitHub Copilot CLI current package when installed;
- custom-node and ComfyUI Python dependency resolution; and
- Krea2 monorepo remote default branch.

Rolling inputs are a deliberate operational tradeoff and prevent fully
reproducible rebuilds. Update every third-party Git revision only after
reviewing the exact new commit. For stronger Python dependency assurance,
introduce reviewed hash-locked requirement sets instead of accepting fresh
resolution from the pinned source trees.

## Named deployment profiles

`infra/deploy-vm01.ps1` contains fixed production-like values including:

- a known subscription/resource group;
- H100 Spot SKU in Indonesia Central;
- local key paths under `C:\Tools`;
- a required operator-supplied SSH source CIDR; and
- `CostControl=Ignore` and `SecurityControl=Ignore` tags.

This profile is operational policy encoded in source. Review subscription,
capacity, key ownership, source CIDR, and tag semantics before every use.
Remove exception tags when their justification no longer applies.

`infra/deploy-vm03.ps1` similarly encodes:

- the same fixed subscription and local key paths;
- an A100 Spot SKU in Southeast Asia;
- regional, non-zonal placement;
- a required operator-supplied SSH source CIDR; and
- workload/region tags.

Spot eviction and regional capacity are separate availability risks:
`Deallocate` preserves the VM and detached data disks but does not guarantee
that Spot capacity will be available for restart. Review key ownership,
current capacity/quota, and the recovery plan before every use.

`infra/deploy-vm02.ps1` encodes the same operational pattern for an H100 Spot
worker in Malaysia West: fixed local key paths, regional non-zonal placement,
SSH source `0.0.0.0/0`, and `Region=MalaysiaWest`/`Workload=Krea2` tags. Its
all-address SSH rule is also an explicit exception. Confirm H100 Spot quota and
live allocation capacity, key ownership, and the recovery plan before use;
successful ARM validation does not reserve capacity.

`infra/deploy-vm06.ps1` intentionally mirrors that VM02 security posture for a
separate subscription and `VM06` resource names. Its `0.0.0.0/0` SSH source is
an explicit exception, not a safe default for new profiles. Confirm the active
Azure identity and local key ownership before deployment, and narrow the source
CIDR whenever operationally possible.

## Logging and sensitive output

Ansible uses `no_log` when writing/removing bearer headers. Deployment code does
not print token values. Avoid adding debug output around inventory, environment,
HTTP headers, or secure-string conversion.

Model URLs and resource identifiers are not secrets, but logs can still expose
infrastructure topology. Store deployment logs according to organizational
retention and access policy.

## Security review checklist

Before production deployment:

- [ ] SSH source is a trusted narrow CIDR.
- [ ] Private key and optional certificate are outside the repository and
      access-controlled.
- [ ] First-use SSH host key is independently verified where required.
- [ ] Civitai token has least necessary scope and rotation plan.
- [ ] Azure deployer permissions are appropriate.
- [ ] VM managed identity has no unintended role assignments.
- [ ] Public 8080 and port 22 remain closed at subnet and NIC scopes.
- [ ] Caddyfile has reviewed TLS/auth/proxy policy before service start.
- [ ] `caddy.env` and other secret files have restrictive ownership/mode.
- [ ] MCP API keys terminate at Caddy, are stripped before loopback proxying,
      and have tested revocation/rotation procedures.
- [ ] New custom nodes and models have source/license/supply-chain review.
- [ ] Detached disk retention and deletion policy is defined.
- [ ] Backups or rebuild assumptions reflect RAID 0 loss characteristics.
- [ ] Exception tags and all-address SSH in special profiles remain justified.

## Incident response

If credential exposure is suspected:

1. stop the current provisioning run;
2. rotate/revoke the Civitai token or SSH credential;
3. remove temporary WSL paths and guest header files;
4. inspect shell/process history and Ansible logs for accidental disclosure;
5. replace authorized SSH keys or the VM if trust is uncertain; and
6. review Azure activity logs and role assignments.

If a third-party node or dependency is compromised, stop ComfyUI and Krea2Pipe,
isolate public access, preserve evidence, and rebuild from reviewed manifests
rather than relying on an in-place cleanup.
