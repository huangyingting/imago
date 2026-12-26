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
    WSL -->|SSH custom port| VM[Worker admin boundary]
    WSL -->|Model token file paths| Ansible[Ansible tasks]
    Ansible -->|Temporary Bearer header| Sources[Model source]
    Sources --> Data[/data artifacts]
    Internet[Internet] -->|80/443 only| Caddy[Caddy boundary]
    Caddy -->|127.0.0.1:8787 / 8790| Imago[Imago]
```

Primary trust domains are:

- the operator's Azure and local Windows account;
- the WSL distribution used to stage credentials and run Ansible;
- SSH host identity and the administrator account;
- Azure-managed VM/network/disk resources;
- third-party package, Git, and model sources;
- operator-owned Caddy configuration; and
- the application/monitor components installed after provisioning.

## Network exposure

Both subnet and NIC NSGs permit:

- the configured SSH TCP port from `sshSourceAddressPrefix`;
- TCP 80 from `Internet`; and
- TCP 443 from `Internet`.

No rule permits TCP 22 or any application port. Cloud-init disables
`ssh.socket`, configures `ssh.service` for only the configured port, validates
effective sshd ports, and fails if 22 still listens.

Imago's HTTP API (`127.0.0.1:8787`) and MCP server (`127.0.0.1:8790`) accept
only loopback addresses. Any public access must pass through an
operator-supplied Caddy policy. Do not bind Imago to all interfaces or add an
NSG rule for its ports as a shortcut.

Imago verifies one credential itself: personal access tokens
(`Authorization: Bearer imago_pat_…`, stored as SHA-256 hashes in
`state-dir/access-tokens.json`). A proxy may therefore let `/v1/*` requests
carrying such a token past its own sign-in; any request in which the prefix
appears must hold exactly one live token. A read-only token may only read, and
tokens are managed only from requests without one.

### SSH source policy

The generic deployment requires an explicit IPv4 CIDR. Prefer the operator's
current public `/32` or a controlled VPN/egress range.

A deployment profile may pin `0.0.0.0/0` as an explicit exception. That
permits Internet-wide SSH connection attempts and should be narrowed whenever
operationally possible. Every deployment disables password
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
for the administrator account.

## Model token path

The Civitai and Hugging Face tokens follow the same lifecycle:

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

### Caddy

Caddy runs as a dedicated non-login user with restricted state paths and a
capability bounding set. The unit grants only `CAP_NET_BIND_SERVICE`, which
Caddy needs to bind ports 80 and 443.

An optional `/etc/caddy/caddy.env` is read by systemd. Keep it root-owned,
group-readable only when necessary, and never use diagnostic commands that dump
the complete environment into logs.

### Imago

The application installer owns its unit and preflight. Review the application
service documentation when changing its user, writable paths, GPU access, or
restart policy. Worker provisioning should not weaken those controls in a
second unit definition.

## Supply-chain posture

### Strongly pinned inputs

- Go archive URL/version/size/SHA-256;
- Oh My Zsh and plugins by commit;
- Caddy, xcaddy, and caddy-security versions;
- model and LoRA URLs, exact sizes, and SHA-256 values.

### Rolling inputs

- Ubuntu image `latest` at creation;
- NVIDIA `cuda` package repository;
- Node.js current 24.x release;
- GitHub Copilot CLI current package when installed; and
- Imago monorepo remote default branch.

Rolling inputs are a deliberate operational tradeoff and prevent fully
reproducible rebuilds. Update every third-party Git revision only after
reviewing the exact new commit. Imago's Python dependencies are locked by the
application (`app/uv.lock`), and its installer enforces the `uv` version that
`[tool.uv] required-version` in `app/pyproject.toml` pins, bootstrapping it
from a checksum-verified Astral installer when needed.

## Deployment profiles

Fixed per-worker values (subscription, resource group, VM name, administrator
account, SSH port, key paths, source CIDR, and tags) are operational policy and
access details. They live only in git-ignored `infra/azure/hosts/*.psd1` files;
the repository carries the placeholder `infra/azure/host.example.psd1`. Review
subscription, capacity, key ownership, source CIDR, and tag semantics before
every use, and remove exception tags when their justification no longer
applies.

Spot eviction and regional capacity are separate availability risks:
`Deallocate` preserves the VM and detached data disks but does not guarantee
that Spot capacity will be available for restart. A profile that pins
`SshSourceAddressPrefix = '0.0.0.0/0'` is an explicit exception, not a safe
default for new profiles; narrow the source CIDR whenever operationally
possible.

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
- [ ] Civitai and Hugging Face tokens have least necessary scope and a
      rotation plan.
- [ ] Azure deployer permissions are appropriate.
- [ ] VM managed identity has no unintended role assignments.
- [ ] Port 22 and the Imago ports remain closed at subnet and NIC scopes.
- [ ] Caddyfile has reviewed TLS/auth/proxy policy before service start.
- [ ] `caddy.env` and other secret files have restrictive ownership/mode.
- [ ] Only `/v1/*` requests carrying an `imago_pat_` bearer token skip Caddy's
      sign-in; Imago verifies those tokens itself.
- [ ] MCP API keys terminate at Caddy, are stripped before loopback proxying,
      and have tested revocation/rotation procedures.
- [ ] New models have source/license/supply-chain review.
- [ ] Detached disk retention and deletion policy is defined.
- [ ] Backups or rebuild assumptions reflect RAID 0 loss characteristics.
- [ ] Exception tags and all-address SSH in special profiles remain justified.

## Incident response

If credential exposure is suspected:

1. stop the current provisioning run;
2. rotate/revoke the Civitai or Hugging Face token or SSH credential;
3. remove temporary WSL paths and guest header files;
4. inspect shell/process history and Ansible logs for accidental disclosure;
5. replace authorized SSH keys or the VM if trust is uncertain; and
6. review Azure activity logs and role assignments.

If a third-party dependency or model is compromised, stop Imago,
isolate public access, preserve evidence, and rebuild from reviewed manifests
rather than relying on an in-place cleanup.
