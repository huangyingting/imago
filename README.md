# Krea 2 platform

This monorepo is the single source of truth for the Krea 2 application, worker
provisioning, and Azure operations. The components remain independently
testable and deployable:

| Directory | Owns |
|---|---|
| `krea2/` | GPU application, Python environment, runtime configuration, guest systemd unit, and guest deployment |
| `krea2-monitor/` | Azure Function monitor, durable incident state, Azure infrastructure, VM recovery lockout, and deallocation |
| `worker-provisioning/` | Worker VM infrastructure and repeatable guest setup: CUDA, RAID, Go/Node/Zsh tooling, ComfyUI, custom nodes, and pinned models |
| `character-training/` | Immutable raw-image preparation, identity/quality selection, and isolated Krea 2 character LoKR training automation |

The recovery contract has one owner at each layer:

1. `krea2/deploy/install-krea2pipe-service.sh` installs the guest service and
   its bounded local retry policy.
2. `krea2-monitor/` observes terminal guest failure and grants at most one
   Azure recovery per incident before durable lockout and containment.

Keeping the components in one repository prevents their shared recovery
contract from drifting while preserving separate deployment lifecycles. A
change under one component does not require deploying the others unless a
cross-component contract changes.

## Development

The repository standardizes on Python 3.12 and uses one local development
environment at the repository root. On Windows, create or refresh it with:

```powershell
.\setup-dev.ps1
.\.venv\Scripts\Activate.ps1
```

The setup installs the locked krea2 dependencies and the monitor requirements
into `.venv`. The deployment manifests remain separate: `krea2/uv.lock` defines
the GPU guest environment, while `krea2-monitor/requirements.txt` defines the
Azure Function package. Sharing a local environment does not combine those
production artifacts.

- Application setup and tests: see `krea2/README.md`.
- Character LoKR training: see `character-training/README.md`.
- Monitor setup, tests, and Azure deployment: see `krea2-monitor/README.md` and
  `krea2-monitor/AZURE_FUNCTION_DEPLOYMENT.md`.
- Worker setup: see `worker-provisioning/README.md`.

## Deployment entry points

Deployment implementations stay with the component they deploy. The root is
only the index and coordinated rollout guide.

| Target | Entry point | Guide |
|---|---|---|
| Worker VM infrastructure | `worker-provisioning/infra/deploy.ps1` | `worker-provisioning/README.md` |
| Worker guest configuration | `worker-provisioning/ansible/worker.yml` | `worker-provisioning/README.md` |
| Krea2 guest service | `krea2/deploy/install-krea2pipe-service.sh` | `krea2/README.md` |
| Monitor Azure Function (PowerShell) | `krea2-monitor/infra/deploy.ps1` | `krea2-monitor/AZURE_FUNCTION_DEPLOYMENT.md` |
| Monitor Azure Function (Bash) | `krea2-monitor/infra/deploy.sh` | `krea2-monitor/AZURE_FUNCTION_DEPLOYMENT.md` |

The worker playbook configures build dependencies, the NVIDIA CUDA stack, the
four-disk RAID 0 volume, Go 1.26.5, GitHub CLI, NVM with Node.js 24 and GitHub
Copilot CLI, pinned Oh My Zsh with autosuggestion and syntax-highlighting
plugins, the enabled manually configured Caddy service, and rolling ComfyUI
plus 21 rolling custom-node repositories and verified, pinned model/LoRA assets
under `/data`. It installs and starts `comfy.service`, updates a persistent
monorepo clone for krea2pipe, then invokes the application-owned service
installer as its final step. It uses cloud-init only for first-boot SSH port
setup and deploys no Azure VM extensions.

## Imported krea2 history

The original `huangyingting/krea2` commit graph is preserved in this
repository. Commit `6e03198` is a subtree merge whose second parent is the
original krea2 tip, so the pre-monorepo commits remain reachable rather than
being copied as a history-less snapshot.

Git remotes are local configuration and are not cloned with the repository. To
inspect or import later upstream changes, configure the original repository as
fetch-only:

```powershell
git remote add krea2-upstream https://github.com/huangyingting/krea2.git
git remote set-url --push krea2-upstream DISABLED
git fetch krea2-upstream main
```

All monorepo pushes go to `origin`. A future history-preserving import can use
`git subtree pull --prefix=krea2 krea2-upstream main` after the working tree is
clean and the incoming changes have been reviewed.

## Deployment order for recovery-contract changes

When changing both recovery layers:

1. Test both subprojects.
2. Deploy the Azure Function monitor first.
3. Run the `krea2` service installer on each guest.
4. Verify the effective systemd policy and service health.
5. Verify a later timer cycle without deliberately failing production work.
