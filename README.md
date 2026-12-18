# Imago

This monorepo is the single source of truth for the Imago application, worker
provisioning, and Azure operations. The components remain independently
testable and deployable:

| Directory | Owns |
|---|---|
| `app/` | GPU application, Python environment, runtime configuration, guest systemd unit, and guest deployment |
| `monitor/` | Azure Function monitor, durable incident state, Azure infrastructure, VM recovery lockout, and deallocation |
| `infra/` | Worker VM infrastructure and repeatable guest setup: CUDA, RAID, Go/Node/Zsh tooling, ComfyUI, custom nodes, and pinned models |
| `app/training/` | Drop-folder dataset preparation, identity/quality selection, resumable Krea 2 LoKR training, and checkpoint evaluation |

The recovery contract has one owner at each layer:

1. `app/deploy/install-imago-service.sh` installs the guest service and
   its bounded local retry policy.
2. `monitor/` observes terminal guest failure and grants at most one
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

The setup installs the locked Imago dependencies and the monitor requirements
into `.venv`. The deployment manifests remain separate: `app/uv.lock` defines
the GPU guest environment, while `monitor/requirements.txt` defines the
Azure Function package. Sharing a local environment does not combine those
production artifacts.

- Application setup and tests: see `app/README.md`.
- Krea2Pipe installation migration: see `app/docs/migration.md`.
- LoKR training automation: see `app/training/README.md`.
- Monitor setup, tests, and Azure deployment: see `monitor/README.md` and
  `monitor/AZURE_FUNCTION_DEPLOYMENT.md`.
- Worker setup: see `infra/README.md`.

## Deployment entry points

Deployment implementations stay with the component they deploy. The root is
only the index and coordinated rollout guide.

| Target | Entry point | Guide |
|---|---|---|
| Worker VM infrastructure | `infra/azure/deploy.ps1` | `infra/README.md` |
| Worker guest configuration | `infra/ansible/worker.yml` | `infra/README.md` |
| Imago guest service | `app/deploy/install-imago-service.sh` | `app/README.md` |
| Monitor Azure Function (PowerShell) | `monitor/infra/deploy.ps1` | `monitor/AZURE_FUNCTION_DEPLOYMENT.md` |
| Monitor Azure Function (Bash) | `monitor/infra/deploy.sh` | `monitor/AZURE_FUNCTION_DEPLOYMENT.md` |

The worker playbook configures build dependencies, the NVIDIA CUDA stack, the
four-disk RAID 0 volume, Go 1.26.5, GitHub CLI, NVM with Node.js 24 and GitHub
Copilot CLI, pinned Oh My Zsh with autosuggestion and syntax-highlighting
plugins, the enabled manually configured Caddy service, and rolling ComfyUI
plus 21 rolling custom-node repositories and verified, pinned model/LoRA assets
under `/data`. It installs and starts `comfy.service`, updates a persistent
monorepo clone for imago, then invokes the application-owned service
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
`git subtree pull --prefix=app krea2-upstream main` after the working tree is
clean and the incoming changes have been reviewed.

## Deployment order for recovery-contract changes

When changing both recovery layers:

1. Test both subprojects.
2. Deploy the Azure Function monitor first.
3. Run the `imago` service installer on each guest.
4. Verify the effective systemd policy and service health.
5. Verify a later timer cycle without deliberately failing production work.
