# Krea 2 platform

This monorepo is the single source of truth for the Krea 2 application, worker
provisioning, and Azure operations. The components remain independently
testable and deployable:

| Directory | Owns |
|---|---|
| `krea2/` | GPU application, Python environment, runtime configuration, guest systemd unit, and guest deployment |
| `krea2-monitor/` | Azure Function monitor, durable incident state, Azure infrastructure, VM recovery lockout, and deallocation |
| `worker-provisioning/` | Worker VM infrastructure and repeatable guest setup: RAID, ComfyUI, models, LoRAs, and installation of the krea2 service |

The recovery contract has one owner at each layer:

1. `krea2/deploy/install-krea2pipe-service.sh` installs the guest service and
   its bounded local retry policy.
2. `krea2-monitor/` observes terminal guest failure and grants at most one
   Azure recovery per incident before durable lockout and containment.

Keeping both components in one repository prevents their shared recovery
contract from drifting while preserving separate deployment lifecycles. A
change under one subproject does not require deploying the other unless the
cross-component contract changes.

## Development

The repository standardizes on Python 3.12. Each subproject maintains its own
environment because the GPU application and Azure Function have intentionally
different dependency sets.

- Application setup and tests: see `krea2/README.md`.
- Monitor setup, tests, and Azure deployment: see `krea2-monitor/README.md` and
  `krea2-monitor/AZURE_FUNCTION_DEPLOYMENT.md`.
- Worker setup: see `worker-provisioning/README.md`.

## Deployment order for recovery-contract changes

When changing both recovery layers:

1. Test both subprojects.
2. Deploy the Azure Function monitor first.
3. Run the `krea2` service installer on each guest.
4. Verify the effective systemd policy and service health.
5. Verify a later timer cycle without deliberately failing production work.
