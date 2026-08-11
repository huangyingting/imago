# Multi-account device-code setup

Use this setup when the Azure accounts that manage your VMs must sign in
interactively and you cannot use service principals.

Each credential name gets its own persistent token cache. The account sessions
therefore remain separate even when multiple accounts belong to the same
tenant. Refresh tokens can still expire or be revoked, so device-code
authentication may occasionally need to be repeated.

## 1. Install the monitor

```bash
sudo mkdir -p /opt/krea2-monitor /etc/krea2-monitor \
  /var/lib/krea2-monitor /var/log/krea2-monitor
sudo cp -r . /opt/krea2-monitor

sudo useradd --system \
  --home-dir /var/lib/krea2-monitor \
  --shell /usr/sbin/nologin \
  krea2monitor || true

sudo chown -R krea2monitor:krea2monitor \
  /opt/krea2-monitor /var/lib/krea2-monitor /var/log/krea2-monitor

sudo -u krea2monitor -H python3 -m venv /opt/krea2-monitor/venv
sudo -u krea2monitor -H /opt/krea2-monitor/venv/bin/pip install \
  -r /opt/krea2-monitor/requirements.txt
```

The service account must have a persistent home directory because the
device-code token caches are user-scoped. If the account already exists,
confirm its configured home:

```bash
getent passwd krea2monitor
```

If necessary, correct it:

```bash
sudo usermod --home /var/lib/krea2-monitor krea2monitor
```

## 2. Configure each Azure account

Copy the example configuration:

```bash
sudo cp /opt/krea2-monitor/config.example.yaml \
  /etc/krea2-monitor/config.yaml
sudo chown root:krea2monitor /etc/krea2-monitor/config.yaml
sudo chmod 640 /etc/krea2-monitor/config.yaml
```

Add one uniquely named credential for each account. Use the tenant in which
that account accesses its VMs:

```yaml
credentials:
  account-one:
    auth_type: device_code
    tenant_id: "11111111-1111-1111-1111-111111111111"

  account-two:
    auth_type: device_code
    tenant_id: "22222222-2222-2222-2222-222222222222"

  account-three:
    auth_type: device_code
    tenant_id: "33333333-3333-3333-3333-333333333333"
```

Credential names must be unique. If two accounts use the same tenant, give
them different names but use the same `tenant_id`.

## 3. Assign each VM to its account

Every VM references the credential that has permission to manage it:

```yaml
vms:
  - name: account-one-vm-a
    credential: account-one
    subscription_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    resource_group: "rg-account-one"
    vm_name: "vm-a"
    job_check:
      type: always
    work_check:
      type: systemd_only

  - name: account-one-vm-b
    credential: account-one
    subscription_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    resource_group: "rg-account-one"
    vm_name: "vm-b"
    job_check:
      type: always
    work_check:
      type: systemd_only

  - name: account-two-vm-c
    credential: account-two
    subscription_id: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    resource_group: "rg-account-two"
    vm_name: "vm-c"
    job_check:
      type: always
    work_check:
      type: systemd_only
```

Repeat the VM block for the remaining subscriptions and VMs. The signed-in
account needs VM start, stop, deallocate, instance-view, and RunCommand
permissions on each configured resource group.

Replace the permissive `job_check` and `work_check` examples with checks that
represent real pending work and application health before running the monitor
continuously.

## 4. Authenticate without changing any VM

Run the following command as the same Linux user that runs the service. It
authenticates every configured credential but does not process the `vms`
section, so it cannot start, stop, or run commands on a VM:

```bash
cd /opt/krea2-monitor
sudo -u krea2monitor -H \
  /opt/krea2-monitor/venv/bin/python - \
  /etc/krea2-monitor/config.yaml <<'PY'
import sys

import yaml

from azure_client import build_credential

with open(sys.argv[1], encoding="utf-8") as config_file:
    config = yaml.safe_load(config_file)

for name, credential_config in config.get("credentials", {}).items():
    if credential_config.get("auth_type") != "device_code":
        continue
    print(f"Authenticating {name}...")
    credential = build_credential(name, credential_config)
    credential.get_token("https://management.azure.com/.default")
    print(f"Authenticated {name}.")
PY
```

For each prompt:

1. Open the displayed Microsoft device-login URL.
2. Enter the displayed code.
3. Sign in with the account named immediately before the prompt.
4. Return to the terminal and wait for the next account.

Run the command a second time. It should finish without displaying new device
codes, confirming that all sessions can be loaded from their caches.

## 5. Test one monitor cycle

Review the configured hooks first: a cycle can start or deallocate VMs and can
restart the configured service.

```bash
sudo -u krea2monitor -H \
  /opt/krea2-monitor/venv/bin/python \
  /opt/krea2-monitor/monitor.py \
  --config /etc/krea2-monitor/config.yaml \
  --once
```

Check the output and confirm that each VM used its assigned credential.

## 6. Start the systemd service

Ensure the unit uses the same service account and configuration path:

```ini
[Service]
User=krea2monitor
Group=krea2monitor
WorkingDirectory=/opt/krea2-monitor
ExecStart=/opt/krea2-monitor/venv/bin/python /opt/krea2-monitor/monitor.py --config /etc/krea2-monitor/config.yaml
```

Install and start it:

```bash
sudo cp /opt/krea2-monitor/systemd/krea2-monitor.service \
  /etc/systemd/system/krea2-monitor.service
sudo systemctl daemon-reload
sudo systemctl enable --now krea2-monitor
sudo journalctl -u krea2-monitor -f
```

## 7. Reauthenticate an expired account

If logs report an authentication failure:

```bash
sudo systemctl stop krea2-monitor
```

Repeat the authentication-only command from step 4, signing in with the
requested account, then restart the service:

```bash
sudo systemctl start krea2-monitor
sudo journalctl -u krea2-monitor -f
```

Always authenticate as `krea2monitor`. Authenticating as your normal shell
user writes to a different user-scoped cache that the service cannot use.
