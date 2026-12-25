# Multi-account device-code setup

Use this setup when the Azure accounts that manage your VMs must sign in
interactively and you cannot use service principals.

Each credential name gets its own persistent token cache. The account sessions
therefore remain separate even when multiple accounts belong to the same
tenant. Refresh tokens can still expire or be revoked, so device-code
authentication may occasionally need to be repeated.

## 1. Install the monitor

Run from the `monitor/` directory so the copied checkout contains the service
files and configuration example.

```bash
sudo mkdir -p /opt/imago-monitor /etc/imago-monitor \
  /var/lib/imago-monitor /var/log/imago-monitor
sudo cp -r . /opt/imago-monitor

sudo useradd --system \
  --home-dir /var/lib/imago-monitor \
  --shell /usr/sbin/nologin \
  imagomonitor || true

sudo chown -R imagomonitor:imagomonitor \
  /opt/imago-monitor /var/lib/imago-monitor /var/log/imago-monitor

sudo -u imagomonitor -H python3 -m venv /opt/imago-monitor/venv
sudo -u imagomonitor -H /opt/imago-monitor/venv/bin/pip install \
  -r /opt/imago-monitor/requirements.txt
```

The service account must have a persistent home directory because the
device-code token caches are user-scoped. If the account already exists,
confirm its configured home:

```bash
getent passwd imagomonitor
```

If necessary, correct it:

```bash
sudo usermod --home /var/lib/imago-monitor imagomonitor
```

## 2. Configure each Azure account

Copy the example configuration:

```bash
sudo cp /opt/imago-monitor/config.example.yaml \
  /etc/imago-monitor/config.yaml
sudo chown root:imagomonitor /etc/imago-monitor/config.yaml
sudo chmod 640 /etc/imago-monitor/config.yaml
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
    services:
      - name: imago
        work_check:
          type: systemd_only

  - name: account-one-vm-b
    credential: account-one
    subscription_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    resource_group: "rg-account-one"
    vm_name: "vm-b"
    job_check:
      type: always
    services:
      - name: imago
        work_check:
          type: systemd_only

  - name: account-two-vm-c
    credential: account-two
    subscription_id: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    resource_group: "rg-account-two"
    vm_name: "vm-c"
    job_check:
      type: always
    services:
      - name: imago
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

Run the monitor's authentication-only mode as the same Linux user that runs
the service. It validates the configuration, authenticates one named
credential, and exits before state or commands are opened or any VM is
processed, so it cannot start, stop, or run commands on a VM:

```bash
cd /opt/imago-monitor
sudo -u imagomonitor -H \
  /opt/imago-monitor/venv/bin/python \
  /opt/imago-monitor/monitor.py \
  --config /etc/imago-monitor/config.yaml \
  --authenticate account-one
```

Repeat the command with each configured device-code credential name. For each
run, a fresh device-code challenge is always requested and the saved
authentication record is replaced. For each prompt:

1. Open the displayed Microsoft device-login URL.
2. Enter the displayed code.
3. Sign in with the account named immediately before the prompt.
4. Return to the terminal and wait for the success message.

The success message confirms that the authentication record and token cache
were updated for the service user.

## 5. Test one monitor cycle

Review the configured hooks first: a cycle can start or deallocate VMs and can
restart the configured service.

```bash
sudo -u imagomonitor -H \
  /opt/imago-monitor/venv/bin/python \
  /opt/imago-monitor/monitor.py \
  --config /etc/imago-monitor/config.yaml \
  --once
```

Check the output and confirm that each VM used its assigned credential.

## 6. Start the systemd service

Ensure the unit uses the same service account and configuration path:

```ini
[Service]
User=imagomonitor
Group=imagomonitor
WorkingDirectory=/opt/imago-monitor
ExecStart=/opt/imago-monitor/venv/bin/python /opt/imago-monitor/monitor.py --config /etc/imago-monitor/config.yaml
```

Install and start it:

```bash
sudo cp /opt/imago-monitor/systemd/imago-monitor.service \
  /etc/systemd/system/imago-monitor.service
sudo systemctl daemon-reload
sudo systemctl enable --now imago-monitor
sudo journalctl -u imago-monitor -f
```

## 7. Reauthenticate an expired account

If logs report an authentication failure:

```bash
sudo systemctl stop imago-monitor
```

Repeat the authentication-only command from step 4, signing in with the
requested account, then restart the service:

```bash
sudo systemctl start imago-monitor
sudo journalctl -u imago-monitor -f
```

Always authenticate as `imagomonitor`. Authenticating as your normal shell
user writes to a different user-scoped cache that the service cannot use.
