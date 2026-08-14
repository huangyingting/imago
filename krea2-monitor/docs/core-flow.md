# Core flow

## One monitor cycle

The daemon and Azure Function both call `run_once(config, credential_cache,
state)`. The cycle selects a bounded thread count and processes each VM
independently through `process_vm`.

```mermaid
flowchart TD
    Start[Begin cycle] --> Validate[Use validated configuration]
    Validate --> Pool[Create bounded VM worker pool]
    Pool --> Load[Load one VM's durable state]
    Load --> Reset[Apply changed recovery reset token\nor migrate legacy state]
    Reset --> Power[Read Azure instance-view power state]
    Power --> Decision{Power-state path}
    Decision -->|stopped/deallocated| Stopped[Evaluate containment and pending work]
    Decision -->|running| Running[Evaluate recovery lockout and service]
    Decision -->|transitioning| Skip[Preserve state and skip]
    Decision -->|unknown/missing| Unknown[Retry only a durable start intent; otherwise skip]
    Stopped --> Save[Persist every policy transition]
    Running --> Save
    Unknown --> Save
    Skip --> End[Finish VM]
    Save --> End
```

A `StateStoreError` stops the whole cycle because continuing without trustworthy
state could repeat a side effect or bypass containment. Other per-VM exceptions
are logged and do not prevent unrelated VMs from being processed.

## Step 1: synchronize operator and legacy state

Before reading power state, the monitor compares an optional configured
`recovery_reset_token` with `recovery_reset_token_hash`.

- If the token is new, it atomically clears service recovery and lockout,
  stores the new hash, and continues the same poll.
- If it matches the stored hash, it does nothing.
- If legacy `restart_attempts` is non-zero and no token update is being
  applied, the monitor treats the old counter as an already-consumed cloud
  recovery. This avoids granting an extra restart after an upgrade.

A reset token does not clear permanent disable; local operators use
`admin_cli.py enable` for that backend. For Blob-backed deployments, permanent
disable currently requires an explicit state-management procedure rather than
`admin_cli.py`, which edits only local JSON.

## Step 2: read Azure power state

`VmController.get_power_state` obtains instance view and extracts the first
`PowerState/...` status. Resource-not-found, Azure API failure, or missing power
status becomes no usable power state.

The monitor recognizes:

- running;
- stopped and deallocated;
- starting, stopping, and deallocating; and
- all other values as unsupported/unknown for policy purposes.

## Missing or unknown power state

An unknown power result is fail-closed unless state already contains
`start_retry_pending` from a previous job-approved start.

For a pending intent, the monitor:

1. clears it if recovery lockout or permanent disable now blocks auto-start;
2. waits if the backoff interval has not elapsed;
3. reevaluates `job_check` when due;
4. clears the intent if work is no longer pending; or
5. issues another idempotent start attempt.

Without that intent, no command, start, or stop is sent.

## Transitioning power state

`PowerState/starting`, `PowerState/stopping`, and
`PowerState/deallocating` are observed and skipped. Pending start state is
preserved. A later poll evaluates the completed state.

## Stopped or deallocated VM

The stopped path applies guards in this order:

1. **Recovery lockout:** clear stale start intent, record the power state, and
   leave the VM stopped without running `job_check`.
2. **Permanent disable:** clear stale start intent, record the power state, and
   leave the VM stopped without running `job_check`.
3. **Stop bookkeeping:** report an unexpected shutdown only when the monitor
   did not stop it and the previous observation was not already stopped.
4. **Pending work:** evaluate `job_check`.
5. **Retry cadence:** if a retry intent exists but is not due, update power
   bookkeeping and wait.
6. **Start:** save intent, then call Azure start.
7. **No work:** clear any stale start intent and leave the VM stopped.

### Start attempt ordering

Before Azure receives the start request, `_attempt_vm_start` persists:

- `start_retry_pending = true`;
- incremented `start_retry_attempts`;
- `start_retry_last_attempt_at`;
- cleared previous error code and message.

A successful Azure start clears all start-retry fields, records running, clears
`stopped_by_monitor`, and resets the legacy restart counter.

A failed result keeps the intent only when `StartResult.retryable` is true. The
latest classified code and a bounded error message are persisted. Permanent or
unclassified failures clear retry authorization, so a later unknown state
cannot manufacture another start.

### Capped start backoff

The initial delay defaults to 900 seconds and the maximum to 1800 seconds.
Configuration validation requires both to be positive and maximum to be at
least initial.

```mermaid
stateDiagram-v2
    [*] --> NoIntent
    NoIntent --> IntentSaved: job_check true; persist before start
    IntentSaved --> Running: start succeeds
    IntentSaved --> RetryPending: classified retryable failure
    IntentSaved --> NoIntent: permanent/unclassified failure
    RetryPending --> RetryPending: not due
    RetryPending --> IntentSaved: due and job_check true
    RetryPending --> NoIntent: job cleared / lockout / disable
    RetryPending --> Running: Azure later reports running
    Running --> NoIntent: clear start retry state
```

With default values:

| Recorded attempts | Next delay |
| ---: | ---: |
| 1 | 15 minutes |
| 2 | 30 minutes |
| 3 and later | 30 minutes |

The Function may still poll every five minutes. Polling observes health and
state without sending an allocation request until elapsed time reaches the
backoff.

## Running VM

A running observation records the power state, clears `stopped_by_monitor`, and
clears any pending VM-start intent.

If recovery lockout is already durable:

- normal mode retries deallocation immediately on each poll;
- `observe_only` logs the lockout but suppresses deallocation.

Otherwise the monitor queries the configured systemd unit through RunCommand:

```text
systemctl is-active SERVICE || true
```

Only exact known state lines are accepted. Azure stream wrappers and unrelated
stderr text are ignored for state selection.

## Service state: failed

### Observation mode

When `observe_only` is true, a failed service is logged but no restart,
lockout, or VM power action occurs.

### First terminal failure in an incident

When no cloud recovery has been issued:

1. persist `cloud_recovery_issued = true` and `recovery_started_at = now`;
2. clear the legacy counter;
3. call RunCommand with `systemctl reset-failed` and a non-blocking restart;
4. require an acceptance marker in output;
5. leave later polls to verify recovery.

If persistence fails, no command is sent. If RunCommand fails or cannot confirm
acceptance, the durable grant remains consumed.

### Failure after cloud recovery

When `cloud_recovery_issued` is already true, the monitor:

1. persists `recovery_lockout` and a reason;
2. deallocates the VM;
3. records monitor-owned stop state if deallocation succeeds; or
4. retains lockout and retries deallocation on later polls if it fails.

## Service state: active

An active observation clears the service-recovery incident if one exists. It
preserves `recovery_reset_token_hash` so an old token cannot unlock a future
incident.

The monitor then evaluates `work_check`:

- **true:** log healthy and working;
- **indeterminate:** leave the VM unchanged;
- **false in observation mode:** log and leave unchanged;
- **false in normal mode:** request deallocation and, only after a successful
  stop, persist permanent disable, its reason, monitor-owned stop state, and
  cleared start intent.

This ordering means a failed stop does not falsely claim that permanent
containment succeeded.

## Service state: unknown

Unknown service state preserves all recovery state and performs no destructive
action. It does not start the recovery timeout and does not reinterpret Azure
or shell failure as terminal application failure.

## Other known service states

Known non-active states include `activating`, `deactivating`, `inactive`,
`maintenance`, and `reloading`.

- If no cloud recovery is active, the monitor records no recovery action.
- If recovery is active but `recovery_started_at` is missing, it saves the
  current time and begins timeout accounting.
- If elapsed time is below `recovery_timeout_seconds`, it waits.
- If elapsed time reaches the timeout, normal mode persists lockout and
  deallocates; observation mode logs and suppresses containment.

Time spent in unknown service state does not itself trigger timeout handling.
The stored timestamp still represents when the recovery grant began, so a
later known non-active observation may find the wall-clock timeout elapsed.

## Service-recovery state machine

```mermaid
stateDiagram-v2
    [*] --> Healthy
    Healthy: active; incident clear
    Healthy --> GuestRetries: service exits unsuccessfully
    GuestRetries: systemd bounded local retries
    GuestRetries --> Healthy: local retry succeeds
    GuestRetries --> TerminalFailed: start limit exhausted
    TerminalFailed --> CloudRecovery: persist grant; reset-failed; queue restart
    CloudRecovery --> Healthy: later observation is active
    CloudRecovery --> Waiting: known non-active state
    CloudRecovery --> Locked: failed again
    CloudRecovery --> CloudRecovery: unknown; preserve state
    Waiting --> Healthy: active
    Waiting --> Waiting: below timeout or unknown
    Waiting --> Locked: known non-active at/after timeout
    Locked: durable lockout blocks auto-start
    Locked --> Deallocated: persist lockout before stop
    Deallocated --> Deallocated: job_check bypassed
    Deallocated --> Healthy: operator reset then successful recovery/start
```

## State clearing summary

| Event | Service incident | Start intent | Permanent disable | Reset-token hash |
| --- | --- | --- | --- | --- |
| VM start succeeds | unchanged | cleared | unchanged | preserved |
| Running VM observed | unchanged | cleared | unchanged | preserved |
| Service becomes active | cleared | already clear | unchanged | preserved |
| Job no longer pending | unchanged | cleared | unchanged | preserved |
| Recovery lockout/disable blocks start | unchanged | cleared | preserved | preserved |
| Changed reset token | cleared | unchanged | unchanged | replaced |
| Local `enable` command | cleared | unchanged | cleared | preserved |

## Timing model

There are three independent clocks:

- `poll_interval_seconds` controls the daemon loop only; the Function cadence is
  its NCRONTAB schedule.
- `start_retry_interval_seconds` and
  `start_retry_max_interval_seconds` control allocation-request backoff.
- `recovery_timeout_seconds` controls containment after a cloud service
  recovery remains in a known non-active state.

They are elapsed-time policies, not poll counters. A delayed invocation may
find a timer already expired and act during that invocation.
