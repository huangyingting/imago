# Design

## Purpose

`imago-monitor` keeps Azure worker VMs available only when work is pending and
contains failures when the configured Linux service cannot recover safely. It
is deliberately a small policy engine around Azure Compute, systemd, and
persistent per-VM state; it is not a workload scheduler or a replacement for
the guest service manager.

The same policy runs in two forms:

- a continuously running Python process with local JSON state; or
- a Python 3.12 Azure Function timer with Blob-backed state.

Both forms execute `monitor.run_once`, so deployment topology does not change
the recovery contract.

## Design goals

### Fail safe under uncertainty

Missing instance-view data, failed RunCommand calls, unavailable hooks, and
unknown service state are not proof that a destructive action is safe. The
monitor therefore leaves the VM unchanged unless it has enough positive,
durable evidence for the action.

Examples:

- an unknown power state does not cause a start unless a previous
  job-approved start left a retryable durable intent;
- an unavailable `work_check` returns indeterminate rather than false;
- an unknown service state does not consume recovery, create lockout, or stop
  the VM;
- corrupt or concurrently changed state terminates the cycle rather than
  silently discarding safety flags.

### Persist decisions before external side effects

Azure operations and RunCommand are distributed side effects. Their result can
be indeterminate if a process exits or a request times out. The monitor writes
the decision first, then performs the external operation:

1. A VM start intent is saved before `begin_start`.
2. The incident's one cloud-recovery grant is saved before RunCommand queues a
   service restart.
3. Recovery lockout is saved before VM deallocation.

This ordering favors a missed duplicate action over an unsafe duplicate action.
A timeout may leave a grant consumed, but it cannot cause repeated recovery
commands after every timer invocation.

### Separate fast guest recovery from slow cloud recovery

Systemd is the correct place for frequent local process retries. The repository
service policy uses bounded guest retries—five starts within five minutes,
spaced by 30 seconds. Azure polling is slower and more expensive, so the cloud
layer intervenes only after systemd reports terminal `failed`.

The cloud grants exactly one reset-and-restart per incident. If that recovery
fails again or remains in a known non-active state beyond the configured
timeout, the monitor contains the incident rather than creating an unlimited
restart loop.

### Make business checks explicit and replaceable

The monitor cannot infer whether real work exists or progresses. Those answers
belong to the queue and application, so they are hooks:

| Decision | Hook | Meaning |
| --- | --- | --- |
| May a stopped VM start? | `job_check` | Positive evidence that pending work exists |
| Is an active service useful? | `work_check` | Positive or indeterminate evidence about real progress |

`job_check` supports `always`, monitor-host `file`, and monitor-host `http`.
Failures resolve to no pending job and therefore suppress a start. VM-side
commands are not accepted because a stopped VM cannot execute them to authorize
its own start.

`work_check` supports `systemd_only`, VM-side `command`, and VM-side
`log_activity`. A confirmed command exit code of zero means working and a
confirmed nonzero exit means not working. Transport failures or missing result
markers resolve to indeterminate and therefore suppress permanent disable and
deallocation.

The permissive defaults are suitable for commissioning, not strong workload
proof. Production deployments should use checks tied to the actual queue and
application.

### Keep containment durable and operator-controlled

There are two intentionally different containment modes:

- **Recovery lockout** follows a failed cloud recovery or recovery timeout. It
  blocks auto-start and causes a running VM to be deallocated.
- **Permanent disable** follows a conclusive `work_check == false` while the
  service is active. It prevents future auto-start after the VM is stopped.

Neither state clears merely because a new timer invocation starts. Operators
must first fix the underlying problem and then perform an explicit reset.

For the local state backend, `admin_cli.py` provides `unlock-recovery` and
`enable`. For Blob-backed Azure Function state, Function-key-protected
management routes provide equivalent explicit actions. The
`recovery_reset_token` generation is available as a deployment-driven reset.
The state stores a SHA-256 hash of the applied generation; reusing the
same token cannot unlock a later incident.

### Separate deployment configuration from runtime control

`IMAGO_MONITOR_CONFIG_JSON` remains an infrastructure-owned inventory and
policy document. The management API never rewrites Function App settings.
Instead, explicit per-VM controls live in a separate ETag-protected
`control.json` Blob:

- `managed` applies normal configured policy;
- `observe` reads status but suppresses every VM/service side effect and does
   not clear recovery incidents; and
- `suspended` bypasses monitoring and auto-start, with an optional one-shot
   deallocation before the generation is acknowledged.

The control document is persisted before the timer sees a requested action.
The timer clears stale start intent before applying suspension. Successful
deallocation is acknowledged in runtime state; failure leaves the generation
pending for a later timer. Returning to `managed` does not silently clear
recovery lockout or permanent disable.

Control and runtime state use different Blobs because HTTP control writes and
timer state writes have different owners. ETags reject competing API updates
without creating routine conflicts with timer bookkeeping. A missing control
Blob means no explicit overrides. An unavailable or malformed existing control
document fails the timer before any VM action.

## Safety invariants

The implementation and tests preserve these invariants:

1. **A locked VM never auto-starts.** Lockout is checked before `job_check` for
   stopped VMs.
2. **Permanent disable never auto-starts.** It is also checked before
   `job_check`.
3. **Unknown state is non-destructive.** Unknown service or unrelated unknown
   power state cannot restart, stop, or lock a VM.
4. **A cloud recovery is issued at most once per incident.** The grant is
   durable before RunCommand and remains consumed after an indeterminate
   result.
5. **Lockout precedes deallocation.** If lockout persistence fails, no stop is
   sent. If deallocation fails afterward, later polls retry while preserving
   lockout.
6. **Start retry is narrowly authorized.** A retry requires a persisted
   job-approved intent and a classified transient, capacity, or timeout result.
7. **Start backoff is bounded.** Defaults wait 15 minutes after the first
   failure and 30 minutes after later failures, capped by
   `start_retry_max_interval_seconds`.
8. **State corruption fails closed.** The monitor does not replace malformed
   state with defaults.
9. **Concurrent Blob updates fail closed.** ETag mismatch stops the invocation.
10. **Observation mode suppresses recovery side effects.** It may inspect a VM
    and perform a job-gated start, but it does not restart services, create
    recovery lockout, permanently disable, or deallocate.
11. **Operator suspension precedes normal policy.** It bypasses recovery-reset,
   job, work, and service logic and clears outstanding start intent.
12. **API observe suppresses starts too.** Unlike configured commissioning
   observation, runtime operator observation performs no power side effects.
13. **Control failure blocks the Function cycle.** An unreadable or malformed
   control document cannot silently reactivate normal management.

## Retry policy

VM start failures are divided into three classes:

- capacity and allocation failures such as
  `OverconstrainedAllocationRequest`, `AllocationFailed`, `SkuNotAvailable`,
  and zonal allocation failures;
- transient ARM responses such as HTTP 408, 409, 429, and 5xx, plus start
  timeouts;
- permanent or unclassified failures such as authorization or invalid
  configuration.

Only the first two classes keep the start intent pending. The delay for a
pending intent is:

$$
\min(\text{maximum interval},\;\text{initial interval}\times 2^{a-1})
$$

where $a$ is the number of recorded start attempts and the exponent is bounded
in code. With defaults, attempt 1 waits 900 seconds; attempts 2 and later wait
1800 seconds because the maximum is 1800.

A successful start, a running observation, a cleared `job_check`, lockout, or
permanent disable clears the start-retry state.

## Recovery policy

The service-recovery incident begins when Azure observes terminal `failed` and
persists `cloud_recovery_issued`. The monitor then executes:

```text
systemctl reset-failed SERVICE &&
systemctl --no-block restart SERVICE
```

A marker confirms that RunCommand accepted the command. Acceptance is not
considered recovery; later polls verify service state.

- `active` clears the incident while preserving the applied reset-token hash.
- `failed` after the grant creates lockout.
- another known non-active state starts or continues timeout evaluation.
- `unknown` preserves the incident without advancing containment.

## Non-goals

The monitor does not:

- schedule or dequeue jobs;
- guarantee Azure Spot capacity;
- replace systemd's local restart policy;
- infer application progress without a configured hook;
- manage Windows services;
- coordinate several independent monitor instances against one state object;
- edit deployment inventory, hooks, credentials, or RBAC through the runtime
   management API;
- provide retained application telemetry by default; or
- cross Microsoft Entra tenant boundaries with one managed identity.

## Stored data and change policy

State, control, and command records are read only in their current schema
(state and controls are schema 1, commands schema 2). Every state record must
carry every field. There are no readers for older shapes, key migrations, or
field back-fills. When a stored format changes,
reset the affected state Blob or file instead, after confirming that no VM is
locked out or mid-recovery.

Changes to action ordering, state clearing, error classification, hook
semantics, or retry timing are safety-sensitive. They should include regression
tests and corresponding updates to [Core flow](core-flow.md) and
[Operations](operations.md).
