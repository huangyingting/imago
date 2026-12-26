# Proposal: multi-user control plane and GPU workers

**Status:** accepted direction, not implemented. The other documents in this
directory describe the current single-user implementation; this one describes
where it is going and which current decisions it replaces.

## Summary

Imago becomes a self-hostable multi-user service. Users sign in with an OpenID
Connect provider (social login), belong to personal and team **workspaces**,
and each workspace has its own queue, storage and quotas. A **control plane**
owns identity, workspaces, the job queue, the image catalog and storage; **GPU
workers** only render. Storage is an interface with interchangeable providers
(local disk, Azure Blob Storage). A single machine can run the control plane
and one worker together, which is the default self-hosted shape.

## Decisions

| Question | Decision |
| --- | --- |
| Topology | Control plane plus GPU workers; one machine may run both |
| Registration | Invite-only and open registration are both supported; invite-only is the default. Quotas apply in both modes. The first user becomes the system administrator |
| Storage | A storage interface with pluggable providers: local disk and Azure Blob Storage first |
| Control-plane database | PostgreSQL and SQLite share one data-access layer; tests and the first phases run on SQLite |
| Sharing | Team workspaces are supported |
| Existing data | Each existing node's gallery is imported into the first administrator's personal workspace at cutover |

## Current decisions this replaces

| Current decision (design.md) | Replaced by |
| --- | --- |
| Loopback-only API, no authentication; remote use needs a trusted proxy | Imago authenticates users (OIDC sessions) and scripts (access tokens) itself; the proxy only terminates TLS |
| Non-goal: a public network inference API | The control plane is a public, authenticated API |
| Non-goal: concurrent workers sharing state | Many workers share one control plane; each worker keeps only its model cache and scratch space |
| Filesystem output catalog; the gallery index is rebuilt from the files | The control-plane database is the catalog's source of truth; files are content addressed by catalog records |
| One rendering process per `state-dir` owns all state | The control plane owns state; workers lease jobs |

Unchanged: model contracts and descriptors, planning, profiles, the render
pipeline, residency and compilation, and the rule that pixel-affecting policy is
explicit and recorded in image metadata.

## Topology

```mermaid
flowchart LR
    U[Browser / script / MCP client] -->|HTTPS, session or token| P[TLS proxy]
    P --> CP[Control plane: API, Studio, scheduler]
    CP --> DB[(PostgreSQL or SQLite)]
    CP --> BS[(Blob store: disk or Azure Blob)]
    W1[GPU worker] -->|outbound HTTPS: lease, heartbeat, complete| CP
    W2[GPU worker] -->|outbound HTTPS| CP
    W1 -->|upload outputs, fetch inputs| BS
    W2 --> BS
    IDP[OIDC provider] <-->|sign-in| CP
```

- Workers open only outbound connections, so a worker keeps today's network
  posture (no inbound application port).
- The first release runs one control-plane instance. High availability is out of
  scope; the design keeps the control plane stateless apart from its database
  and blob store so it can be replicated later.
- Single-machine mode starts the control plane and one worker on the same host;
  the worker talks to the control plane over loopback through the same protocol.

## Identity and access

**Sign-in.** The control plane is an OIDC relying party (authorization code flow
with PKCE). The operator configures providers by issuer, client ID and a client
secret reference; Google, Microsoft Entra ID and Apple work as generic OIDC, and
so do self-hosted brokers (Keycloak, Authentik). GitHub offers OAuth 2.0 without
OIDC and gets a small dedicated adapter that requires a verified primary email.
Imago never stores passwords.

**Accounts.** A user is identified by `(issuer, subject)`; the email is a
display attribute, not the key. A user may link several provider identities.

**Registration modes** (system setting):

- `invite` (default): a sign-in creates an account only with a valid invitation.
  Invitations are single use, expire, and may be bound to an email address.
  System administrators invite to the platform; workspace owners invite to
  their team workspace, which also admits the person to the platform.
- `open`: any verified sign-in creates an account with the default quota.

**First administrator.** The first account becomes the system administrator.
So that whoever reaches a fresh deployment first cannot claim it, that first
sign-in must present a one-time setup code that the control plane prints on
its first start (and that `imago admin setup-code` prints again). The code stops
working once the administrator exists.

**Sessions.** Server-side session records; the browser holds an opaque
`__Host-` cookie (HttpOnly, Secure, SameSite=Lax) with idle and absolute
expiry. Disabling a user or removing a membership revokes the affected
sessions. The existing same-origin mutation guards stay; the Host check
compares against the configured public origin instead of the loopback address.

**Access tokens.** Personal access tokens serve scripts and MCP clients:
`Authorization: Bearer imago_pat_…`, bound to one workspace, with scopes
(`read`, `generate`, `manage`, `admin`) and an expiry. Only a hash of the token
is stored. They replace the MCP API keys that Caddy holds today.

**Workers** authenticate with worker credentials that a system administrator
registers and can revoke; they are not user tokens and carry no workspace.

## Workspaces, teams and authorization

| Entity | Purpose |
| --- | --- |
| User | Person; linked provider identities; system role (`admin` or `user`) |
| Workspace | Unit of ownership, queue, storage and quota; `personal` (one per user) or `team` |
| Membership | User × workspace with role `owner`, `editor` or `viewer` |
| Invitation | Single-use admission to the platform and/or a team workspace |
| Access token | Workspace-bound scripted access |
| Quota policy, usage ledger | Limits and measured consumption per workspace |
| Audit event | Sign-ins, invitations, role, token, quota and deletion actions |

**Workspace-scoped resources:** jobs and job results, images and favorites,
edit sessions, recipes, workflow templates and runs, comparisons and reviews,
identity and edit references, workspace LoRAs.

**System resources (administrators):** model bundles, the shared LoRA library,
model defaults and presets, the built-in workflow catalog, registration mode,
quota defaults, workers, node-local producers.

**Enforcement.** Every request resolves to a `Principal` (user, active
workspace, roles, token scopes). ControlPlane services take the principal, and
the data-access layer requires a workspace scope for every workspace-scoped
query; only administrator services may query across workspaces. Authorization
therefore lives in one layer rather than in each route. Every route declares its
access class (`public`, `user`, `workspace:<role>`, `admin`); a test fails when a
route has none, and isolation tests check that one workspace's IDs are never
visible from another.

Team members see the whole team workspace; a personal workspace is private.

## Quotas and scheduling

**Quotas** come from a system default, overridable per workspace. A team
workspace's quota is shared by its members.

| Limit | Enforced at |
| --- | --- |
| Queued jobs, batch size, pixels per image, steps | Submission (the single validation path every interface uses) |
| Concurrent running jobs | Dispatch |
| GPU seconds per day and per month | Dispatch; measured by the worker per job and recorded in the usage ledger |
| Stored bytes | Submission and upload; counted from catalog records |

**Priority classes**, highest first: `interactive` (edit-session turns, region
redraws and previews, image descriptions), `standard` (jobs), `batch` (workflow
runs, comparisons), `background` (node-local producers).

**Fair share.** Within a class, the dispatcher serves the eligible workspace
with the lowest recent GPU usage (an exponentially decayed GPU-seconds total)
and takes that workspace's jobs in order.

**Model affinity.** Loading a model costs far more than a render, so a worker
reports its resident model bundle. The dispatcher prefers a job for that bundle
when its workspace's usage is within a configured slack of the fairest
candidate. This bounds the unfairness while avoiding model swaps on every job.

**Capability matching.** Workers advertise GPU architecture, memory and
installed bundles; a job goes only to a worker that can run its model.

Interactive operations that today run synchronously on the request thread
become `interactive` jobs; the API waits on the result with a timeout, and the
dispatcher prefers the worker that already holds the session's model.

## Workers

A worker is today's inference runtime (backends, stages, residency,
compilation) plus a worker agent:

1. **Register** with capabilities and the installed release version.
2. **Lease** a job: the control plane assigns it with a lease deadline and an
   attempt ID. The job snapshot (the same compiled job request the submitted-job
   queue stores today) carries everything needed to render.
3. **Heartbeat** to extend the lease and report progress; progress reaches
   browsers through the existing event stream.
4. **Fetch inputs** (references, edit sources, LoRAs) from the blob store by
   content hash, caching them locally.
5. **Upload outputs** and their thumbnails to the blob store, through
   presigned uploads when the provider supports them.
6. **Complete** with a result manifest. The control plane records outputs and
   usage in one transaction.

An expired lease returns the job to the queue (at-least-once, as today). A late
completion from a worker whose lease expired is rejected by attempt ID, so an
evicted spot VM cannot record a duplicate result. Draining for deployment stays
as today: a worker stops leasing and finishes its running job.

## Storage

```text
BlobStore
  put(key, stream, content_type) -> BlobInfo     # write once; keys are never overwritten
  open(key, byte_range=None) -> stream
  head(key) -> BlobInfo | None
  delete(key)
  list(prefix) -> iterator                       # maintenance only
  presign_get(key, ttl, download_name) -> url | None
  presign_put(key, ttl, content_type) -> url | None
```

- **Providers:** `disk` (a root directory; write to a temporary name, then
  rename) and `azure-blob` (account URL and container; Microsoft Entra
  authentication through managed identity first, connection strings only when
  necessary). An S3-compatible provider fits the same interface later. The
  provider is a deployment setting; a per-workspace provider ("bring your own
  bucket") is a later extension.
- **Keys** are immutable and scoped:
  `workspaces/<id>/images/<yyyy>/<mm>/<image_id>.<ext>`,
  `workspaces/<id>/thumbnails/<image_id>.webp`,
  `workspaces/<id>/references/<sha256>`, `system/loras/…`.
- **Catalog.** Image records in the control-plane database are the source of
  truth: workspace, job, key, format, size, dimensions, generation data, search
  text, favorite flag, `deleted_at`. Images still embed their generation data so
  files stay self-describing, but the catalog never rebuilds itself by
  listing storage.
- **Write order.** Upload the blob, then commit the record. A periodic sweeper
  removes blobs with no record that are older than a grace period.
- **Deletion** sets `deleted_at` (a trash view with restore). A purge after
  the retention period deletes the blob.
- **Serving.** The API authorizes every read. With `azure-blob` it redirects to a
  short-lived user-delegation SAS URL; with `disk` it streams the file. Thumbnails
  are generated by the worker at upload time, so the control plane does no
  image processing.

## Control-plane database

- One data-access layer on SQLAlchemy Core serves PostgreSQL and SQLite. Tests
  and the first phases use SQLite. Continuous integration runs the store and
  scheduler tests on both dialects before PostgreSQL is used in production.
- Leasing uses `SELECT … FOR UPDATE SKIP LOCKED` on PostgreSQL and a short
  `BEGIN IMMEDIATE` transaction on SQLite (single control-plane instance).
- The current stores (submitted jobs, comparisons, workflow runs, edit
  sessions, recipes, workflow templates, favorites, identity references, the
  gallery index) move into this database with a workspace column. Recipes and
  templates become rows, not JSON files.

**Schema changes (decision needed).** Today a stored-format change resets the
job queues, and no code reads older formats. Accounts, workspaces, memberships
and the catalog cannot be dropped and recreated that way. The recommendation is
to keep "the application accepts only the current schema" while allowing
forward-only schema migrations for the control-plane database, applied by the
installer before the new release starts: no downgrade path, and no old-format
readers in application code. Job tables may keep the reset procedure.

## Node-local producers

The source queue reads prompt files on a node, and its index
(`.imago-source-queue.sqlite3`) must never be reset. It therefore stays on the
node, unchanged. The node's agent submits the next pending prompt as a
`background` job pinned to that node, into a configured target workspace (by
default the first administrator's personal workspace), and marks the prompt
complete when the control plane reports success. Idle generation works the same
way. Both stay administrator features.

## Security

The security model moves from "loopback service behind an operator proxy" to "a
public multi-user service"; `infra/docs/security.md` is updated with it.

- Isolation tests and the route access-class test described above.
- Rate limits per IP on sign-in and per workspace on submission.
- Audit events for administrator actions, sign-ins, invitations, token
  creation, quota changes and deletions.
- Upload validation: image decoding limits (dimensions and decompression
  bombs); LoRA uploads accept only safetensors and pass the family's LoRA
  validation.
- Adult-only workflow templates remain opt-in per request. With open
  registration, a system setting controls whether workspaces may opt in at all.
- Secrets (OIDC client secrets, storage credentials, worker credentials) come
  from environment or secret files, never from TOML committed to a repository.
- Security headers for Studio (content security policy, frame denial).

## Cutover of existing installations

Existing nodes hold single-user state. Following the stored-data policy, the
new release ships no readers for the old stores; cutover uses product features
and the existing queue procedure:

1. Deploy the control plane and sign in as the first administrator.
2. Export queued and running jobs on each node (the existing queue-reset
   procedure) and resubmit them into the administrator's workspace through the
   API. Completed job history, comparison runs, workflow runs and edit sessions
   are not carried over.
3. Import each node's gallery with an administrator **import-from-directory**
   command. It reads images and their embedded generation data (current
   metadata version; older images import without generation data), uploads them
   to the blob store and creates catalog records in the administrator's personal
   workspace, deduplicating by content hash and tagging each import with a
   collection name.
4. Export recipes and workflow templates from each node through the current API
   and import them into the workspace.
5. Convert each node into a worker. Its source queue and prompt files stay in
   place as a node-local producer.

## Phases

Each phase is shippable on its own and keeps the current deployment working.

1. **Storage and catalog.** BlobStore with `disk` and `azure-blob`, the
   control-plane data-access layer on SQLite, the database as the catalog's
   source of truth, trash and purge. Still single-user.
2. **Identity.** OIDC sign-in (generic plus GitHub), sessions, setup code and
   first administrator, registration modes and invitations, access tokens for
   the API and MCP. Caddy terminates TLS only.
3. **Workspaces and teams.** Personal and team workspaces, memberships and
   roles, workspace scoping of every resource, central authorization, route
   access classes and isolation tests, a workspace switcher in Studio.
4. **Quotas and fair scheduling.** Quota policies and the usage ledger,
   submission-time limits, priority classes, fair-share dispatch with model
   affinity.
5. **Control plane and workers.** The worker agent and lease protocol, capability
   matching, presigned transfers, requeue on lease expiry, single-machine mode,
   node-local producers, and a fleet overview (absorbs the first phase of the
   multi-node coordination work).
6. **PostgreSQL and cutover.** PostgreSQL in CI and production, the
   import-from-directory command, the migration of existing nodes, and the
   updated security documentation.
