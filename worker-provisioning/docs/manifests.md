# Manifests

Worker provisioning keeps large binaries out of Git and keeps third-party
checkout inventory separate from task logic. Three versioned YAML manifests are
loaded by `ansible/worker.yml`:

- [`custom-nodes.yml`](../custom-nodes.yml);
- [`models.yml`](../models.yml); and
- [`model-blueprint.yml`](../model-blueprint.yml).

Manifest version changes require corresponding validation and installer changes
before the version is accepted.

## Custom-node manifest

### Schema

The supported format is version 1:

```yaml
custom_node_manifest_version: 1
comfyui_custom_nodes:
  - name: Human-readable name
    repository: https://github.com/owner/repository
    destination: SafeDirectoryName
```

Current validation requires:

- manifest version exactly 1;
- exactly 21 entries;
- unique destinations;
- non-empty names;
- repository URLs matching GitHub HTTPS owner/repository syntax; and
- destinations beginning with an alphanumeric character and containing only
  alphanumerics, underscore, dot, or hyphen.

Destinations are relative to `/data/ComfyUI/custom_nodes`. Absolute paths and
path separators are not accepted by the naming pattern.

### Update behavior

Custom nodes intentionally do not have a manifest revision field. Each checkout
tracks its remote default branch:

1. Existing submodule-local untracked runtime artifacts are ignored for Git
   status without ignoring tracked changes.
2. The repository is cloned or updated with recursive submodules,
   `update: true`, and `force: false`.
3. Checkout retries three times for transient network failures.
4. `origin/HEAD` is refreshed automatically.
5. The configured origin URL is read and compared to the manifest.
6. Local `HEAD` must equal `origin/HEAD`.
7. A root `requirements.txt`, when present, is installed into the shared
   `/data/ComfyUI/.venv`.
8. After all entries, `python -m pip check` must succeed.

Local edits, a divergent branch, changed origin, or dependency conflict fail the
run. Provisioning does not reset or discard those conditions.

### Adding or replacing a custom node

1. Review repository ownership, license, maintenance status, installation
   behavior, and transitive code execution.
2. Choose a unique safe destination.
3. Add or replace the manifest entry.
4. Keep the required count aligned with validation and contract tests.
5. Update `tests/test_raid_contract.py` expected repositories/destinations.
6. Provision a test worker and verify recursive submodules and dependencies.
7. Run `pip check` and start ComfyUI to confirm node import compatibility.
8. Update the root README inventory if the human-readable list changes.

Tracking a remote default branch means maintainers accept upstream changes on
future runs. For a higher-assurance node, change the schema and installer to
support a reviewed immutable revision rather than encoding a revision in an
unvalidated ad hoc field.

## Model manifest

### Schema

The supported base format is version 1 with separate model, LoRA, and LoRA
catalog file lists:

```yaml
model_manifest_version: 1
comfyui_model_assets:
  - name: Human-readable asset
    source: huggingface
    url: https://example.invalid/revision/file.safetensors
    destination: diffusion_models/file.safetensors
    size_bytes: 123456
    sha256: 64-lowercase-hex-characters
    authentication: civitai  # optional
comfyui_lora_assets:
  - ...
comfyui_lora_catalog_files:
  - name: Human-readable catalog file
    source: lora-catalog/collection/.krea2-collection.json
    destination: loras/collection/.krea2-collection.json
```

`model-blueprint.yml` uses the same entry schemas under
`comfyui_blueprint_model_assets`, `comfyui_blueprint_lora_assets`, and
`comfyui_blueprint_lora_catalog_files`. It records assets discovered on the
VM02 reference worker that were not already in the curated base manifest.
Provisioning merges both version-1 manifests and rejects duplicate binary or
catalog destinations before any download.

Every asset requires:

- non-empty name;
- HTTPS URL;
- relative destination with no `..` path component;
- destination characters limited to letters, numbers, dot, underscore, space,
  slash, and hyphen;
- positive exact byte count;
- lowercase 64-character SHA-256; and
- authentication either absent/empty or `civitai`.

`source`, Civitai model-version ID, and Civitai file ID are descriptive and
review aids; integrity enforcement depends on URL, size, and SHA-256.

The combined inventory contains 13 model assets and 121 LoRAs. Together they
require 130,080,322,454 bytes (about 121.1 GiB), excluding `.part` files, Git
checkouts, virtual environments, caches, and application output. This includes
all non-placeholder model and LoRA binaries observed on VM02 plus the newer
approved KreaKult V2 style from the base manifest.

LoRA catalog files are small, versioned deployment assets. Their source and
destination must remain relative, traversal-free paths under `lora-catalog/`
and `loras/`, respectively. The five installed catalogs cover GirlsLike
characters, human controls, image controls, independent characters, and
styles. Provisioning installs them only after all binary assets have passed
size and SHA-256 verification, so Krea2 never observes a new collection that
points at incomplete first-deploy downloads.

### Authentication contract

If any entry uses `authentication: civitai`, the controller must provide
`civitai_token_file`. It must be a non-empty regular file with mode 0400 or
0600.

The deployment wrapper creates this file in an ephemeral WSL directory from a
PowerShell `SecureString`. The token value is not copied into inventory or URL.
For each authenticated asset, Ansible writes a mode-0600 temporary header file
on the worker with `no_log: true` and removes it in an `always` block.

### Asset lifecycle

```mermaid
flowchart TD
    Manifest[Validated manifest entry] --> Existing{Final file exists?}
    Existing -->|Yes| VerifyFinal[Check exact size and SHA-256]
    VerifyFinal -->|Valid| Keep[Retain final file]
    VerifyFinal -->|Invalid| Remove[Remove invalid final file]
    Existing -->|No| Partial[Inspect .part]
    Remove --> Partial
    Partial --> Oversize{Partial larger than expected?}
    Oversize -->|Yes| Drop[Delete partial]
    Oversize -->|No| Space[Calculate remaining bytes]
    Drop --> Space
    Space --> Capacity[Require enough free space]
    Capacity --> Download[Download or resume with curl]
    Download --> VerifyPart[Check exact size and SHA-256]
    VerifyPart --> Publish[Atomic mv to final path]
    Publish --> Mode[Set owner/group and mode 0644]
```

Download behavior includes redirects, connection timeout, five curl retries,
retry-all-errors, 10-second retry delay, and Ansible-level retry around the
whole command. HTTP range resume uses `--continue-at -`; curl status 33 causes
the incompatible partial to be removed and downloaded again.

A full-size `.part` with the wrong hash is removed by the download script before
retry. A final verification repeats exact size and hash before publication.

### Storage checks

Before transfer, the task computes remaining bytes after any valid-sized
partial and checks available bytes in the destination filesystem. This avoids
starting a known-impossible download but does not reserve space against other
processes.

Small test disks cannot hold the production manifest. Use
`-SkipModelDownloads` for an intentional asset-free smoke deployment, not as a
way to claim a production worker is complete.

### Adding or replacing a model

1. Confirm redistribution/use terms and record the source.
2. Prefer an immutable revision URL; never use `/resolve/main/` when the source
   supports commit-addressed files.
3. Download through a trusted test path and calculate exact byte size and
   SHA-256 independently.
4. Choose a destination under the correct ComfyUI model category.
5. Add the manifest entry to the curated base manifest or the reference-worker
   blueprint without credentials in URL or Git.
6. Update expected entries/counts and total storage documentation.
7. Test a fresh download and an interrupted `.part` resume.
8. Test existing-valid reuse and existing-invalid replacement.
9. Add or update the collection sidecars when the LoRA is user-selectable.
10. Start ComfyUI and the consuming node/pipeline to verify semantic
   compatibility; checksum correctness does not prove the file is the right
   model for the application.

### Updating checksums safely

A checksum mismatch is not a reason to edit the manifest until it passes.
Investigate whether:

- the upstream object changed at a mutable URL;
- a proxy or login page was downloaded;
- the wrong source revision was selected;
- the file is truncated; or
- the publisher intentionally released a new artifact.

Treat a new hash as a new supply-chain input requiring review. Change URL,
size, and hash together when the artifact version changes.

## Manifest invariants

1. Manifests contain metadata, never binary data or tokens.
2. Version 1 entries are validated before installation starts.
3. Destination paths cannot escape their intended roots.
4. Custom-node checkouts do not force-reset local state.
5. Model final paths contain only verified complete files.
6. Authenticated URLs do not carry query-string tokens.
7. Civitai secrets are temporary and suppressed from Ansible logs.
8. Contract tests enumerate the expected current repositories and assets.
