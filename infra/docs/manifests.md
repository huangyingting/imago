# Manifests

Worker provisioning keeps large binaries out of Git and keeps the asset
inventory separate from task logic. One versioned YAML manifest,
[`models.yml`](../models.yml), is loaded by `ansible/worker.yml`. Imago also
reads its `model_bundles` and asset entries to build the packaged bundle
catalog.

Manifest version changes require corresponding validation and installer changes
before the version is accepted.

## Model manifest

### Schema

The supported base format is version 1 with separate model, LoRA, and LoRA
catalog file lists:

```yaml
model_manifest_version: 1
model_assets:
  - name: Human-readable asset
    source: huggingface
    url: https://example.invalid/revision/file.safetensors
    destination: diffusion_models/file.safetensors
    size_bytes: 123456
    sha256: 64-lowercase-hex-characters
    authentication: civitai  # optional
lora_assets:
  - ...
lora_catalog_files:
  - name: Human-readable catalog file
    source: lora-catalog/collection/.imago-collection.json
    destination: loras/collection/.imago-collection.json
```

Every asset requires:

- non-empty name;
- HTTPS URL;
- relative destination with no `..` path component;
- destination characters limited to letters, numbers, dot, underscore, space,
  slash, and hyphen;
- positive exact byte count;
- lowercase 64-character SHA-256; and
- authentication either absent/empty, `civitai`, or `huggingface`.

`source`, Civitai model-version ID, and Civitai file ID are descriptive and
review aids; integrity enforcement depends on URL, size, and SHA-256.

The pinned inventory contains 46 model assets and 184 LoRAs. Together they
require 223,171,340,107 bytes (about 207.8 GiB), excluding `.part` files,
caches, and application output. Destinations are relative to the Imago model
root, `/data/ComfyUI/models`.

LoRA catalog files are small, versioned deployment assets. Their source and
destination must remain relative, traversal-free paths under `lora-catalog/`
and `loras/`, respectively. The five installed catalogs cover GirlsLike
characters, human controls, image controls, independent characters, and
styles. Provisioning installs them only after all binary assets have passed
size and SHA-256 verification, so Imago never observes a new collection that
points at incomplete first-deploy downloads.

### Authentication contract

Authenticated entries require a matching controller-side token file:
`civitai_token_file` for `authentication: civitai`, or
`huggingface_token_file` for `authentication: huggingface`. Each must be a
non-empty regular file with mode 0400 or 0600.

The deployment wrapper creates these files in an ephemeral WSL directory from
PowerShell `SecureString` values. Token values are not copied into inventory or
URLs.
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
4. Choose a destination under the model category directory Imago expects
   (see `app/backend/imago/model_layout.py`).
5. Add the manifest entry without credentials in URL or Git.
6. Update expected entries/counts and total storage documentation.
7. Test a fresh download and an interrupted `.part` resume.
8. Test existing-valid reuse and existing-invalid replacement.
9. Add or update the collection sidecars when the LoRA is user-selectable.
10. Render with Imago to verify semantic compatibility; checksum correctness
   does not prove the file is the right model for the application.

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
4. Model final paths contain only verified complete files.
5. Authenticated URLs do not carry query-string tokens.
6. Civitai secrets are temporary and suppressed from Ansible logs.
7. Contract tests enumerate the expected current assets.
