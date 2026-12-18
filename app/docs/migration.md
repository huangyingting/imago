# Krea2Pipe to Imago migration

The runtime does not accept legacy package, service, state, browser, or metadata
names. Run this migration before installing the Imago release. It is safe to
rerun after a partial migration; it refuses conflicting data rather than merging
it. The script does not back up data or roll back the product rename.
Use Python 3.12 and the app environment (`cd app && uv sync` if needed).

```bash
sudo app/.venv/bin/python app/deploy/migrate-imago.py --dry-run
sudo app/.venv/bin/python app/deploy/migrate-imago.py
sudo app/deploy/install-imago-service.sh
```

Before the first run, stop the old service if necessary and take an independent
backup of `/data/krea2`, including state and media, plus any separately located
training root. For example, use `rsync -a` to a separate disk with enough
space; the deployment installer's rollback is for release transactions, not a
backup of the renamed data. For a rerun after Imago is installed, stop
`imago.service` before migrating its SQLite state, then start it again after
verification. `--skip-images` is appropriate if image metadata was already
migrated; `--skip-service` leaves service management untouched and cannot be
combined with `--training-config`.

The migration stops and disables `krea2pipe.service` before moving data, then
removes its systemd unit and `/usr/local/libexec/krea2pipe-service` after a
successful migration. It renames `/data/krea2` to `/data/imago`, updates the
active release symlink and either old or already-renamed configuration,
checkpoints and renames SQLite state, rewrites prompt profile directives,
renames LoRA sidecars, and updates embedded generation metadata without
changing image pixels. It also rewrites saved output and configuration paths
in submitted, idle and comparison queues. It refuses conflicting source and
target paths or source-queue identities; it never silently deletes a target
history. The ComfyUI model root is unchanged.

`--dry-run` checks config and state conflicts, reports affected job queue rows,
source queue identities/paths, image counts, and planned service operations
without writing anything. It does not scan image metadata in dry-run mode.
Historical source patterns outside the current configuration and the standard
prompt directory/glob can be supplied with `--source-pattern
'/data/krea2/prompts/archive/*.txt'`; repeat the flag for entries of a combined
historical source configuration.

## Training and browser state

Training data moves separately from `/data/krea2-training` to
`/data/imago-training` when present. The old `lora-training.service` and
`krea2-queue-stop.timer` are retired when present. The migration does not
automatically start training: it can stop Imago to reserve the GPU. To install
the new unit without starting it, pass `--training-config
/data/imago-training/auto-queue.toml`; add `--start-training-service` only
when it is safe to reserve the GPU. The configuration may still be under the
old training root when the command is run; the script resolves it after the
move. See [training automation](../training/README.md) to create a config.

Browser drafts, theme, gallery density and selected comparisons are stored in
the browser, not on the server. If the origin is unchanged, run
`app/deploy/migrate-browser.js` in the Imago browser console once: it copies
old keys only when the new key is absent, then removes the old keys. If the
hostname, scheme or port changes, use the same script in both origins:

1. On the old origin, run the script and call `imagoBrowserMigration.export()`.
   It downloads `imago-browser-migration.json`; keep it private.
2. On the new origin, run the script and call `imagoBrowserMigration.import()`.
   Choose that file. Existing new values win; import validates the file before
   writing anything.

## External clients and Azure

Update external MCP clients to `imago_generate`, `imago_get_generation`, and
`imago_get_generation_image`. The old names are intentionally not registered.
For Azure, deploy the `imago-monitor` Function and `IMAGO` resource group before
switching the monitor workflow; Azure resource names are not renamed in place.
The GitHub workflow deploys only from `main`, including manual dispatches; `dev`
does not deploy Azure. Keep the old monitor until the new one is verified.

If a migration fails, keep the old and new data separate, inspect the reported
conflict and restore from the independent backup if needed. Do not delete
either copy to bypass a conflict. After resolving it, rerun the same command.
