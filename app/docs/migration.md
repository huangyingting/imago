# Krea2Pipe to Imago migration

The runtime does not accept legacy package, service, state, browser, or metadata
names. Run this one-time migration before installing the Imago release.

```bash
cd app
sudo .venv/bin/python deploy/migrate-imago.py --dry-run
sudo .venv/bin/python deploy/migrate-imago.py
sudo deploy/install-imago-service.sh
```

The migration stops and disables `krea2pipe.service` before moving data, then
removes its systemd unit and `/usr/local/libexec/krea2pipe-service` after a
successful migration. It renames `/data/krea2` to `/data/imago`, updates the
active release symlink and configuration, checkpoints and renames SQLite state,
rewrites prompt profile directives, renames LoRA sidecars, and updates embedded
generation metadata without changing image pixels. It refuses conflicting
source and target paths. The ComfyUI model root is unchanged. Training data
moves separately from `/data/krea2-training` to `/data/imago-training` when
present. If data was already migrated, rerun the script to remove the old
service; add `--skip-images` to skip the already-migrated image scan. Use
`--skip-service` to leave service management untouched.

Browser drafts, theme, gallery density, and selected comparisons are stored in
browser storage, so the server cannot migrate them. Once, on the Imago origin,
run `app/deploy/migrate-browser.js` in the browser console. It copies old keys
only when the new key is absent, then removes the old keys.

Update external MCP clients to `imago_generate`, `imago_get_generation`, and
`imago_get_generation_image`. The old names are intentionally not registered.
For Azure, deploy the `imago-monitor` Function and `IMAGO` resource group before
switching the monitor workflow; Azure resource names are not renamed in place.
