# AGENTS.md — Imago Engineering Guide

## 1. Repository & Git Workflow
- Repo: `huangyingting/imago`, active branch: `dev`.
- **Always commit and push completed work** to `origin/dev`.
- Include the `Co-authored-by` git trailer when committing.
- This repository is public. Never commit host names, SSH details, keys, or other access information.
- Layout:
  - `app/backend/imago/` — Python inference engine, HTTP API (`:8787`), MCP server (`:8790/mcp`), and built Studio assets (`app/backend/imago/web/`).
  - `app/frontend/` — React 19 + TypeScript + Vite Studio UI (`npm run build` from `app/` outputs into `app/backend/imago/web/`).
  - `app/docs/performance.md` — Verified H100 inference tuning guide and empirically rejected anti-patterns.
  - `infra/` — Provisioning scripts and canonical asset manifest (`infra/models.yml`).

### Images in issues and PRs
- Attach them with `gh issue|pr create|edit|comment --body-file BODY.md --attach FILE`. Repeat `--attach` for each file, up to 50 per command.
- Local image references in the body file (relative to its directory) are rewritten to `https://github.com/user-attachments/assets/...` URLs.
- This needs gh 2.10x or newer. The Ubuntu apt package (2.45) has no `--attach`.
- Do not host images on a repo branch.
- The GitHub MCP server cannot upload attachments; its file tools are text-only.
- Put scripts and JSON in `<details>` code blocks, because `--attach` accepts only images and videos.

## 2. Build & Test Commands
Always run commands from `app/` (not `app/frontend/`):
- Backend CPU-safe suite:
  `cd app && .venv/bin/python -m pytest -q --ignore=tests/test_gpu.py`
- Fast targeted checks (contracts, naming, CJK fonts):
  `cd app && .venv/bin/python -m pytest -q tests/test_backend_contracts.py tests/test_naming.py tests/test_frontend_fonts.py`
- Frontend Vitest + TypeScript + Vite production build:
  `cd app && npm test && npm run build`
- Infra manifest contract:
  `cd app && .venv/bin/python -m pytest -q ../infra/tests/test_raid_contract.py`
- Note: `tests/test_naming.py` forbids legacy terms (`usdu`, `negpip`, `comfy` in symbol names, etc.) in `app/backend/` and `app/docs/`.

## 3. Installing on a Node
- Systemd unit: `imago.service`, running from `/data/imago/runtime/current`. A/B releases live under `/data/imago/runtime/releases/`.
- **Critical**: `git pull` followed by `systemctl restart` does NOT update the active release. Always install from `app/`:
  `cd <repo>/app && sudo deploy/install-imago-service.sh`
- Verify readiness: `curl -s http://127.0.0.1:8787/v1/status` must show `"ready":true`.

## 4. Stored Data & Schema Changes
- **No compatibility code.** Do not add readers for older stored formats, back-fills for missing fields, aliases, tombstones, or migrations.
- Each store accepts only its current schema version:

  | Store | Version |
  |---|---|
  | Job requests | 16 |
  | Job DB | 2 |
  | Generation manifests | 16 |
  | Comparison runs | 2 |
  | Source index | 8 |
  | Recipes | 1 |

- **When a stored format changes, reset the job queues** on each node, one node at a time:
  1. Stop imago.
  2. Export the queued and running jobs.
  3. Retire the job databases and idle-generation state. This drops completed jobs and comparison runs.
  4. Install the new release.
  5. Resubmit the exported jobs through `POST /v1/jobs`, so the current config and schema apply.
- **Never reset the source index** (`.imago-source-queue.sqlite3`). It records which prompt-file lines have rendered; dropping it re-renders every prompt file.
