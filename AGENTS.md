# AGENTS.md — Imago Engineering Guide

## 1. Repository
- `huangyingting/imago`, branch `dev`. Fetch and rebase on `origin/dev`, commit with a `Co-authored-by` trailer, and push completed work.
- The repository is public. Never commit host names, SSH details, keys, or secrets (and ensure git `user.email` does not embed a machine hostname).
- Layout (under `app/` except `infra/` and `monitor/`):
  - `backend/imago/` — inference engine, `ControlPlane` (`services/`), Starlette + Uvicorn ASGI HTTP API (`api/`, `http_api.py`, `:8787`, `openapi.json`), MCP server (`:8790/mcp`), and committed Studio build (`backend/imago/web/`)
  - `frontend/` — Studio UI (React 19, TypeScript, Vite, Tailwind CSS v4, TanStack Query + SSE, Zustand). `npm run build` writes `backend/imago/web/`.
  - `tests/`, `training/`, `deploy/`, `tools/`, `docs/` (index in `app/docs/README.md`)
  - `infra/` (repo root) — provisioning and asset manifest `infra/models.yml`
  - `monitor/` (repo root) — Azure Function monitor and VM recovery

### API & Frontend contract
- HTTP routes (`backend/imago/api/routes/`) and Pydantic v2 schemas (`api/schemas.py`) delegate business logic to `ControlPlane` (`services/`); MCP (`:8790/mcp`) calls the local HTTP API.
- Per-model defaults (steps, sampler, scheduler) are server presets read from `/v1/defaults`; never hardcode them in the UI.
- After changing API routes or schemas, regenerate in order (tests fail while either is stale):
  1. `backend/imago/openapi.json`: `cd app && .venv/bin/python tools/export_openapi.py` (`--check` to verify)
  2. `frontend/src/types/api.generated.ts`: `cd app && npm run api:types` (`npm run api:types:check` to verify)

### UI standard
- Read `app/docs/engineering/design-system.md` before changing the Studio UI. Compose views from shared primitives (`src/components/ui/`, `src/styles/primitives/`) and token-locked Tailwind/CSS layers rather than bespoke controls or feature CSS — enforced by `frontend/tests/contracts/architecture.test.ts` and `theme-styles.test.ts`.
- Commit the rebuilt `backend/imago/web/` (`cd app && npm run build`) with any frontend change (CI fails if it diverges from source).
- After adding or changing Chinese UI or catalog text, rebuild both CJK font subsets (`tools/build_cjk_subset.py --weight 400` and `--weight 600`) so `tests/contracts/test_frontend_fonts.py` passes.

### Model & Backend contract
- One model family is one backend: descriptor `<id>_contract.py` + runtime under `backend/imago/backends/`, weights under `backend/imago/models/`. See `backends/base.py`, `backends/component_backend.py`, and an existing backend for protocols and shared helpers.
- Shared backend, planning, jobs, workflows, and Studio read the descriptor — never name a model family or hardcode model-specific text outside its backend.
- To add or change a model bundle, list its descriptor in `backends/descriptors.py` and its assets in `infra/models.yml`, then regenerate in order (tests fail while either is stale):
  1. `backend/imago/model_bundles.json`: `cd app && .venv/bin/python -m imago.bundles --write`
  2. `frontend/tests/fixtures/model-backends.json`: `cd app && .venv/bin/python tools/export_backend_fixtures.py`
  Install pinned bundle assets on a machine with `cd app && .venv/bin/python tools/install_bundle.py --bundle <id>`.
- Before modifying inference, sampling, quantization, or `torch.compile` paths (or starting a large refactor), read `app/docs/engineering/engineering-lessons.md` and `app/docs/engineering/performance.md`. Verify pixel neutrality in eager mode (`TORCHDYNAMO_DISABLE=1`, service stopped) and isolate intentional pixel changes in their own `Pixels change: …` commit.

## 2. Build & Test
Run from the repo root:

| What | Command |
|---|---|
| Backend, CPU-safe | `cd app && .venv/bin/python -m pytest -q --ignore=tests/test_gpu.py` |
| Fast checks (contracts, naming, fonts, imports) | `cd app && .venv/bin/python -m pytest -q tests/contracts/test_backend_contracts.py tests/contracts/test_naming.py tests/contracts/test_frontend_fonts.py tests/contracts/test_imports.py` |
| API contract sync (OpenAPI + TS) | `cd app && .venv/bin/python tools/export_openapi.py --check && npm run api:types:check` |
| Frontend tests and build | `cd app && npm test && npm run build` |
| Training tests | `cd app/training && ../.venv/bin/python -m unittest discover -s tests -q` |
| Infra contracts | `cd app && .venv/bin/python -m pytest -q ../infra/tests` |
| Monitor tests (requires `monitor/requirements.txt`) | `cd monitor && python -m unittest discover -s tests -q` |

- `tests/contracts/test_naming.py` rejects `comfyui`, `usdu`, `negpip`, and other legacy terms anywhere in text/comments, and `comfy` in Python symbol names.
- `tests/contracts/test_imports.py` imports every `backend/imago/` module standalone in a fresh interpreter (no order-dependent import cycles or duplicate definitions).

## 3. Installing on a Node
- `git pull` plus a restart does not update the running release.
- Install from the repo: `cd app && sudo deploy/install-imago-service.sh`. This creates an A/B release under `/data/imago/runtime/releases/`, switches `/data/imago/runtime/current`, and restarts `imago.service`.
- Check readiness: `curl -s http://127.0.0.1:8787/v1/status` must report `"ready":true`.

## 4. Stored Data
- **No compatibility code.** Never add readers for old formats, back-fills, aliases, tombstones, or migrations.
- Each store accepts only its current `*_SCHEMA_VERSION` / `*_STORE_VERSION`. Run `imago --config FILE --check-stores` to verify read-only compatibility (the installer runs this before draining and aborts on mismatch).
- **When a stored format changes, reset the job queues** on every node (nodes are independent, so in parallel): stop `imago`, export queued/running jobs, move job DBs and idle-generation state aside, install the new release, and resubmit via `POST /v1/jobs`.
- **Never reset the source index** (`.imago-source-queue.sqlite3`). It tracks which prompt-file lines have rendered; dropping it re-renders every prompt file.

## 5. Images in Issues and PRs
- Use `gh issue|pr create|edit|comment --body-file BODY.md --attach FILE …` (requires `gh` 2.99+; local paths become `user-attachments` URLs).
- Never host images on a repo branch; put scripts/data in `<details>` code blocks.
