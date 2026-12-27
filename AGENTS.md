# AGENTS.md — Imago Engineering Guide

## 1. Repository
- `huangyingting/imago`, branch `dev`. Commit and push completed work to `origin/dev`, with a `Co-authored-by` trailer.
- The repository is public. Never commit host names, SSH details, keys, or other access information.
- Layout (all under `app/` except `infra/` and `monitor/`):
  - `backend/imago/` — inference engine, transport-agnostic `ControlPlane` (`services/`), Starlette + Uvicorn ASGI HTTP API (`api/`, `http_api.py`, `:8787`, OpenAPI 3.1 `openapi.json`), MCP server (`:8790/mcp`), and the built Studio (`backend/imago/web/`)
  - `frontend/` — Studio UI (React 19, TypeScript, Vite, TanStack Query + SSE cache bridge, Zustand `workspaceStore`, feature slices under `src/features/`, shared primitives in `src/components/ui/` and `src/styles/primitives/`). `npm run build` writes into `backend/imago/web/`.
  - `tests/` (categorized under `api/`, `backends/`, `contracts/`, `imaging/`, `runtime/`, `workflows/`, plus `test_gpu.py`), `deploy/`, `tools/`
  - `training/` — LoKR training automation for model families whose descriptor declares a training profile
  - `docs/` — categorized engineering documentation (`architecture/`, `engineering/`, `models/`, `evaluations/`, `reference/`, `proposals/`):
    - `docs/engineering/design-system.md` — Studio UI design system: 8-layer Tailwind CSS v4 cascade, Studio-as-template unification, typography scale, shared UI primitives, motion rules, and CI guardrails
    - `docs/engineering/performance.md` — verified H100 tuning, plus anti-patterns that were tested and rejected
    - `docs/engineering/engineering-lessons.md` — how to verify that a change keeps the pixels, find where renders diverge, and the defect patterns and practices from past review passes; read it before a large review or refactor
  - `infra/` (repo root) — provisioning and the asset manifest `infra/models.yml`
  - `monitor/` (repo root) — the Azure Function monitor and VM recovery
- Per-model defaults (steps, sampler, scheduler) are server presets. The UI reads them from `/v1/defaults` and never hardcodes them.

### API & Frontend contract
HTTP routes live under `backend/imago/api/routes/` with Pydantic v2 wire schemas in `backend/imago/api/schemas.py` and shared domain logic in `backend/imago/services/` (`ControlPlane`). HTTP routes delegate to `ControlPlane` rather than embedding business logic in handlers, and the MCP server (`:8790/mcp`) calls the same local HTTP API. After changing API routes or schemas, regenerate the contract files in order (tests fail while either is stale):
1. `backend/imago/openapi.json`: `cd app && .venv/bin/python tools/export_openapi.py` (`--check` to verify).
2. `frontend/src/types/api.generated.ts`: `cd app && npm run api:types` (`npm run api:types:check` to verify).

### Model contract
A model family is one backend. Everything specific to it lives in its contract module plus its runtime module or package under `backend/imago/backends/`, with weight code in `backend/imago/models/`:
- `<id>_contract.py`: the `BackendDescriptor`. It declares tasks, features, capability contracts, presets (sampling defaults, workflows as `WorkflowOption`s, `size_presets`, `refine_defaults`), the checkpoint signature, VAE prefixes, edit-mode prompts, translations of the labels and hints it publishes, the operator settings only its runtime reads (`settings`: `ModelSetting`s that become config fields, `--options` and TOML keys; read with `cfg.setting(name)`), the render compiler, and the runtime class. The Studio keeps no text of its own for a model.
- The runtime module or package: the `ModelBackend` that loads weights, renders, and redraws. The backend subclasses `ComponentBackend` and declares `model_config` and its runtime class. The runtime subclasses `BackendRuntime` (`backends/component_backend.py`; built with its backend's descriptor) and declares each model part as a `Component` with a loader. Redraws use the shared `refine_frame`; a family overrides only `refine_sampler` or `refine_decode_args` when it samples or decodes a frame its own way. The shared code handles residency, eviction, host-memory parking, prefetch, GPU reservations, redraw tiling, bundle checks and metadata. Build `model_config` from `runtime_settings` and `bundle_assets` (`backends/configuration.py`); load a DiT with `parse_quantized_checkpoint`, `loaders.load_quantized_into` and `loaders.finalize_dit_quantization`, which also take FP8 and INT8 checkpoints; strip checkpoint key prefixes with `quantization.strip_checkpoint_prefix`; attach unmerged LoRA updates with `quantization.attach_low_rank_adapter` (or `lora.apply_lora`). Optional hooks (`validate_assets`, `validate_lora`, `edit_canvas_dimensions`, `validate_plan_assets`, `generation_metadata`, `render_multipass`; the protocols in `backends/base.py`) are implemented only when the descriptor declares what they serve.

To add a model, write the contract (including the descriptor's `translations` for every label and hint it publishes) and the runtime, list the descriptor in `backends/descriptors.py`, and declare its bundle in `infra/models.yml`. Planning, jobs, validation, Studio workflows, comparisons and the UI read the descriptor; never name a model family in them, so adding a family needs no Studio change. Then regenerate the two generated files, in this order (tests fail while either is stale):
1. `backend/imago/model_bundles.json`, the packaged bundle catalog: `cd app && .venv/bin/python -m imago.bundles --write` after any change to `infra/models.yml`.
2. `frontend/tests/fixtures/model-backends.json`: `cd app && .venv/bin/python tools/export_backend_fixtures.py` after a descriptor or bundle change. It exports every declared bundle's model plus one local finetune per backend.

Install a declared bundle's pinned components on a machine with `cd app && .venv/bin/python tools/install_bundle.py --bundle <id>`.

## 2. Build & Test
Run these from the repo root:

| What | Command |
|---|---|
| Backend, CPU-safe | `cd app && .venv/bin/python -m pytest -q --ignore=tests/test_gpu.py` |
| Fast checks (contracts, naming, fonts) | `cd app && .venv/bin/python -m pytest -q tests/contracts/test_backend_contracts.py tests/contracts/test_naming.py tests/contracts/test_frontend_fonts.py` |
| API contract sync (OpenAPI + TS) | `cd app && .venv/bin/python tools/export_openapi.py --check && npm run api:types:check` |
| Frontend tests and build | `cd app && npm test && npm run build` |
| Infra contracts (worker provisioning, models manifest, Caddy) | `cd app && .venv/bin/python -m pytest -q ../infra/tests` |

`tests/contracts/test_naming.py` checks the backend, tests, docs, deploy, tools and README. It rejects `comfyui`, `usdu`, `negpip` and other legacy terms anywhere in text, comments included, and `comfy` in Python symbol names.

## 3. Installing on a Node
- `git pull` plus a restart does not update the running release.
- Install from the repo: `cd app && sudo deploy/install-imago-service.sh`. This creates an A/B release under `/data/imago/runtime/releases/`, switches `/data/imago/runtime/current`, and restarts `imago.service`.
- Check readiness: `curl -s http://127.0.0.1:8787/v1/status` must report `"ready":true`.

## 4. Stored Data
- **No compatibility code.** Do not add readers for old formats, back-fills, aliases, tombstones, or migrations.
- Each store accepts only its current version. The versions are the `*_SCHEMA_VERSION` / `*_STORE_VERSION` constants in `jobs.py`, `metadata.py`, `comparisons.py`, `batch.py`, `recipes.py`, `workflow_templates.py`, `workflow_runs.py`, `edit_sessions.py`, `render_loops.py`, `access_tokens.py` and `bundles.py`.
- `imago --config FILE --check-stores` checks, without writing, that a release can open every store in `state-dir`. The installer runs it from the staged release before draining the service and stops if a store has another version.
- **When a stored format changes, reset the job queues** on every node (nodes are independent, so in parallel):
  1. Stop imago.
  2. Export the queued and running jobs.
  3. Move the job databases and idle-generation state aside. This drops completed jobs and comparison runs.
  4. Install the new release.
  5. Resubmit the exported jobs with `POST /v1/jobs`.
- **Never reset the source index** (`.imago-source-queue.sqlite3`). It records which prompt-file lines have rendered; dropping it re-renders every prompt file.

## 5. Images in Issues and PRs
- Use `gh issue|pr create|edit|comment --body-file BODY.md --attach FILE …`, which needs gh 2.99 or newer.
- Local image paths in the body file become `user-attachments` URLs.
- Do not host images on a repo branch. GitHub MCP cannot upload attachments.
- `--attach` takes only images and videos, so put scripts and data in `<details>` code blocks.
