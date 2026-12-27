# Engineering lessons: reviews, performance and verification

What a long review, refactor and tuning pass (2026-12-25) taught about this
codebase. Measurements live in [performance.md](performance.md); this page
keeps the method and the defect patterns, so the next pass starts from them.

## 1. Verifying that a change keeps the pixels

- **Compare in eager mode.** A compiled render depends on what the process
  compiled before and on how Inductor tuned its kernels (performance.md 2.3,
  2.5), so two builds rendered with compilation on can differ even when the
  code is equivalent. To prove a refactor neutral, render the same job snapshots
  with the old and the new tree in separate processes with
  `TORCHDYNAMO_DISABLE=1` and the service stopped; eager renders are
  bit-identical across processes and job orders.
- **Declare the expected result first.** Before a GPU check, list which renders
  must stay identical and which must change (and why). Put intended pixel
  changes in their own commits (`Pixels change: …`) so a difference can be
  traced to one commit.
- **Never trust a baseline you did not reproduce.** A baseline rendered right
  after a reboot or a compile-cache wipe came from freshly tuned kernels; the
  "regression" it showed was the baseline. Render the baseline twice (with a
  restart between) before comparing against it.
- **Take service-level measurements in a quiet service.** The source queue
  renders between submitted jobs and changes the process's compile history and
  GPU load. Pause it (`POST /v1/source/pause`, then `…/resume`) and wait for the
  running job to finish.
- **A compile experiment that "fixes" nondeterminism may only have fallen back
  to eager.** Search the log for `falling back to eager` before believing an
  identical result; eager is deterministic and slower, so it proves nothing.
- **Fixtures and generated files are part of the change.** After a descriptor
  or bundle change run `tools/export_backend_fixtures.py` (and
  `python -m imago.bundles --write` after `infra/models.yml`); after any Studio
  source change rebuild `backend/imago/web` (CI fails when it differs).

## 2. Finding where two renders diverge

1. **Stage checksums.** Wrap `sampling.sample` (record each denoiser call's
   input and output sums and `accel.compiled_graphs()` before and after) and the
   runtime's `encode_*`/`decode_vae`. The first differing entry names the stage.
2. **Block checksums.** Register forward hooks (`with_kwargs=True`) on the
   compiled block wrappers and record every input, not just the first: one
   block run with identical inputs and a different output isolates the compiled
   kernel.
3. **Separate order from noise.** Render the same job alone in two fresh
   processes. If they differ, the cause is per-process (timed kernel tuning);
   if they agree but a different first job changes the result, the cause is
   process history (dynamic graphs tuned for their first input's sizes).
4. **Ask the compiler.** `TORCH_LOGS=recompiles,dynamic` shows guard failures
   and symbolic sizes; the `torch._inductor.runtime.triton_heuristics` logger at
   DEBUG lists every kernel that still benchmarks several configurations.

## 3. Compilation and determinism

- **Dynamo keys its cache on the code object.** Blocks that share `forward`
  share one cache; `accel.compile_repeated_blocks` and
  `accel.compile_repeated_method` give each call and each block layout its own
  copy. A copied function must keep `__kwdefaults__` as well as `__defaults__`
  (`accel._function_copy`); dropping them broke every Qwen-Image render.
- **A denoiser call that compiled graphs runs again**, and the re-run must
  start from the state the call started with: Qwen-Image's prefix K/V cache is
  registered with `sampling.step_state` so a compiling call's cache entries do
  not steer its re-run onto the cached path.
- **Graph breaks multiply compiles.** A per-call Python weight cache inside a
  compiled VAE convolution split the decoder at every layer and hit Dynamo's
  recompile limit, after which frames ran eagerly; slicing the weight once at
  load (Krea's still-frame `CausalConv3d`) made it one graph.
- **Guards include the grad mode.** A redraw under `inference_mode` and a render
  under `no_grad` compiled every graph twice; one grad mode for every family
  (`backends.base.model_grad_mode`) avoids it.
- **Inductor's `deterministic` flag does not stick on its own**: Dynamo resets
  it from `torch.use_deterministic_algorithms` around each frame. Process-wide
  deterministic algorithms also slow eager code (SeedVR2 `+7%`); scoped to
  compiled calls they do not.
- **Static per-shape graphs do not suit the DiTs**: the sequence includes the
  prompt's text tokens, so every prompt length is a new shape.

## 4. Defect patterns the reviews kept finding

| Pattern | Example | Fix that held |
|---|---|---|
| Lock-order inversion | the component cache touched residency under its lock while residency measured entries (taking the cache lock) under its own | never call into the other subsystem while holding your lock |
| Read outside the transaction, write later | run records rewritten from a stale snapshot dropped `cancelled` flags | re-read and mutate inside the submitting transaction (`RunStore.submit`) |
| Memory updated before disk | the template store changed its dict, then failed to save | build the new state, write it, then swap it in |
| One bad input stops everything | a malformed `# imago-profile` line crashed the service; one oversized image broke every gallery listing | skip and report the one file; keep serving the rest |
| State prepared before it is configured | Krea's prepared text context was built before its gated adapters opened, so their text-side weights never applied | prepare per configuration and key caches on it |
| Settings recorded instead of what ran | manifests recorded the configured SeedVR2 dtype rather than the resolved one | record from the resolved object the stage used |
| Unbounded or mis-sized caches | byte bounds counted dataclass values as 0 bytes | measure recursively; give every GPU cache a byte bound |
| Same rule in several places | step, batch and LoRA limits enforced only on the HTTP path | one validation every path goes through |
| Work under a lock | image decoding and record building under the gallery lock | read files outside the lock, apply results under it |
| Compatibility branches nobody reaches | aliases, old-format readers, video branches of an image-only VAE | delete them; each store accepts only its current version |

## 5. Performance: where the time went

- **Keep finishing tensors on the device.** Stages that returned CPU tensors
  made tonal balance run on the CPU (`6.4 s` vs `0.19 s` at 4096²); stages now
  hand device tensors along and copy to the CPU once.
- **Lay tiles out evenly.** Stepping tiles by `tile − overlap` plus one tile
  flush with the edge redrew most of a tile twice; the fewest tiles that cover a
  side, spread evenly, halved Krea's 4K redraw (performance.md 5.4).
- **Profile before optimizing host code.** A warm Krea render is GPU-bound: the
  CPU waits on a full command buffer for most of sampling, and thousands of
  `.item()` calls on CPU tensors cost milliseconds. Further speed has to come
  from kernels, not from Python.
- **Measure memory claims.** A review estimated several GiB per Qwen-Image
  reference image; measured, references raised no peak because the decode sets
  it.
- **Keep the compile cache.** Wiping it after every unclean stop forced cold
  compiles and changed renders; the installer now wipes it only when the GPU
  architecture changes.

## 6. Working practices for large passes

- **Review, then batch the fixes, then verify once.** Read-only reviews per area
  (runtimes, planning and requests, orchestration and stores, Studio,
  finishing, media and queue, deploy and CI) find most issues; fix them in one
  batch per area and run the suites and GPU checks once for the batch.
- **Split parallel work by file ownership.** Implementation work that runs in
  parallel (separate worktrees) owns disjoint files; anything that needs
  another area's file goes on a written leftovers list for the next batch
  instead of a cross-area edit.
- **Rebase before every push.** Other machines push to `dev` throughout the day:
  fetch, rebase, rebuild `backend/imago/web` when Studio sources changed (drop a
  stale rebuild commit rather than resolving built-asset conflicts), rerun the
  suites, then push.
- **Commit identity.** Set the repository's `user.email` before committing on a
  VM; git's default identity embeds the machine's host name.
- **Keep intermediate work out of `/tmp`.** Reports, scripts and render
  comparisons belong in a persistent working directory; VM reboots clear `/tmp`
  and `/run` (including systemd drop-ins).
- **Stop open-ended passes when returns diminish.** When a review round finds
  only cleanups worth a few dozen lines and the hot path is GPU-bound, switch to
  targeted work.
