# Image storage

Studio images live in one place: the blob store behind the `BlobStore`
interface (`backend/imago/storage/`). Its objects and their paths are the single
source of truth. No database row describes an image; the gallery's index is
rebuilt from storage whenever it is lost, and everything the service writes,
reads, moves or deletes goes through the interface.

## Providers

| Provider | Root | Change notifications |
| --- | --- | --- |
| `disk` (default) | `media-dir` (`/data/imago/media` on a node) | `watchfiles` (Linux inotify) on the root, plus a periodic full listing |
| `azure-blob` | one container | periodic listing diff; the account's change feed can replace it later without changing callers |

The provider is chosen with `[storage]` in `imago.toml`. Moving from `disk` to
`azure-blob` copies the tree as it is: keys are identical across providers.

## Layout

Images live in areas. Every user has a workspace area (none is shared), and
the system area holds what an administrator runs for the node. On disk the
store's root is media-dir.

```text
media-dir/
  workspaces/<workspace>/
    create/<yyyy-mm>/...            Create (Studio and API jobs)     origin "create"
    workflows/<run>/...             workflow runs                    origin "workflow"
    edits/<session>/...             chat edits                       origin "edit"
    redraw/...                      saved region redraws             origin "redraw"
    compare/<run>/<case>/...        comparisons (not in the gallery) origin "compare"
    batch/<batch>/...               a user's prompt-file batches     origin "batch"
    inputs/...                      uploaded inputs (not catalogued)
    .thumbnails/<id[:2]>/<id>-<revision>-<side>.webp
    .favorites/<id>                 zero-byte marker
    .trash/<deleted-ns>-<id>/<path in the area>
  system/
    prompts/...                     the node's prompt files (text, not catalogued)
    source/<host>/...               images rendered from them        origin "source"
    idle/<yyyy-mm>/...              idle generation                  origin "idle"
    .thumbnails/  .favorites/  .trash/
```

- An installation without sign-in has one workspace, `owner`; its first
  administrator inherits it when sign-in is enabled.
- The node's prompt files and idle generation are system features an
  administrator runs: source mode reads `system/prompts/` (the `sources`
  setting) and writes `system/source/` (`subdir`, `%hostname` by default).
  A workspace's `batch/` is only for the batches its user submits.
- The first directory of an image's path in its area is its origin. The image
  ID is a hash of the area and that path, so it is unique across areas and an
  image moved or renamed by hand becomes a new image.
- A job writes below its workspace area: a client's `output.subdir` is a folder
  of `create/` (`create/<yyyy-mm>` when it names none); workflow runs, chat
  edits, comparisons and region redraws write their own directories.
- The revision of an image is the store's ETag. It keys thumbnails and HTTP
  caching, so an image replaced by hand gets new thumbnails.
- Dot directories hold the service's own data. Listings of images skip them,
  and keys may only use the reserved dot segments `.thumbnails`, `.favorites`
  and `.trash`. Every key segment matches `[A-Za-z0-9][A-Za-z0-9._-]*`.
- Probe and benchmark evidence is not image storage: it sits beside media-dir
  in `evaluations/`.

## Operations

| Operation | Storage action |
| --- | --- |
| Publish a render | encode in memory, `put(key)` (write once), then `put` its 512 px thumbnail |
| List, search, page | the in-memory index |
| Read the original | `open(key)` with byte ranges; Azure may redirect to a short-lived signed URL |
| Thumbnail | `open` the cached `.thumbnails/` object; a missing side is rendered from the original and `put` |
| Favorite / unfavorite | `put` / `delete` `.favorites/<id>` |
| Delete | `rename(key → <area>/.trash/<now>-<id>/<path in the area>)`; its favorite marker stays |
| Restore | `rename` back; refused when the original path is taken again |
| Purge, empty, expiry | `delete` the trash entry, its thumbnails and its favorite marker; entries older than 30 days expire |
| Delete a comparison run | `delete` every key under `jobs/comparisons/<run>/` and their thumbnails |

`rename` is a filesystem rename on disk and a server-side copy plus delete on
Azure.

## The index

The gallery index lives in memory only:

1. At startup it lists every area the catalog shows and reads each image's
   leading bytes (the whole object when they do not suffice) for its size,
   format and embedded generation manifest (the search text).
2. The service's own writes, moves and deletes update it directly.
3. `watch()` events add, replace and drop entries for changes made outside the
   service.
4. A full listing every ten minutes, and the gallery's refresh button, reconcile
   anything the watcher missed (an overflowing inotify queue, a delayed change
   feed).

A file someone deletes by hand leaves the gallery at the next event or listing;
until then a read returns `404 image_not_found` and drops the entry. A file
someone adds below an origin directory appears the same way; a file
that is not a readable PNG, JPEG or WebP is skipped and logged once per
revision. Writes in progress are invisible: the disk store writes a hidden
temporary file and links it into place, and a watched file that cannot be read
yet is retried at the next listing.

Thumbnails whose image is neither indexed nor in the trash, and trash entries
past retention, are removed by the same periodic pass.

## What is not image storage

| Data | Where |
| --- | --- |
| Accounts, sessions, access tokens, invitations | control-plane database (`state/`) |
| Job queues, recipes, workflow templates, source index | `state/` stores |
| Uploaded reference images | `state/identity-references/` (moves to `.references/` in a later change) |
| Region-redraw previews, archive downloads | memory and temporary files |

## Moving an existing node to this layout

An operator step before installing the release that introduces this layout
(nodes are independent, so in parallel), with the service stopped:

- renames `media/jobs/*` into `media/workspaces/owner/`, each first directory
  into its feature's (`comparisons` becomes `compare`, everything else goes below
  `create/`), `media/source/*` into `media/system/source/`, `media/idle/*`
  into `media/system/idle/` and the prompt files (`/data/imago/prompts`) into
  `media/system/prompts/` (renames on one disk: nothing is copied);
- points `sources` in the configuration at `media/system/prompts/` and re-keys
  the source index to it: the index files completions under a hash of the
  `sources` setting, so a plain move would render every prompt again;
- turns `state/favorites.json` into `.favorites/` markers under the new IDs and
  moves the earlier trash entries into their area's `.trash/`;
- on nodes that ran the database catalog, moves images that are only in
  `state/blobs/` (its trash) into `.trash/`, sets aside `state/blobs/` and
  `state/thumbnails/`, and drops the control-plane database's image table
  (schema 2; accounts and tokens are kept);
- moves `media/evaluations/` beside media-dir;
- resets the job queues (AGENTS.md, Stored Data): job records name output
  keys instead of file paths. The source index is kept.
