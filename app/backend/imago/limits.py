"""Request bounds shared by job validation, model descriptors and the MCP
proxy. This module imports only the standard library so the proxy can use it
without torch."""

import re

MAX_PROMPT_LENGTH = 32_768
#: The enhancement preset that returns the base render unchanged.
BASE_ONLY_PRESET = "base-only"
#: The thumbnail sides the Studio asks for (gallery tiles and the preview),
#: which the service encodes in the background as soon as an image appears.
THUMBNAIL_SIDES = (256, 512, 1024)
#: The longest side ``GET /v1/images/{id}/thumbnail`` renders.
MAX_THUMBNAIL_SIDE = THUMBNAIL_SIDES[-1]
#: Sampling steps of a base render, a refine pass or negative guidance.
MAX_SAMPLING_STEPS = 100
#: Images one render may produce together from one prompt (seeds seed ..
#: seed + n - 1).
MAX_BATCH_SIZE = 8
#: Jobs one ``POST /v1/jobs/batch`` request may enqueue at once.
MAX_BATCH_JOBS = 100
#: LoRAs one render, or its refine pass, may apply, and the largest absolute
#: strength of each.
MAX_LORAS = 16
MAX_LORA_STRENGTH = 10.0
#: Generation and tiled-redraw seeds are unsigned 64-bit integers.
MAX_SEED = (1 << 64) - 1
#: The longest model ID (a path relative to its model directory) a request
#: may name.
MAX_MODEL_ID_LENGTH = 255
#: How many ``/``-separated parts a model ID may have: a family directory and
#: a file. LoRA IDs may add a subdirectory within their collection; decode
#: VAEs are bare file names.
MAX_MODEL_ID_PARTS = 2
MAX_LORA_ID_PARTS = 3
MAX_DECODE_VAE_ID_PARTS = 1
#: The largest unsigned 32-bit seed, the range SeedVR2 and DLSS 5 seeds take.
MAX_SEED_32 = (1 << 32) - 1
#: Size reference images are prepared at when a request names none.
DEFAULT_REFERENCE_RESOLUTION = 1024
#: Reference sizes the Studio offers, besides 0 for the source's own size.
REFERENCE_RESOLUTION_CHOICES = (DEFAULT_REFERENCE_RESOLUTION, 2048)
#: The canvas Chat Edit turns render at, and the sizes it offers.
DEFAULT_EDIT_RESOLUTION = 1536
MIN_EDIT_RESOLUTION = 512
MAX_EDIT_RESOLUTION = 2048
EDIT_RESOLUTION_CHOICES = (1024, 1280, DEFAULT_EDIT_RESOLUTION, MAX_EDIT_RESOLUTION)
#: The CFG negative guidance runs at; it replaces classifier-free guidance.
NEGATIVE_GUIDANCE_CFG = 1.0
#: Prompt text the Studio queues from one multiline paste, one job per line.
MAX_MULTILINE_PROMPT_BYTES = 2 * 1024 * 1024
#: Job, image and reference IDs: 32 lowercase hex digits.
ID_PATTERN = r"^[0-9a-f]{32}$"
ID_RE = re.compile(ID_PATTERN)
