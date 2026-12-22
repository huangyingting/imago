"""Request bounds shared by job validation, model descriptors and the MCP
proxy. This module imports nothing so the proxy can use it without torch."""

MAX_PROMPT_LENGTH = 32_768
MAX_SAMPLING_STEPS = 100
#: Generation and tiled-redraw seeds are unsigned 64-bit integers.
MAX_SEED = (1 << 64) - 1
#: The longest model ID (a path relative to its model directory) a request
#: may name.
MAX_MODEL_ID_LENGTH = 255
