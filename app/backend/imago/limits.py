"""Request bounds shared by job validation, model descriptors and the MCP
proxy. This module imports nothing so the proxy can use it without torch."""

MAX_PROMPT_LENGTH = 32_768
MAX_SAMPLING_STEPS = 100
