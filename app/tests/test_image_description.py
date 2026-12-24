from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from imago import image_description, workflow, workflow_config


def _png(size: tuple[int, int] = (24, 16)) -> bytes:
    output = BytesIO()
    Image.new("RGB", size, (32, 64, 96)).save(output, format="PNG")
    return output.getvalue()


def test_describe_image_uses_qwen_as_a_prompt_writer(monkeypatch):
    calls = []

    class Pipeline:
        components = {"text_encoder": SimpleNamespace(assets=(Path("text_encoders/qwen3vl_4b_bf16.safetensors"),))}

        def analyze_images(self, images, prompt, **kwargs):
            calls.append((images, prompt, kwargs))
            return "A cobalt ceramic vessel on a weathered oak table."

    monkeypatch.setattr(
        workflow,
        "_conditioning_pipeline",
        lambda _cfg, _plan=None: Pipeline(),
    )
    # The description names the encoder that wrote it, whichever model's.
    result = workflow.describe_image(workflow_config.WorkflowConfig(), _png(), "image/png")

    assert result.as_json() == {
        "description": "A cobalt ceramic vessel on a weathered oak table.",
        "image": {"width": 24, "height": 16},
        "model": "qwen3vl_4b_bf16.safetensors",
    }
    images, prompt, kwargs = calls[0]
    assert tuple(images[0].shape) == (1, 16, 24, 3)
    assert prompt == image_description.INSTRUCTION
    assert kwargs == {
        "grounding_px": image_description.GROUNDING_PX,
        "max_new_tokens": image_description.MAX_NEW_TOKENS,
        "temperature": 0.0,
        "system_prompt": image_description.SYSTEM_PROMPT,
    }


@pytest.mark.parametrize(
    ("data", "content_type", "message"),
    [
        (b"", "image/png", "must not be empty"),
        (b"not an image", "image/png", "corrupt or unsupported"),
        (_png(), "image/jpeg", "do not match"),
        (_png(), "image/gif", "PNG, JPEG, or WebP"),
    ],
)
def test_describe_image_rejects_invalid_uploads(
    data,
    content_type,
    message,
):
    with pytest.raises(
        image_description.InvalidImageDescription,
        match=message,
    ):
        workflow.describe_image(workflow_config.WorkflowConfig(), data, content_type)


def test_describe_image_rejects_excessive_pixel_count(monkeypatch):
    monkeypatch.setattr(image_description, "MAX_IMAGE_PIXELS", 100)

    with pytest.raises(
        image_description.InvalidImageDescription,
        match="at most 100 pixels",
    ):
        workflow.describe_image(
            workflow_config.WorkflowConfig(),
            _png((11, 10)),
            "image/png",
        )


def test_qwen_descriptions_are_serialized(monkeypatch):
    state_lock = threading.Lock()
    active = 0
    most_active = 0

    class Pipeline:
        components = {"text_encoder": SimpleNamespace(assets=(Path("qwen3vl.safetensors"),))}

        def analyze_images(self, *_args, **_kwargs):
            nonlocal active, most_active
            with state_lock:
                active += 1
                most_active = max(most_active, active)
            time.sleep(0.03)
            with state_lock:
                active -= 1
            return "A reusable prompt."

    pipeline = Pipeline()
    monkeypatch.setattr(
        workflow,
        "_conditioning_pipeline",
        lambda _cfg: pipeline,
    )
    cfg = workflow_config.WorkflowConfig()

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda _index: workflow.describe_image(
                    cfg,
                    _png(),
                    "image/png",
                ),
                range(2),
            )
        )

    assert [result.description for result in results] == [
        "A reusable prompt.",
        "A reusable prompt.",
    ]
    assert most_active == 1


def test_interactive_description_runs_before_waiting_background_work():
    coordinator = workflow._InferenceCoordinator()
    interactive_acquired = threading.Event()
    release_interactive = threading.Event()
    background_acquired = threading.Event()
    order = []

    def interactive():
        with coordinator.acquire(interactive=True):
            order.append("interactive")
            interactive_acquired.set()
            assert release_interactive.wait(2)

    def background():
        with coordinator.acquire():
            order.append("background")
            background_acquired.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        with coordinator.acquire():
            interactive_future = executor.submit(interactive)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                with coordinator._condition:
                    if coordinator._interactive_waiters == 1:
                        break
                time.sleep(0.001)
            else:
                raise AssertionError("interactive request did not start waiting")
            background_future = executor.submit(background)

        assert interactive_acquired.wait(2)
        assert not background_acquired.is_set()
        release_interactive.set()
        interactive_future.result(timeout=2)
        background_future.result(timeout=2)

    assert order == ["interactive", "background"]


def test_descriptions_use_the_active_model_when_it_is_vision_language(monkeypatch):
    """A resident vision-language encoder serves descriptions; other active
    models leave them to the provider (the model declaring expansion)."""
    from imago.backends import registry

    qwen_runtime, krea_runtime = object(), object()
    backends = {
        "qwen_image": SimpleNamespace(runtimes=SimpleNamespace(current=lambda: qwen_runtime)),
        "krea2": SimpleNamespace(runtimes=SimpleNamespace(current=lambda: krea_runtime)),
    }
    monkeypatch.setattr(workflow, "get_backend", lambda backend_id: backends[backend_id])
    assert registry.vision_language_descriptor().backend_id == "krea2"
    for active, expected in (("qwen_image", qwen_runtime), ("z_image", krea_runtime), (None, krea_runtime)):
        monkeypatch.setattr(workflow.RESIDENCY, "status", lambda active=active: {"active_backend": active})
        assert workflow._conditioning_pipeline(workflow_config.WorkflowConfig()) is expected
