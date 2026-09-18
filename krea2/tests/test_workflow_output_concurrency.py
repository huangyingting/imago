from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, Lock

import torch
from PIL import Image

from krea2pipe import image_output, workflow


def test_cpu_saves_serialize_without_blocking_the_next_inference(monkeypatch, tmp_path):
    encoding = Event()
    release = Event()
    second_save_waiting = Event()
    second_inference = Event()

    class ObservedLock:
        def __init__(self):
            self.lock = Lock()

        def __enter__(self):
            if encoding.is_set():
                second_save_waiting.set()
            self.lock.acquire()

        def __exit__(self, *args):
            self.lock.release()

    monkeypatch.setattr(workflow, "_OUTPUT_LOCK", ObservedLock())
    monkeypatch.setattr(workflow, "preflight", lambda cfg: None)

    def infer(cfg, progress, *, inputs):
        if cfg.prompt == "second":
            second_inference.set()
        image = torch.full((1, 2, 2, 3), float(cfg.prompt == "second"))
        result = workflow.WorkflowResult(image, image, cfg.prompt, 2, 2)
        return workflow._WorkflowOutput(
            result,
            cfg,
            workflow.resolve_execution_plan(cfg),
            {},
            None,
            cfg.prompt,
        )

    monkeypatch.setattr(workflow, "_run_workflow", infer)
    original_convert = image_output.tensor_to_pil

    def convert(image, index=0):
        if not encoding.is_set():
            encoding.set()
            assert release.wait(10)
        return original_convert(image, index)

    monkeypatch.setattr(image_output, "tensor_to_pil", convert)
    cfg = workflow.WorkflowConfig(
        prompt="first", width=2, height=2, device="cpu",
        output_dir=str(tmp_path), filename="same", subdir="", extension="png",
        save=True, save_intermediates=False,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(workflow.run_workflow, cfg)
        try:
            assert encoding.wait(10)
            second = pool.submit(workflow.run_workflow, replace(cfg, prompt="second"))
            assert second_inference.wait(10)
            assert second_save_waiting.wait(10)
        finally:
            release.set()
        first_result, second_result = first.result(), second.result()

    assert first_result.paths != second_result.paths
    with Image.open(first_result.paths[0]) as image:
        assert image.getpixel((0, 0)) == (0, 0, 0)
    with Image.open(second_result.paths[0]) as image:
        assert image.getpixel((0, 0)) == (255, 255, 255)
