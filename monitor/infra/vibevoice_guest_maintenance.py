"""One-time fleet maintenance: inspect or remove the VibeVoice plugin and model directory."""

import json
import os
import shutil
import socket
from pathlib import Path

TARGETS = (
    Path("/data/ComfyUI/custom_nodes/VibeVoice-ComfyUI"),
    Path("/data/ComfyUI/models/vibevoice"),
)


def describe(path):
    if path.is_symlink():
        return {"path": str(path), "type": "symlink", "target": os.readlink(path)}
    if not path.exists():
        return {"path": str(path), "type": "absent"}
    if not path.is_dir():
        return {"path": str(path), "type": "unexpected"}
    children = []
    for child in sorted(path.iterdir())[:30]:
        children.append(
            {
                "name": child.name,
                "type": "symlink"
                if child.is_symlink()
                else "directory"
                if child.is_dir()
                else "file",
                **({"target": os.readlink(child)} if child.is_symlink() else {}),
            }
        )
    return {"path": str(path), "type": "directory", "children": children}


def remove_directory(path):
    if path.is_symlink() or path.parent.resolve() != path.parent:
        raise ValueError(f"refusing symlink target or parent: {path}")
    if not path.exists():
        return "absent"
    if not path.is_dir() or os.path.ismount(path):
        raise ValueError(f"refusing non-directory or mount: {path}")
    for root, dirs, _files in os.walk(path, followlinks=False):
        for name in dirs:
            child = Path(root) / name
            if not child.is_symlink() and os.path.ismount(child):
                raise ValueError(f"refusing nested mount: {child}")
    shutil.rmtree(path)
    if path.exists() or path.is_symlink():
        raise RuntimeError(f"deletion not verified: {path}")
    return "removed"


def main():
    expected = os.environ["VIBEVOICE_EXPECTED_HOST"]
    mode = os.environ["VIBEVOICE_MODE"]
    host = socket.gethostname()
    if host.casefold() != expected.casefold() or mode not in ("inspect", "remove"):
        raise ValueError("invalid host or mode")
    before = [describe(p) for p in TARGETS]
    result = {"host": host, "mode": mode, "before": before}
    if mode == "inspect":
        caches = []
        for root in (
            Path("/home/azureuser/.cache/huggingface/hub"),
            Path("/root/.cache/huggingface/hub"),
        ):
            if root.is_dir():
                caches.extend(
                    str(p) for p in root.iterdir() if "vibevoice" in p.name.lower()
                )
        result["matching_hf_cache"] = sorted(caches)
    else:
        result["actions"] = {str(p): remove_directory(p) for p in TARGETS}
        result["after"] = [describe(p) for p in TARGETS]
    print("VIBEVOICE_RESULT " + json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
