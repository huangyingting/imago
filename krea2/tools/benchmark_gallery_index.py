"""Measure cold and repeat gallery scans without a GPU or live service."""

import argparse
import json
import tempfile
import time
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from krea2pipe import metadata
from krea2pipe.http_api import ImageCatalog


def elapsed(action):
    started = time.perf_counter()
    action()
    return round(time.perf_counter() - started, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    with tempfile.TemporaryDirectory(prefix="krea2-gallery-benchmark-") as temp:
        root = Path(temp)
        output, state = root / "output", root / "state"
        output.mkdir()
        manifest = {"schema": metadata.SCHEMA, "schema_version": metadata.SCHEMA_VERSION,
                    "prompt": {"positive": "benchmark observatory", "negative": ""}}
        info = PngInfo()
        info.add_itxt(metadata.PNG_KEY, json.dumps(manifest), zip=True)
        for index in range(args.count):
            Image.new("RGB", (32, 32), "navy").save(output / f"{index}.png", pnginfo=info)
        catalog = ImageCatalog(output, state)
        cold = elapsed(catalog.reconcile)
        warm = elapsed(catalog.reconcile)
        hydrated = ImageCatalog(output, state)
        restart = elapsed(hydrated.reconcile)
        search = elapsed(lambda: hydrated.search(query="observatory"))
        print(json.dumps({"images": args.count, "cold_scan_seconds": cold,
                          "warm_scan_seconds": warm, "indexed_restart_seconds": restart,
                          "indexed_search_seconds": search}, indent=2))


if __name__ == "__main__":
    main()
