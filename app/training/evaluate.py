#!/usr/bin/env python3
"""Render and score retained OneTrainer checkpoints for one character."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import pipeline
import prepare_dataset


#: Template keys that pin a configuration to the release's schema and profile.
RELEASE_PROFILE_KEYS = ("config-schema", "pipeline-profile", "profile-revision")


class EvaluationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Checkpoint:
    epoch: int
    steps: int
    adapter: Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def retained_checkpoints(config: pipeline.Config, maximum: int) -> list[Checkpoint]:
    found: list[Checkpoint] = []
    for progress, path in pipeline.valid_onetrainer_backups(config):
        adapter = path / "lora" / "lora.safetensors"
        steps, epoch, epoch_step = progress
        if epoch_step != 0:
            continue
        found.append(Checkpoint(epoch=epoch, steps=steps, adapter=adapter))
    found.sort(key=lambda value: (value.steps, value.epoch))
    if not found:
        raise EvaluationError("no complete OneTrainer checkpoint can be evaluated")
    return found[-maximum:]


def link_adapter(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def cleanup_adapters(directory: Path, project: str) -> None:
    if not directory.is_dir():
        return
    for path in directory.glob(f"{project}-epoch*.safetensors"):
        if path.is_file() or path.is_symlink():
            path.unlink()


def release_profile(executable: Path) -> dict[str, Any]:
    """Configuration schema and pipeline profile of the installed release, read
    from the template it generates."""
    with tempfile.TemporaryDirectory() as directory:
        template = Path(directory) / "imago.toml"
        subprocess.run(
            [str(executable), "--generate-config", str(template)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        with template.open("rb") as handle:
            values = tomllib.load(handle)
    return {key: values[key] for key in RELEASE_PROFILE_KEYS}


def evaluation_config(
    destination: Path,
    *,
    release: dict[str, Any],
    model_root: Path,
    media_dir: Path,
    state: Path,
    prompts_file: Path,
    adapter_name: str,
    strength: float,
    seed: int,
    diffusion_model: str,
    text_encoder: str,
    vae: str,
    resolution: tuple[int, int],
) -> None:
    # Sampling settings are left to the diffusion model's own preset; the
    # canvas is the family's training resolution.
    width, height = resolution
    pipeline.atomic_write(
        destination,
        f"""config-schema = {release["config-schema"]}
pipeline-profile = {pipeline.toml_string(release["pipeline-profile"])}
profile-revision = {release["profile-revision"]}
default-recipe-id = "default"
prompt-mode = "source"
sources = [{pipeline.toml_string(prompts_file)}]
reconcile-interval = 0
idle-generation = false
model-root = {pipeline.toml_string(model_root)}
state-dir = {pipeline.toml_string(state)}
media-dir = {pipeline.toml_string(media_dir)}
filename = "%counter"
subdir = ""
extension = "jpg"
quality = 100
save-intermediates = false
save = true
service-mode = false
device = "cuda"
dtype = "bfloat16"
log-level = "INFO"
verbose = false
seed = {seed}
final-cleanup = false
tonal-balance = false

[pipeline-overrides]
text-encoder-model = {pipeline.toml_string(text_encoder)}
vae = {pipeline.toml_string(vae)}
dit-model = {pipeline.toml_string(diffusion_model)}
width = {width}
height = {height}
loras = [{{ name = {pipeline.toml_string(adapter_name)}, strength = {strength} }}]
run-tiled-redraw = false
run-color-match = false
run-seedvr2 = false
run-blend = false
""",
    )


def render_checkpoint(
    executable: Path,
    config_path: Path,
    prompts: list[str],
    log_path: Path,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        for prompt in prompts:
            subprocess.run(
                [
                    str(executable),
                    "--config",
                    str(config_path),
                    "--prompt",
                    prompt,
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )


def embedding(app: Any, path: Path) -> np.ndarray | None:
    import cv2

    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    faces = prepare_dataset.detected_faces(image, app, cv2, np)
    return None if not faces else faces[0]["embedding"]


def reference_embedding(app: Any, paths: list[Path]) -> np.ndarray:
    values = [value for path in paths if (value := embedding(app, path)) is not None]
    if len(values) < 3:
        raise EvaluationError("fewer than three selected images have a detectable face")
    centroid = np.mean(np.stack(values), axis=0)
    norm = float(np.linalg.norm(centroid))
    if not math.isfinite(norm) or norm == 0:
        raise EvaluationError("reference face centroid is invalid")
    return centroid / norm


def score_images(
    app: Any,
    reference: np.ndarray,
    paths: list[Path],
) -> dict[str, Any]:
    similarities: list[float] = []
    missing: list[str] = []
    for path in paths:
        value = embedding(app, path)
        if value is None:
            missing.append(path.name)
            continue
        similarities.append(float(np.dot(reference, value)))
    coverage = len(similarities) / len(paths)
    mean = float(np.mean(similarities)) if similarities else -1.0
    standard_deviation = (
        float(np.std(similarities)) if len(similarities) > 1 else 1.0
    )
    minimum = min(similarities, default=-1.0)
    score = mean - 0.15 * standard_deviation + 0.05 * minimum
    score -= (1.0 - coverage) * 0.5
    return {
        "score": round(score, 6),
        "identity_mean": round(mean, 6),
        "identity_minimum": round(minimum, 6),
        "identity_standard_deviation": round(standard_deviation, 6),
        "face_coverage": round(coverage, 6),
        "similarities": [round(value, 6) for value in similarities],
        "missing_faces": missing,
    }


def rendered_prompts(media_dir: Path) -> Path:
    """Where imago writes ``--prompt`` renders below media-dir: the owner
    workspace's prompt batch directory (app/docs/architecture/storage.md)."""
    return media_dir / "workspaces" / "owner" / "batch" / "prompts"


def contact_sheet(
    checkpoints: list[Checkpoint],
    render_root: Path,
    destination: Path,
) -> None:
    files = ("0.jpg", "0_01.jpg", "0_02.jpg", "0_03.jpg")
    width = height = 240
    top = 34
    canvas = Image.new(
        "RGB",
        (width * len(checkpoints), top + height * len(files)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            17,
        )
    except OSError:
        font = ImageFont.load_default()
    for column, checkpoint in enumerate(checkpoints):
        draw.text(
            (column * width + 6, 6),
            f"E{checkpoint.epoch} / {checkpoint.steps}",
            fill="black",
            font=font,
        )
        for row, filename in enumerate(files):
            path = rendered_prompts(render_root / f"epoch-{checkpoint.epoch}") / filename
            image = ImageOps.fit(
                Image.open(path).convert("RGB"),
                (width, height),
                Image.Resampling.LANCZOS,
            )
            canvas.paste(image, (column * width, top + row * height))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, quality=92)


def evaluate(
    config: pipeline.Config,
    *,
    imago_executable: Path,
    model_root: Path,
    diffusion_model: str,
    text_encoder: str,
    vae: str,
    maximum_checkpoints: int,
    strength: float,
    seed: int,
) -> dict[str, Any]:
    if config.backend != "onetrainer":
        raise EvaluationError("automatic evaluation currently requires OneTrainer")
    checkpoints = retained_checkpoints(config, maximum_checkpoints)
    prompts = [
        line.strip()
        for line in config.prompts_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][:4]
    if len(prompts) != 4:
        raise EvaluationError("evaluation requires four non-empty sample prompts")
    root = config.workspace / "evaluation"
    render_root = root / "renders"
    temporary = model_root / "loras" / "_evaluation"
    release = release_profile(imago_executable)
    app = prepare_dataset.load_validated_face_app()
    reference = reference_embedding(app, pipeline.images(config))
    rows: list[dict[str, Any]] = []
    linked: list[Path] = []
    try:
        cleanup_adapters(temporary, config.name)
        for checkpoint in checkpoints:
            filename = f"{config.name}-epoch{checkpoint.epoch}.safetensors"
            adapter = temporary / filename
            link_adapter(checkpoint.adapter, adapter)
            linked.append(adapter)
            media_dir = render_root / f"epoch-{checkpoint.epoch}"
            output = rendered_prompts(media_dir)
            state = root / "state" / f"epoch-{checkpoint.epoch}"
            for stale in (media_dir, state):
                if stale.exists():
                    shutil.rmtree(stale)
            config_path = root / "configs" / f"epoch-{checkpoint.epoch}.toml"
            evaluation_config(
                config_path,
                release=release,
                model_root=model_root,
                media_dir=media_dir,
                state=state,
                prompts_file=config.prompts_file,
                adapter_name=f"_evaluation/{filename}",
                strength=strength,
                seed=seed,
                diffusion_model=diffusion_model,
                text_encoder=text_encoder,
                vae=vae,
                resolution=tuple(config.profile["resolution"]),
            )
            render_checkpoint(
                imago_executable,
                config_path,
                prompts,
                root / "logs" / f"epoch-{checkpoint.epoch}.log",
            )
            paths = sorted(output.glob("*.jpg"))
            if len(paths) != 4:
                raise EvaluationError(
                    f"epoch {checkpoint.epoch} produced {len(paths)} images"
                )
            row = {
                "epoch": checkpoint.epoch,
                "steps": checkpoint.steps,
                "adapter_sha256": sha256(checkpoint.adapter),
                **score_images(app, reference, paths),
                "images": [
                    {
                        "path": str(path),
                        "sha256": sha256(path),
                        "size_bytes": path.stat().st_size,
                    }
                    for path in paths
                ],
            }
            rows.append(row)
    finally:
        cleanup_adapters(temporary, config.name)
    rows.sort(
        key=lambda row: (
            row["score"],
            row["identity_minimum"],
            -row["epoch"],
        ),
        reverse=True,
    )
    winner = rows[0]
    selected = next(
        checkpoint
        for checkpoint in checkpoints
        if checkpoint.epoch == winner["epoch"]
    )
    recommended = config.output / f"{config.name}-recommended.safetensors"
    shutil.copy2(selected.adapter, recommended)
    sheet = root / "checkpoint-comparison.jpg"
    contact_sheet(checkpoints, render_root, sheet)
    report = {
        "schema": 1,
        "project": config.name,
        "trigger": config.trigger,
        "method": "ArcFace identity centroid with consistency and coverage penalties",
        "automatic_selection": True,
        "human_review_recommended": True,
        "strength": strength,
        "seed": seed,
        "checkpoint_limit": maximum_checkpoints,
        "winner": {
            "epoch": winner["epoch"],
            "steps": winner["steps"],
            "score": winner["score"],
            "recommended_adapter": str(recommended),
            "sha256": sha256(recommended),
        },
        "ranking": rows,
        "comparison_sheet": str(sheet),
        "comparison_sheet_sha256": sha256(sheet),
        "prompts": prompts,
    }
    pipeline.atomic_json(root / "evaluation-report.json", report)
    lines = [
        f"# {config.name} automatic checkpoint evaluation",
        "",
        f"- Winner: epoch {winner['epoch']} / {winner['steps']} steps",
        f"- Recommended strength: {strength}",
        f"- Identity score: {winner['score']}",
        f"- Adapter: `{recommended}`",
        f"- SHA-256: `{report['winner']['sha256']}`",
        "",
        "The score uses ArcFace similarity to the selected training-set identity "
        "centroid, with penalties for inconsistency and missing faces. It is an "
        "automatic ranking, so review `checkpoint-comparison.jpg` before publishing.",
        "",
        "| Rank | Epoch | Steps | Score | Mean | Minimum | Face coverage |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(rows, 1):
        lines.append(
            f"| {rank} | {row['epoch']} | {row['steps']} | {row['score']:.6f} "
            f"| {row['identity_mean']:.6f} | {row['identity_minimum']:.6f} "
            f"| {row['face_coverage']:.0%} |"
        )
    pipeline.atomic_write(root / "EVALUATION.md", "\n".join(lines) + "\n")
    return report


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", type=Path, required=True)
    result.add_argument("--imago-executable", type=Path, required=True)
    result.add_argument("--model-root", type=Path, required=True)
    result.add_argument("--diffusion-model", required=True)
    result.add_argument("--text-encoder", required=True)
    result.add_argument("--vae", required=True)
    result.add_argument("--maximum-checkpoints", type=int, default=8)
    result.add_argument(
        "--strength",
        type=float,
        help="LoRA strength (default: the model family's evaluation strength)",
    )
    result.add_argument("--seed", type=int, default=424242)
    return result


def main(argv: Iterable[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        config = pipeline.load_config(args.config)
        report = evaluate(
            config,
            imago_executable=args.imago_executable,
            model_root=args.model_root.expanduser().resolve(),
            diffusion_model=args.diffusion_model,
            text_encoder=args.text_encoder,
            vae=args.vae,
            maximum_checkpoints=args.maximum_checkpoints,
            strength=(
                args.strength
                if args.strength is not None
                else config.profile["evaluation_strength"]
            ),
            seed=args.seed,
        )
        print(json.dumps(report["winner"], indent=2))
        return 0
    except (EvaluationError, pipeline.PipelineError, OSError) as exc:
        print(f"error: {exc}", file=os.sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"error: evaluation command exited with {exc.returncode}", file=os.sys.stderr)
        return exc.returncode or 1


if __name__ == "__main__":
    raise SystemExit(main())
