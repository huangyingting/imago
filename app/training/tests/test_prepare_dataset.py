from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


MODULE_PATH = Path(__file__).parents[1] / "prepare_dataset.py"
SPEC = importlib.util.spec_from_file_location("character_training_prepare", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
prepare_dataset = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = prepare_dataset
SPEC.loader.exec_module(prepare_dataset)


def candidate(
    root: Path,
    name: str,
    *,
    framing: str = "half_body",
    quality: float = 0.8,
    pixel_hash: str | None = None,
    difference_hash: int = 0,
    embedding=None,
) -> prepare_dataset.Candidate:
    prepared = root / f"{name}.jpg"
    prepared.write_bytes(name.encode())
    return prepare_dataset.Candidate(
        source=root / f"raw-{name}.jpg",
        prepared=prepared,
        source_sha256=f"source-{name}",
        pixel_sha256=pixel_hash or f"{name:0<64}"[:64],
        difference_hash=difference_hash,
        width=1024,
        height=1024,
        blur=100.0,
        luminance=127.0,
        clipped_fraction=0.0,
        face_count=1,
        face_bbox=(400, 200, 600, 500),
        face_height_fraction=0.3,
        detection_score=0.99,
        framing=framing,
        quality=quality,
        embedding=embedding if embedding is not None else [1.0, 0.0],
    )


class PrepareDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_face_model_identity_hashes_model_contents(self):
        insightface_root = self.root / "insightface"
        model = insightface_root / "models" / "buffalo_l" / "recognition.onnx"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"first")
        with mock.patch.dict(
            prepare_dataset.os.environ,
            {"IMAGO_INSIGHTFACE_ROOT": str(insightface_root)},
        ):
            first = prepare_dataset.face_model_identity()
            model.write_bytes(b"other")
            second = prepare_dataset.face_model_identity()
        self.assertEqual(first["files"][0]["path"], "recognition.onnx")
        self.assertNotEqual(
            first["files"][0]["sha256"],
            second["files"][0]["sha256"],
        )

    def test_incomplete_face_model_is_quarantined_for_redownload(self):
        insightface_root = self.root / "insightface"
        model_directory = insightface_root / "models" / "buffalo_l"
        model_directory.mkdir(parents=True)
        (model_directory / "w600k_r50.onnx").write_bytes(b"partial")
        with mock.patch.dict(
            prepare_dataset.os.environ,
            {"IMAGO_INSIGHTFACE_ROOT": str(insightface_root)},
        ):
            quarantined = prepare_dataset.quarantine_incomplete_face_model()
        self.assertIsNotNone(quarantined)
        self.assertFalse(model_directory.exists())
        self.assertTrue((quarantined / "w600k_r50.onnx").is_file())

    def test_corrupt_complete_face_model_is_quarantined_and_retried(self):
        insightface_root = self.root / "insightface"
        model_directory = insightface_root / "models" / "buffalo_l"
        model_directory.mkdir(parents=True)
        for filename in prepare_dataset.FACE_MODEL_REQUIRED_FILES:
            (model_directory / filename).write_bytes(b"model")

        attempts = 0

        def load_model():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise prepare_dataset.FaceModelLoadError("corrupt model")
            model_directory.mkdir(parents=True)
            for filename in prepare_dataset.FACE_MODEL_REQUIRED_FILES:
                (model_directory / filename).write_bytes(b"replacement")
            return mock.sentinel.face_app

        with mock.patch.dict(
            prepare_dataset.os.environ,
            {"IMAGO_INSIGHTFACE_ROOT": str(insightface_root)},
        ), mock.patch.object(
            prepare_dataset,
            "load_face_app",
            side_effect=load_model,
        ) as load:
            app = prepare_dataset.load_validated_face_app()
        self.assertIs(app, mock.sentinel.face_app)
        self.assertEqual(load.call_count, 2)
        self.assertEqual(
            {
                path.name
                for path in model_directory.iterdir()
                if path.is_file()
            },
            prepare_dataset.FACE_MODEL_REQUIRED_FILES,
        )
        self.assertEqual(
            list(model_directory.parent.glob(".buffalo_l.incomplete-*")),
            [],
        )

    def test_quota_selection_balances_framings_then_fills_shortfalls(self):
        values = [
            candidate(self.root, "p1", framing="portrait", quality=0.9),
            candidate(self.root, "h1", framing="half_body", quality=0.8),
            candidate(self.root, "h2", framing="half_body", quality=0.7),
            candidate(self.root, "f1", framing="full_body", quality=0.6),
            candidate(self.root, "f2", framing="full_body", quality=0.5),
        ]
        selected = prepare_dataset.balanced_select(
            values,
            4,
            {"portrait": 0.25, "half_body": 0.5, "full_body": 0.25},
        )
        self.assertEqual(
            {framing: sum(item.framing == framing for item in selected) for framing in prepare_dataset.FRAMINGS},
            {"portrait": 1, "half_body": 2, "full_body": 1},
        )

        selected = prepare_dataset.balanced_select(
            [item for item in values if item.framing != "portrait"],
            4,
            {"portrait": 0.25, "half_body": 0.5, "full_body": 0.25},
        )
        self.assertEqual(len(selected), 4)

    def test_deduplication_keeps_best_exact_and_perceptual_candidate(self):
        best = candidate(
            self.root,
            "best",
            quality=0.9,
            pixel_hash="a" * 64,
            difference_hash=0,
        )
        exact = candidate(
            self.root,
            "exact",
            quality=0.8,
            pixel_hash="a" * 64,
            difference_hash=255,
        )
        perceptual = candidate(
            self.root,
            "near",
            quality=0.99,
            pixel_hash="b" * 64,
            difference_hash=1,
        )
        perceptual.derived = True
        distinct = candidate(
            self.root,
            "distinct",
            quality=0.6,
            pixel_hash="c" * 64,
            difference_hash=(1 << 255) - 1,
        )
        kept, rejected = prepare_dataset.deduplicate(
            [perceptual, exact, distinct, best],
            maximum_distance=4,
        )
        self.assertEqual([item.source.name for item in kept], ["raw-best.jpg", "raw-distinct.jpg"])
        self.assertEqual(
            {item["reason"] for item in rejected},
            {"exact_duplicate", "perceptual_duplicate"},
        )

    def test_output_names_are_stable_and_include_framing(self):
        value = candidate(
            self.root,
            "stable",
            framing="full_body",
            pixel_hash="0123456789abcdef" + "0" * 48,
        )
        self.assertEqual(
            prepare_dataset.output_name(value),
            "prep-full-body-0123456789abcdef-"
            f"{prepare_dataset.file_sha256(value.prepared)[:12]}.jpg",
        )
        value.derived = True
        self.assertEqual(
            prepare_dataset.output_name(value),
            "prep-full-body-0123456789abcdef-"
            f"{prepare_dataset.file_sha256(value.prepared)[:12]}-crop.jpg",
        )

    def test_identity_selection_keeps_the_largest_consistent_cluster(self):
        similarities = [
            [1.00, 0.95, 0.90, 0.05],
            [0.95, 1.00, 0.92, 0.04],
            [0.90, 0.92, 1.00, 0.06],
            [0.05, 0.04, 0.06, 1.00],
        ]
        component, medoid = prepare_dataset.identity_cluster(
            similarities,
            [0.8, 0.9, 0.7, 1.0],
            0.8,
        )
        self.assertEqual(component, [0, 1, 2])
        self.assertEqual(medoid, 1)

    def test_mocked_end_to_end_preserves_raw_and_only_prunes_managed_files(self):
        source = self.root / "raw"
        output = self.root / "images"
        generated = self.root / "generated"
        source.mkdir()
        output.mkdir()
        raw = source / "original.jpg"
        raw.write_bytes(b"immutable-source")
        unmanaged = output / "reviewed.jpg"
        unmanaged.write_bytes(b"keep-me")
        stale = (
            output
            / "prep-half-body-0000000000000000-000000000000.jpg"
        )
        stale.write_bytes(b"old")
        stale.with_suffix(".txt").write_text("old caption", encoding="utf-8")
        report_path = generated / "preparation-report.json"
        prepare_dataset.atomic_json(
            report_path,
            {
                "status": "complete",
                "selected": [
                    {
                        "output": str(stale),
                        "pixel_sha256": "0" * 64,
                        "framing": "half_body",
                        "derived": False,
                    }
                ],
            },
        )
        source_manifest = generated / "preparation-source-manifest.json"
        prepare_dataset.atomic_json(
            source_manifest,
            {
                "schema": prepare_dataset.PREPARATION_CONTRACT_VERSION,
                "fingerprint": "fingerprint",
                "source": str(source),
                "files": [
                    {
                        "path": raw.name,
                        "sha256": prepare_dataset.file_sha256(raw),
                    }
                ],
            },
        )

        def fake_analysis(files, work, _args, _expected_hashes):
            value = candidate(
                work,
                "selected",
                pixel_hash="1" * 64,
                difference_hash=123,
            )
            value.source = files[0]
            stat = files[0].stat()
            return [value], [], {str(files[0]): (stat.st_size, stat.st_mtime_ns)}

        def fake_identity(values, _threshold):
            values[0].identity_similarity = 1.0
            return values, [], str(values[0].source)

        def fake_contact(_committed, destination, _project_name):
            destination.write_bytes(b"contact-sheet")

        args = argparse.Namespace(
            source=source,
            output=output,
            report=report_path,
            contact_sheet=generated / "preparation-contact-sheet.jpg",
            request_fingerprint="fingerprint",
            source_manifest=source_manifest,
            project_name="test-character",
            recursive=True,
            target_images=1,
            minimum_images=1,
            maximum_source_images=10,
            maximum_source_pixels=64_000_000,
            minimum_edge=512,
            maximum_edge=2048,
            jpeg_quality=95,
            minimum_blur=60.0,
            minimum_luminance=25.0,
            maximum_luminance=235.0,
            maximum_clipped_fraction=0.35,
            minimum_detection_score=0.45,
            secondary_face_area_ratio=0.2,
            maximum_faces=1,
            minimum_face_edge=40,
            minimum_identity_similarity=0.3,
            maximum_perceptual_distance=4,
            portrait_face_fraction=0.28,
            half_body_face_fraction=0.1,
            portrait_share=0.0,
            half_body_share=1.0,
            full_body_share=0.0,
            maximum_derived_portraits=0,
            minimum_derived_edge=512,
            derived_portrait_face_fraction=0.32,
        )
        with (
            mock.patch.object(prepare_dataset, "analyze_sources", side_effect=fake_analysis),
            mock.patch.object(prepare_dataset, "identity_inliers", side_effect=fake_identity),
            mock.patch.object(prepare_dataset, "derive_portraits", return_value=[]),
            mock.patch.object(prepare_dataset, "contact_sheet", side_effect=fake_contact),
        ):
            report = prepare_dataset.prepare(args)

        self.assertEqual(raw.read_bytes(), b"immutable-source")
        self.assertEqual(unmanaged.read_bytes(), b"keep-me")
        self.assertFalse(stale.exists())
        self.assertFalse(stale.with_suffix(".txt").exists())
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["request_fingerprint"], "fingerprint")
        selected = Path(report["selected"][0]["output"])
        self.assertTrue(selected.is_file())
        self.assertEqual(
            report["selected"][0]["output_sha256"],
            prepare_dataset.file_sha256(selected),
        )
        persisted = json.loads(args.report.read_text(encoding="utf-8"))
        self.assertEqual(persisted["status"], "complete")

        raw.write_bytes(b"changed-source")
        args.request_fingerprint = "next-fingerprint"
        prepare_dataset.atomic_json(
            source_manifest,
            {
                "schema": prepare_dataset.PREPARATION_CONTRACT_VERSION,
                "fingerprint": args.request_fingerprint,
                "source": str(source),
                "files": [
                    {
                        "path": raw.name,
                        "sha256": prepare_dataset.file_sha256(raw),
                    }
                ],
            },
        )
        with (
            mock.patch.object(
                prepare_dataset,
                "analyze_sources",
                side_effect=fake_analysis,
            ),
            mock.patch.object(
                prepare_dataset,
                "identity_inliers",
                side_effect=fake_identity,
            ),
            mock.patch.object(prepare_dataset, "derive_portraits", return_value=[]),
            mock.patch.object(
                prepare_dataset,
                "contact_sheet",
                side_effect=OSError("disk full"),
            ),
        ):
            with self.assertRaisesRegex(OSError, "disk full"):
                prepare_dataset.prepare(args)
        still_current = json.loads(args.report.read_text(encoding="utf-8"))
        self.assertEqual(
            still_current["request_fingerprint"],
            "fingerprint",
        )
        self.assertEqual(still_current["status"], "complete")

    def test_source_and_output_must_be_separate(self):
        source = self.root / "raw"
        source.mkdir()
        (source / "image.jpg").write_bytes(b"image")
        args = prepare_dataset.parser().parse_args(
            [
                "--source",
                str(source),
                "--output",
                str(source / "output"),
                "--report",
                str(self.root / "report.json"),
                "--contact-sheet",
                str(self.root / "contact.jpg"),
                "--request-fingerprint",
                "fingerprint",
                "--source-manifest",
                str(self.root / "source-manifest.json"),
                "--project-name",
                "test-character",
            ]
        )
        with self.assertRaisesRegex(prepare_dataset.PreparationError, "separate"):
            prepare_dataset.prepare(args)


if __name__ == "__main__":
    unittest.main()
