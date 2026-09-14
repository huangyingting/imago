import gzip
import json
import random

from krea2pipe.idle_prompt import (
    PromptGenerator,
    SeedLibrary,
    load_bundled_generator,
)


def test_seed_library_reads_compressed_jsonl(tmp_path):
    seed_file = tmp_path / "seeds.jsonl.gz"
    records = [
        {
            "style": "painting",
            "setting": "a quiet studio",
            "subject": [{"subject": "a person", "expression": "calm"}],
        },
        {
            "style": "illustration",
            "setting": "a city street",
            "subject": [{"subject": "another person", "expression": "smiling"}],
        },
    ]
    with gzip.open(seed_file, "wt", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")

    library = SeedLibrary([seed_file])

    assert len(library.references) == 2
    chosen, source = library.choose(random.Random(7))
    assert chosen in records
    assert source.startswith("seeds.jsonl.gz:")


def test_prompt_generator_is_repeatable_with_a_fixed_seed(tmp_path):
    seed_file = tmp_path / "seeds.jsonl"
    wildcard_dir = tmp_path / "wildcards"
    wildcard_dir.mkdir()
    seed_file.write_text(
        json.dumps(
            {
                "style": "painting",
                "setting": "a room",
                "subject": [{"subject": "a person", "expression": "calm"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (wildcard_dir / "camera.txt").write_text(
        "50mm lens\n85mm lens\n",
        encoding="utf-8",
    )

    def generate() -> list[str]:
        generator = PromptGenerator(
            [seed_file],
            wildcard_dir,
            replacements={"camera": "camera"},
            seed=42,
        )
        return list(generator.generate(3))

    assert generate() == generate()


def test_original_composition_viewpoint_and_pose_mappings(tmp_path):
    seed_file = tmp_path / "seeds.jsonl"
    wildcard_dir = tmp_path / "wildcards"
    wildcard_dir.mkdir()
    seed_file.write_text(
        json.dumps(
            {
                "style": "painting",
                "subject": [{"subject": "a person"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (wildcard_dir / "composition.txt").write_text(
        "centered portrait\n",
        encoding="utf-8",
    )
    (wildcard_dir / "viewpoints.txt").write_text(
        "a low angle\n",
        encoding="utf-8",
    )
    (wildcard_dir / "suggestive_poses.txt").write_text(
        "one hand on her hip\n",
        encoding="utf-8",
    )
    generator = PromptGenerator(
        [seed_file],
        wildcard_dir,
        replacements={
            "composition": "composition",
            "main.camera_angle": "viewpoints",
            "main.pose": "suggestive_poses",
        },
        seed=7,
    )

    prompt = next(generator.generate(1))

    assert "The composition uses centered portrait." in prompt
    assert "She is photographed from a low angle." in prompt
    assert "She poses with one hand on her hip." in prompt


def test_bundled_idle_archive_is_complete_and_generates_a_prompt():
    generator = load_bundled_generator(seed=7)

    assert len(generator.seeds.references) == 87_680
    assert generator.replacements["composition"] == "composition"
    assert generator.replacements["main.camera_angle"] == "viewpoints"
    assert generator.replacements["main.pose"] == "suggestive_poses"
    prompt = next(generator.generate(1))
    assert prompt.startswith(
        "Photography portrays an adult East Asian woman as the main subject."
    )
    assert "\n" not in prompt
