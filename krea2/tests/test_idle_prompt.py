import gzip
import json
import random

import pytest

from krea2pipe.idle_prompt import (
    PromptError,
    PromptGenerator,
    SeedLibrary,
    TemplatePromptGenerator,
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


def test_bundled_idle_templates_expand_with_the_fixed_adult_subject():
    generator = load_bundled_generator(seed=7)

    assert len(generator.templates) == 12
    for template in generator.templates:
        generator.templates = (template,)
        prompt = next(generator.generate(1))
        assert prompt.startswith(
            "A photograph of exactly one beautiful, sexy 28-year-old adult "
            "Chinese woman, the sole subject."
        )
        assert "intimate areas remain fully covered" in prompt
        assert "\n" not in prompt
        assert "__" not in prompt
        assert "{" not in prompt
        assert "}" not in prompt


def test_bundled_templates_and_image_seeds_are_repeatable():
    def sequence():
        generator = load_bundled_generator(seed=42)
        return [
            (next(generator.generate(1)), generator.random.getrandbits(64))
            for _ in range(20)
        ]

    first = sequence()
    assert first == sequence()
    assert len({prompt for prompt, _seed in first}) > 1


def test_template_generator_expands_choices_and_skips_markdown(tmp_path):
    (tmp_path / "prompt.md").write_text(
        "# Heading __seductive/missing__\n"
        "*Comment __seductive/missing__*\n"
        "Portrait, {__seductive/scene__|{studio|garden}}, __seductive/pose__.\n"
        "## Negative Prompt\n"
        "Use a negative prompt like: `nude, blurry`.\n",
        encoding="utf-8",
    )
    (tmp_path / "scene.txt").write_text("# ignored\n\nbalcony\n", encoding="utf-8")
    (tmp_path / "pose.txt").write_text("standing\n", encoding="utf-8")
    generator = TemplatePromptGenerator(tmp_path, seed=7)
    assert len(generator.templates) == 1
    prompts = list(generator.generate(20))
    assert all("standing." in prompt for prompt in prompts)
    assert all("__" not in prompt and "{" not in prompt for prompt in prompts)
    assert any("balcony" in prompt for prompt in prompts)
    assert any("studio" in prompt or "garden" in prompt for prompt in prompts)


def test_template_generator_rejects_missing_catalogs_and_bad_syntax(tmp_path):
    (tmp_path / "prompt.md").write_text(
        "Portrait, __seductive/scene__.\n", encoding="utf-8"
    )
    with pytest.raises(PromptError, match="cannot read wildcard"):
        TemplatePromptGenerator(tmp_path)
    (tmp_path / "scene.txt").write_text("studio\n", encoding="utf-8")
    generator = TemplatePromptGenerator(tmp_path)
    with pytest.raises(PromptError, match="empty idle template choice"):
        generator._expand("{studio|}")
    with pytest.raises(PromptError, match="unresolved idle template syntax"):
        generator._expand("__seductive/../scene__")
    with pytest.raises(PromptError, match="count must be at least 1"):
        list(generator.generate(0))
