from krea2pipe.cli import build_config_parser


def test_config_help_renders_literal_template_tokens():
    help_text = build_config_parser().format_help()

    assert "%time" in help_text
    assert "%hostname" in help_text
    assert "er_sde (opt-in)" in help_text
