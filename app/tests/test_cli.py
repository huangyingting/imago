from imago.cli_options import build_config_parser


def test_config_help_renders_literal_template_tokens():
    help_text = build_config_parser().format_help()

    assert "%time" in help_text
    assert "%hostname" in help_text
    assert "each model accepts the samplers its preset lists" in " ".join(help_text.split())
    # The choices are every registered model's samplers and schedulers,
    # including model-specific ones.
    assert "sa_solver_pece" in help_text
    assert "logit_normal" in help_text
