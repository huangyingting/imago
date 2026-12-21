"""Unit tests for canonical family model layout."""

from __future__ import annotations


from imago.model_layout import (
    family_from_model_path,
    filter_decode_vaes,
    parse_checkpoint_display,
    vae_latent_arch,
)


def test_model_layout_helpers():
    assert family_from_model_path("moss_image/moss-moody-mix__v7.2-fp8.safetensors") == "moss_image"
    assert family_from_model_path("unknown/foo.safetensors") is None
    assert family_from_model_path("flat.safetensors") is None

    assert vae_latent_arch("qwen-image-16ch__bf16.safetensors") == "krea2_16ch"
    assert vae_latent_arch("wan2.1-vae__f16.pth") == "krea2_16ch"
    assert vae_latent_arch("flux2-vae__f32.safetensors") == "flux2_32ch"
    assert vae_latent_arch("qwen-image-64ch-rgba__f32.safetensors") == "qwen_image_64ch_rgba"
    assert vae_latent_arch("flux1-ae__f32.safetensors") == "flux1_16ch"

    vaes = [
        "flux1-ae__f32.safetensors",
        "flux2-vae__f32.safetensors",
        "qwen-image-16ch__bf16.safetensors",
        "wan2.1-vae__f16.pth",
    ]
    assert filter_decode_vaes(vaes, "krea2_16ch") == [
        "qwen-image-16ch__bf16.safetensors",
        "wan2.1-vae__f16.pth",
    ]
    assert filter_decode_vaes(vaes, "flux2_32ch") == ["flux2-vae__f32.safetensors"]

    label, badge = parse_checkpoint_display("moss_image/moss-moody-mix__v7.2-fp8.safetensors")
    assert label == "Moody Mix"
    assert badge == "V7.2 · FP8"

    label2, badge2 = parse_checkpoint_display("krea2/krea2-moody-mix__v8-int8_convrot.safetensors")
    assert label2 == "Moody Mix"
    assert badge2 == "V8 · INT8"
