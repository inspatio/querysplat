# Copyright (c) 2026 Inspatio.
# SPDX-License-Identifier: Apache-2.0

"""Tests for scripts.options — pure Python, no GPU required."""

from __future__ import annotations

import dataclasses
import textwrap

import pytest

from scripts.options import Options, load_options_yaml


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def minimal_yaml(tmp_path):
    """Write the shipped checkpoint config and return its path."""
    content = textwrap.dedent("""\
        img_size: [512, 512]
        patch_size: 8
        dec_depth: 12
        enc_embed_dim: 2048
        enc_num_heads: 16
        mlp_ratio: 4.0
        bg_color: grey
        gaussian_scale_cap: 0.075
        gaussian_z_offset: 1.0
        gaussian_save_opacity_threshold: 0.005
        gaussian_sh_degree: 1
        gaussian_sh_rest_scale: 0.1
        num_gs_tokens: 8192
        num_gaussians_per_token: 64
        token_dim: 2048
        gs_token_std: 0.01
        num_input_views: 4
        vggt_checkpoint: checkpoints/vggt_omega_1b_512.pt
        vggt_input_size: 512
        vggt_intermediate_layers: [4, 11, 17, 23]
        vggt_keep_camera_token: true
        vggt_keep_scene_token: true
        vggt_use_eye_layer_mixer: true
        vggt_original_encoder_patch_size: 16
        vggt_original_encoder_post_decoder_depth: 6
        vggt_original_encoder_post_use_color_tokens: true
        vggt_original_encoder_post_detach_query: false
        vggt_original_encoder_post_output_params: [rgb, alpha]
        znear: 0.025
        zfar: 125.0
    """)
    path = tmp_path / "test_config.yaml"
    path.write_text(content)
    return str(path)


# ---------------------------------------------------------------------------
# Options defaults
# ---------------------------------------------------------------------------

class TestOptionsDefaults:
    def test_default_img_size(self):
        assert Options().img_size == (512, 512)

    def test_default_num_gs_tokens(self):
        assert Options().num_gs_tokens == 8192

    def test_default_bg_color(self):
        assert Options().bg_color == "grey"

    def test_is_frozen(self):
        opt = Options()
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            opt.img_size = (256, 256)  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Options.evolve
# ---------------------------------------------------------------------------

class TestOptionsEvolve:
    def test_evolve_single_field(self):
        opt = Options()
        new = opt.evolve(num_input_views=6)
        assert new.num_input_views == 6

    def test_evolve_does_not_mutate_original(self):
        opt = Options()
        opt.evolve(num_input_views=6)
        assert opt.num_input_views == 4

    def test_evolve_multiple_fields(self):
        opt = Options()
        new = opt.evolve(num_input_views=8, bg_color="white")
        assert new.num_input_views == 8
        assert new.bg_color == "white"

    def test_evolve_preserves_other_fields(self):
        opt = Options()
        new = opt.evolve(num_input_views=6)
        assert new.img_size == opt.img_size
        assert new.dec_depth == opt.dec_depth


# ---------------------------------------------------------------------------
# load_options_yaml — happy path
# ---------------------------------------------------------------------------

class TestLoadOptionsYaml:
    def test_loads_shipped_config(self, minimal_yaml):
        opt = load_options_yaml(minimal_yaml)
        assert opt.img_size == (512, 512)
        assert opt.num_gs_tokens == 8192
        assert opt.vggt_intermediate_layers == (4, 11, 17, 23)

    def test_tuple_fields_are_tuples(self, minimal_yaml):
        opt = load_options_yaml(minimal_yaml)
        assert isinstance(opt.img_size, tuple)
        assert isinstance(opt.vggt_intermediate_layers, tuple)
        assert isinstance(opt.vggt_original_encoder_post_output_params, tuple)

    def test_post_output_params_content(self, minimal_yaml):
        opt = load_options_yaml(minimal_yaml)
        assert set(opt.vggt_original_encoder_post_output_params) == {"rgb", "alpha"}


# ---------------------------------------------------------------------------
# load_options_yaml — validation errors
# ---------------------------------------------------------------------------

class TestLoadOptionsYamlValidation:
    def test_rejects_unknown_fields(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("nonexistent_field: 42\n")
        with pytest.raises(ValueError, match="Unknown inference config fields"):
            load_options_yaml(str(bad))

    def test_rejects_non_mapping(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("- item1\n- item2\n")
        with pytest.raises(ValueError, match="YAML mapping"):
            load_options_yaml(str(bad))

    def test_rejects_wrong_post_output_params(self, tmp_path, minimal_yaml):
        import re
        content = open(minimal_yaml).read()
        content = re.sub(
            r"vggt_original_encoder_post_output_params:.*",
            "vggt_original_encoder_post_output_params: [rgb]",
            content,
        )
        bad = tmp_path / "bad.yaml"
        bad.write_text(content)
        with pytest.raises(ValueError, match="post output parameters"):
            load_options_yaml(str(bad))

    def test_rejects_wrong_img_size(self, tmp_path, minimal_yaml):
        import re
        content = open(minimal_yaml).read()
        content = re.sub(r"img_size:.*", "img_size: [256, 256]", content)
        bad = tmp_path / "bad.yaml"
        bad.write_text(content)
        with pytest.raises(ValueError, match="512x512"):
            load_options_yaml(str(bad))

    def test_rejects_wrong_gs_tokens(self, tmp_path, minimal_yaml):
        import re
        content = open(minimal_yaml).read()
        content = re.sub(r"num_gs_tokens:.*", "num_gs_tokens: 4096", content)
        bad = tmp_path / "bad.yaml"
        bad.write_text(content)
        with pytest.raises(ValueError, match="8192 GS tokens"):
            load_options_yaml(str(bad))
