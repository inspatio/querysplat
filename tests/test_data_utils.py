# Copyright (c) 2026 Inspatio.
# SPDX-License-Identifier: Apache-2.0

"""Tests for scripts.utils.data — CPU-only, no GPU required."""

from __future__ import annotations

import torch
import pytest

from scripts.utils.data import ImageTransform, get_rays


class TestImageTransform:
    """Tests for ImageTransform.preprocess_images."""

    def _transform(self, crop_size=(512, 512), sample_size=(512, 512), max_crop=True):
        return ImageTransform(crop_size=crop_size, sample_size=sample_size, max_crop=max_crop)

    def test_square_input_produces_correct_output_shape(self):
        t = self._transform()
        images = torch.rand(1, 3, 600, 600)
        result, shift, scale, flip = t.preprocess_images(images)
        assert result.shape == (1, 3, 512, 512)

    def test_landscape_input_produces_correct_output_shape(self):
        t = self._transform()
        images = torch.rand(1, 3, 600, 800)
        result, _, _, _ = t.preprocess_images(images)
        assert result.shape == (1, 3, 512, 512)

    def test_portrait_input_produces_correct_output_shape(self):
        t = self._transform()
        images = torch.rand(1, 3, 800, 600)
        result, _, _, _ = t.preprocess_images(images)
        assert result.shape == (1, 3, 512, 512)

    def test_exact_size_input_passes_through(self):
        t = self._transform()
        images = torch.rand(1, 3, 512, 512)
        result, _, _, _ = t.preprocess_images(images)
        assert result.shape == (1, 3, 512, 512)

    def test_flip_tensor_is_bool(self):
        t = self._transform()
        images = torch.rand(1, 3, 512, 512)
        _, _, _, flip = t.preprocess_images(images)
        assert flip.dtype == torch.bool
        assert flip.shape == (1,)

    def test_max_crop_false_uses_center_crop_directly(self):
        t = self._transform(max_crop=False)
        images = torch.rand(1, 3, 600, 800)
        result, _, _, _ = t.preprocess_images(images)
        assert result.shape == (1, 3, 512, 512)

    def test_pixel_values_in_unit_range(self):
        t = self._transform()
        images = torch.rand(1, 3, 512, 512)  # already in [0, 1]
        result, _, _, _ = t.preprocess_images(images)
        assert result.min() >= 0.0
        assert result.max() <= 1.0


class TestGetRays:
    """Tests for get_rays — CPU-only."""

    def _make_inputs(self, batch=1, views=1, h=8, w=8):
        intrinsics = torch.tensor([[
            [float(w), float(h), float(w) / 2, float(h) / 2]
        ] * views] * batch)  # [B, V, 4]: fx, fy, cx, cy
        c2w = torch.eye(4).unsqueeze(0).unsqueeze(0).expand(batch, views, -1, -1)
        return intrinsics, c2w

    def test_output_shapes(self):
        intrinsics, c2w = self._make_inputs(batch=1, views=1, h=8, w=8)
        rays_o, rays_d = get_rays(intrinsics, c2w, 8, 8, device=torch.device("cpu"))
        assert rays_o.shape == (1, 1, 64, 3)
        assert rays_d.shape == (1, 1, 64, 3)

    def test_ray_directions_are_unit_vectors(self):
        intrinsics, c2w = self._make_inputs()
        _, rays_d = get_rays(intrinsics, c2w, 8, 8, device=torch.device("cpu"))
        norms = rays_d.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_ray_origins_broadcast_correctly(self):
        """For identity c2w (no translation), all origins should be at zero."""
        intrinsics, c2w = self._make_inputs()
        rays_o, _ = get_rays(intrinsics, c2w, 4, 4, device=torch.device("cpu"))
        assert torch.allclose(rays_o, torch.zeros_like(rays_o), atol=1e-6)

    def test_multi_view_multi_batch(self):
        intrinsics, c2w = self._make_inputs(batch=2, views=3, h=16, w=16)
        rays_o, rays_d = get_rays(intrinsics, c2w, 16, 16, device=torch.device("cpu"))
        assert rays_o.shape == (2, 3, 256, 3)
        assert rays_d.shape == (2, 3, 256, 3)

    def test_different_pixel_grid_size(self):
        intrinsics, c2w = self._make_inputs(h=32, w=64)
        rays_o, rays_d = get_rays(intrinsics, c2w, 32, 64, device=torch.device("cpu"))
        assert rays_d.shape == (1, 1, 32 * 64, 3)
