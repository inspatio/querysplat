# Copyright (c) 2026 Inspatio.
# SPDX-License-Identifier: Apache-2.0

"""Tests for scripts.utils.gaussians — CPU-only, no GPU required."""

from __future__ import annotations

import torch
import pytest

from scripts.utils.gaussians import Gaussians


# Gaussian raw layout: [xyz(3), opacity(1), scale(3), rotation(4), color(C)]
# Minimum channel count is 14 (3+1+3+4+3 = DC RGB only).
_MIN_CHANNELS = 14
_SH1_CHANNELS = 3 * (1 + 1) ** 2  # degree=1: 4 coefficients * 3 channels = 12
_RAW_CHANNELS_SH1 = 3 + 1 + 3 + 4 + _SH1_CHANNELS  # = 23


class TestGaussiansFromRaw:
    def _raw(self, n=100, c=_MIN_CHANNELS):
        return torch.rand(n, c)

    def test_from_raw_returns_gaussians_instance(self):
        g = Gaussians.from_raw(self._raw())
        assert isinstance(g, Gaussians)

    def test_from_raw_slices_xyz(self):
        raw = self._raw()
        g = Gaussians.from_raw(raw)
        assert torch.equal(g.xyz, raw[:, 0:3])

    def test_from_raw_slices_opacity(self):
        raw = self._raw()
        g = Gaussians.from_raw(raw)
        assert torch.equal(g.opacity, raw[:, 3:4])

    def test_from_raw_slices_scaling(self):
        raw = self._raw()
        g = Gaussians.from_raw(raw)
        assert torch.equal(g.scaling, raw[:, 4:7])

    def test_from_raw_slices_rotation(self):
        raw = self._raw()
        g = Gaussians.from_raw(raw)
        assert torch.equal(g.rotation, raw[:, 7:11])

    def test_from_raw_slices_rgb(self):
        raw = self._raw()
        g = Gaussians.from_raw(raw)
        assert torch.equal(g.rgb, raw[:, 11:14])

    def test_from_raw_preserves_raw(self):
        raw = self._raw()
        g = Gaussians.from_raw(raw)
        assert torch.equal(g.raw, raw)

    def test_from_raw_rejects_too_few_channels(self):
        with pytest.raises(AssertionError, match="at least 14 channels"):
            Gaussians.from_raw(torch.rand(100, 10))

    def test_from_raw_accepts_extra_channels(self):
        """SH degree=1 tensors have 23 channels."""
        g = Gaussians.from_raw(torch.rand(50, _RAW_CHANNELS_SH1))
        assert g.raw.shape == (50, _RAW_CHANNELS_SH1)


class TestColorToRgb:
    def test_sh_degree_0_returns_dc_rgb(self):
        raw = torch.rand(100, _MIN_CHANNELS)
        rgb = Gaussians.color_to_rgb(raw, sh_degree=0)
        assert rgb.shape == (100, 3)
        assert torch.equal(rgb, raw[:, 11:14])

    def test_sh_degree_1_returns_activated_dc(self):
        raw = torch.rand(100, _RAW_CHANNELS_SH1)
        rgb = Gaussians.color_to_rgb(raw, sh_degree=1)
        assert rgb.shape == (100, 3)
        # Result should be in [0, 1] after clamping.
        assert rgb.min() >= 0.0
        assert rgb.max() <= 1.0

    def test_sh_degree_0_matches_default(self):
        raw = torch.rand(100, _MIN_CHANNELS)
        assert torch.equal(
            Gaussians.color_to_rgb(raw),
            Gaussians.color_to_rgb(raw, sh_degree=0),
        )

    def test_output_dtype_matches_input(self):
        raw = torch.rand(50, _MIN_CHANNELS, dtype=torch.float64)
        rgb = Gaussians.color_to_rgb(raw, sh_degree=0)
        assert rgb.dtype == torch.float64

    def test_works_on_batched_tensor(self):
        """The function should handle arbitrary leading dimensions."""
        raw = torch.rand(2, 100, _MIN_CHANNELS)
        rgb = Gaussians.color_to_rgb(raw, sh_degree=0)
        assert rgb.shape == (2, 100, 3)
