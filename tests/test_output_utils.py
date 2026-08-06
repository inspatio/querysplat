# Copyright (c) 2026 Inspatio.
# SPDX-License-Identifier: Apache-2.0

"""Tests for scripts.output_utils — CPU-only, no GPU required."""

from __future__ import annotations

import json
import os

import numpy as np
import torch
import pytest

from scripts.output_utils import (
    _depth_visualization_range,
    _intrinsics_4_to_k,
    _save_scalar_visualization,
    mean_pointcloud_nn_distance_np,
    opacity_threshold_suffix,
    preprocessed_input_frame_path,
    save_rgb_tensor_image,
)


class TestOpacityThresholdSuffix:
    def test_zero_threshold(self):
        assert opacity_threshold_suffix(0.0) == "_opacity0"

    def test_standard_threshold(self):
        assert opacity_threshold_suffix(0.05) == "_opacity0.05"

    def test_threshold_one(self):
        assert opacity_threshold_suffix(1.0) == "_opacity1"

    def test_small_threshold(self):
        result = opacity_threshold_suffix(0.005)
        assert result == "_opacity0.005"

    def test_no_trailing_zeros(self):
        # :g format strips trailing zeros
        assert opacity_threshold_suffix(0.100) == "_opacity0.1"


class TestPreprocessedInputFramePath:
    def test_basic_path(self):
        path = preprocessed_input_frame_path(0, "/some/dir/image.jpg")
        assert "input_frames" in path
        assert "view0" in path
        assert "image" in path
        assert path.endswith("_preprocessed.png")

    def test_view_index_in_filename(self):
        path = preprocessed_input_frame_path(3, "/data/frame.png")
        assert "view3" in path

    def test_source_stem_in_filename(self):
        path = preprocessed_input_frame_path(0, "/data/my_photo.jpg")
        assert "my_photo" in path

    def test_extension_stripped(self):
        path = preprocessed_input_frame_path(0, "/data/image.JPEG")
        assert ".JPEG" not in path


class TestDepthVisualizationRange:
    def test_normal_array(self):
        vals = np.linspace(0.1, 10.0, 100).astype(np.float32)
        low, high = _depth_visualization_range(vals, positive_only=True)
        assert low < high
        assert np.isfinite(low)
        assert np.isfinite(high)

    def test_all_negative_positive_only_returns_fallback(self):
        vals = np.array([-1.0, -2.0, -3.0], dtype=np.float32)
        low, high = _depth_visualization_range(vals, positive_only=True)
        # No positive values → fallback to (0.0, 1.0)
        assert low == 0.0
        assert high == 1.0

    def test_with_inf_values(self):
        vals = np.array([1.0, 2.0, float("inf"), float("-inf"), 3.0], dtype=np.float32)
        low, high = _depth_visualization_range(vals, positive_only=False)
        assert np.isfinite(low)
        assert np.isfinite(high)

    def test_single_value_array(self):
        vals = np.array([5.0], dtype=np.float32)
        low, high = _depth_visualization_range(vals, positive_only=True)
        assert low <= high


class TestIntrinsics4ToK:
    def test_output_shape(self):
        intrinsics = torch.tensor([[[512.0, 512.0, 256.0, 256.0]]])
        K = _intrinsics_4_to_k(intrinsics)
        assert K.shape == (1, 1, 3, 3)

    def test_focal_lengths_on_diagonal(self):
        intrinsics = torch.tensor([[[800.0, 600.0, 400.0, 300.0]]])
        K = _intrinsics_4_to_k(intrinsics)
        assert K[0, 0, 0, 0] == 800.0
        assert K[0, 0, 1, 1] == 600.0

    def test_principal_point_in_last_column(self):
        intrinsics = torch.tensor([[[800.0, 600.0, 400.0, 300.0]]])
        K = _intrinsics_4_to_k(intrinsics)
        assert K[0, 0, 0, 2] == 400.0
        assert K[0, 0, 1, 2] == 300.0

    def test_bottom_right_is_one(self):
        intrinsics = torch.tensor([[[512.0, 512.0, 256.0, 256.0]]])
        K = _intrinsics_4_to_k(intrinsics)
        assert K[0, 0, 2, 2] == 1.0

    def test_off_diagonal_are_zero(self):
        intrinsics = torch.tensor([[[512.0, 512.0, 256.0, 256.0]]])
        K = _intrinsics_4_to_k(intrinsics)
        assert K[0, 0, 0, 1] == 0.0
        assert K[0, 0, 1, 0] == 0.0


class TestMeanPointcloudNnDistance:
    def test_two_points(self):
        points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        dist = mean_pointcloud_nn_distance_np(points)
        assert dist == pytest.approx(1.0, abs=1e-5)

    def test_single_point_returns_none(self):
        points = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        assert mean_pointcloud_nn_distance_np(points) is None

    def test_empty_returns_none(self):
        points = np.empty((0, 3), dtype=np.float32)
        assert mean_pointcloud_nn_distance_np(points) is None

    def test_grid_of_points(self):
        xs = np.arange(5, dtype=np.float32)
        points = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)
        dist = mean_pointcloud_nn_distance_np(points)
        assert dist == pytest.approx(1.0, abs=1e-5)


class TestSaveRgbTensorImage:
    def test_writes_png(self, tmp_path):
        image = torch.rand(3, 64, 64)
        path = str(tmp_path / "out.png")
        save_rgb_tensor_image(image, path)
        assert os.path.isfile(path)

    def test_clamps_values_above_one(self, tmp_path):
        image = torch.full((3, 32, 32), 2.0)
        path = str(tmp_path / "out.png")
        save_rgb_tensor_image(image, path)  # Should not raise
        assert os.path.isfile(path)


class TestSaveScalarVisualization:
    def test_writes_grayscale_png(self, tmp_path):
        values = np.linspace(0.1, 5.0, 64 * 64).reshape(64, 64).astype(np.float32)
        path = str(tmp_path / "depth.png")
        _save_scalar_visualization(values, path, positive_only=True)
        assert os.path.isfile(path)

    def test_returns_finite_range(self, tmp_path):
        values = np.random.rand(32, 32).astype(np.float32) + 0.1
        path = str(tmp_path / "depth.png")
        low, high = _save_scalar_visualization(values, path, positive_only=True)
        assert np.isfinite(low)
        assert np.isfinite(high)
        assert low < high
