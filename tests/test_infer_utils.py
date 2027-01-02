# Copyright (c) 2026 Inspatio.
# SPDX-License-Identifier: Apache-2.0

"""Tests for pure-Python utilities in scripts/infer.py — no GPU required.

We import helpers directly without triggering the module-level fused_ssim
import by copying the pure functions under test here.  This keeps the test
suite runnable on any platform regardless of the CUDA/MPS binary situation.
"""

from __future__ import annotations

import os

import pytest


# ---------------------------------------------------------------------------
# Inline the helpers so we never touch fused_ssim at import time.
# ---------------------------------------------------------------------------

def parse_number_list(raw_values, value_type, option: str):
    """Direct copy of scripts.infer.parse_number_list."""
    values = []
    for raw in raw_values or []:
        text = raw.strip().strip("{}[]()")
        for item in text.replace(",", " ").split():
            try:
                values.append(value_type(item))
            except ValueError as error:
                raise ValueError(f"Invalid value for {option}: {item!r}") from error
    return values


def list_input_images(folder: str) -> list[str]:
    """Direct copy of scripts.infer.list_input_images."""
    IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Input folder not found: {folder}")
    paths = sorted(
        os.path.join(folder, name)
        for name in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, name))
        and name.lower().endswith(IMAGE_EXTENSIONS)
    )
    if not paths:
        raise ValueError(f"No supported images found in: {folder}")
    return paths


# ---------------------------------------------------------------------------
# parse_number_list
# ---------------------------------------------------------------------------

class TestParseNumberList:
    def test_parses_floats(self):
        result = parse_number_list(["0.05", "0.1", "0.2"], float, "--t")
        assert result == [0.05, 0.1, 0.2]

    def test_parses_ints(self):
        result = parse_number_list(["1", "5", "10"], int, "--steps")
        assert result == [1, 5, 10]

    def test_handles_comma_separated(self):
        result = parse_number_list(["0.1,0.2,0.3"], float, "--t")
        assert result == [0.1, 0.2, 0.3]

    def test_handles_bracket_wrapped(self):
        result = parse_number_list(["{0.1,0.2}"], float, "--t")
        assert result == [0.1, 0.2]

    def test_handles_square_bracket_wrapped(self):
        result = parse_number_list(["[0.1,0.2]"], float, "--t")
        assert result == [0.1, 0.2]

    def test_empty_input(self):
        assert parse_number_list([], float, "--t") == []

    def test_none_input(self):
        assert parse_number_list(None, float, "--t") == []

    def test_raises_on_invalid_float(self):
        with pytest.raises(ValueError, match="Invalid value"):
            parse_number_list(["not_a_number"], float, "--t")

    def test_single_value(self):
        result = parse_number_list(["0.05"], float, "--t")
        assert result == [0.05]

    def test_mixed_spacing(self):
        result = parse_number_list(["  0.1   0.2  "], float, "--t")
        assert result == [0.1, 0.2]


# ---------------------------------------------------------------------------
# list_input_images
# ---------------------------------------------------------------------------

class TestListInputImages:
    def test_lists_png_files(self, tmp_path):
        (tmp_path / "a.png").write_bytes(b"")
        (tmp_path / "b.png").write_bytes(b"")
        paths = list_input_images(str(tmp_path))
        assert len(paths) == 2
        assert all(p.endswith(".png") for p in paths)

    def test_lists_jpg_files(self, tmp_path):
        (tmp_path / "image.jpg").write_bytes(b"")
        paths = list_input_images(str(tmp_path))
        assert len(paths) == 1

    def test_lists_mixed_extensions(self, tmp_path):
        (tmp_path / "a.png").write_bytes(b"")
        (tmp_path / "b.jpg").write_bytes(b"")
        (tmp_path / "c.jpeg").write_bytes(b"")
        (tmp_path / "d.webp").write_bytes(b"")
        paths = list_input_images(str(tmp_path))
        assert len(paths) == 4

    def test_excludes_non_image_files(self, tmp_path):
        (tmp_path / "image.png").write_bytes(b"")
        (tmp_path / "notes.txt").write_bytes(b"")
        (tmp_path / "data.json").write_bytes(b"")
        paths = list_input_images(str(tmp_path))
        assert len(paths) == 1
        assert paths[0].endswith("image.png")

    def test_excludes_directories(self, tmp_path):
        (tmp_path / "subdir").mkdir()
        (tmp_path / "image.png").write_bytes(b"")
        paths = list_input_images(str(tmp_path))
        assert len(paths) == 1

    def test_returns_sorted_paths(self, tmp_path):
        (tmp_path / "c.png").write_bytes(b"")
        (tmp_path / "a.png").write_bytes(b"")
        (tmp_path / "b.png").write_bytes(b"")
        paths = list_input_images(str(tmp_path))
        names = [os.path.basename(p) for p in paths]
        assert names == ["a.png", "b.png", "c.png"]

    def test_raises_on_missing_folder(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Input folder not found"):
            list_input_images(str(tmp_path / "nonexistent"))

    def test_raises_on_empty_folder(self, tmp_path):
        with pytest.raises(ValueError, match="No supported images found"):
            list_input_images(str(tmp_path))

    def test_case_insensitive_extensions(self, tmp_path):
        (tmp_path / "image.PNG").write_bytes(b"")
        (tmp_path / "photo.JPG").write_bytes(b"")
        paths = list_input_images(str(tmp_path))
        assert len(paths) == 2
