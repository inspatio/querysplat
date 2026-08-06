# Copyright (c) 2026 Inspatio.
# SPDX-License-Identifier: Apache-2.0

"""Pytest configuration and shared fixtures for the QuerySplat test suite.

Note on fused_ssim import crash
--------------------------------
scripts/rendering/fused_ssim.py performs a module-level import of
fused_ssim_mps on Apple Silicon Macs, which crashes at collection time
because fused_ssim_mps is not available on PyPI.  Any test file that
imports from scripts.models (via its __init__) will fail to collect.

This is a known issue tracked separately.  Tests that cover model
architecture (Attention, PatchEmbed, etc.) import leaf modules directly
via sys.path manipulation to avoid the cascade.

Tests that genuinely require CUDA are marked with:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
"""

import sys
import os

import pytest
import torch

# Add the repo root and third_party vendor to sys.path so tests can import
# project modules without installing the package.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_THIRD_PARTY = os.path.join(_REPO_ROOT, "third_party", "vggt_omega")
for _path in (_REPO_ROOT, _THIRD_PARTY):
    if _path not in sys.path:
        sys.path.insert(0, _path)
