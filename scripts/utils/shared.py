# Copyright (c) 2026 Inspatio.
# SPDX-License-Identifier: Apache-2.0

"""Shared internal PyTorch utility functions."""

from __future__ import annotations

import torch


def autocast_disabled(device: torch.device):
    """Context manager disabling autocast for CUDA or CPU/MPS devices."""
    if device.type == "cuda":
        return torch.cuda.amp.autocast(enabled=False)
    return torch.amp.autocast(device_type=device.type, enabled=False)
