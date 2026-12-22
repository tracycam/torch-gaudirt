# SPDX-License-Identifier: Apache-2.0
"""Shared pytest fixtures ensuring device-selection isolation across test modules."""

from __future__ import annotations

import pytest
import torch
import torch_gaudirt  # noqa: F401


@pytest.fixture(autouse=True)
def _restore_default_gaudi_device():
    """Prevent tests that select a non-zero Gaudi module from leaking current_device."""
    yield
    torch.gaudi.set_device(0)
