# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hugging Face Hub plugins; huggingface_hub loads on first use."""

from kumo_core.sources.lazy_exports import module_dir, module_getattr

_LAZY_EXPORTS = {
    'HFSourceBackend': 'backend',
    'HFSinkBackend': 'sink',
}
__all__ = sorted(_LAZY_EXPORTS)
__getattr__ = module_getattr(__name__, _LAZY_EXPORTS)
__dir__ = module_dir(__all__)
