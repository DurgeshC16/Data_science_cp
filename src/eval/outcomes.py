"""Paired decision outcomes for evaluations of the same flows."""

from __future__ import annotations

import numpy as np


def paired_errors(
    truth: np.ndarray, before: np.ndarray, after: np.ndarray
) -> dict[str, int]:
    """Count corrections and newly introduced errors from paired decision arrays."""
    if truth.shape != before.shape or truth.shape != after.shape:
        raise ValueError("Paired evaluation arrays must align")
    was_wrong = before != truth
    is_wrong = after != truth
    return {
        "tier1_errors": int(was_wrong.sum()),
        "cascade_errors": int(is_wrong.sum()),
        "errors_corrected": int((was_wrong & ~is_wrong).sum()),
        "errors_introduced": int((~was_wrong & is_wrong).sum()),
    }
