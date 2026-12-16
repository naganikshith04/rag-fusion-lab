"""Vector helpers shared by the index, the expander and the strategies."""

from __future__ import annotations

import numpy as np


def l2_normalize(arr) -> np.ndarray:
    a = np.ascontiguousarray(np.asarray(arr), dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.ascontiguousarray(a / norms, dtype=np.float32)
