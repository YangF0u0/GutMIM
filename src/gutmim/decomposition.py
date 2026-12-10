from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np

SOURCES = ("cooccurrence", "taxonomy", "abundance")
SOURCE_COLUMNS = {
    "cooccurrence": ("gate_cooccurrence", "C_cooccurrence"),
    "taxonomy": ("gate_taxonomy", "C_taxonomy"),
    "abundance": ("gate_abundance", "C_abundance"),
}


def components_from_named_gates(k: np.ndarray, gate_values: np.ndarray,
                                branch_names: Sequence[str],
                                valid_mask: np.ndarray) -> dict[str, np.ndarray]:
    names = tuple(str(name) for name in branch_names)
    if set(names) != set(SOURCES) or len(names) != len(SOURCES):
        raise ValueError(f"model branches must be exactly {SOURCES}, received {names}")
    values = np.asarray(gate_values, dtype=np.float64)
    importance = np.asarray(k, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)
    if values.shape[:-1] != importance.shape or values.shape[-1] != len(names):
        raise ValueError("K and named gate axes are incompatible")
    if valid.shape != importance.shape:
        raise ValueError("valid-token mask and K axes are incompatible")
    if np.any(~np.isfinite(values)) or np.any(values < -1e-8):
        raise ValueError("gate values must be finite and non-negative")
    if np.any(~np.isfinite(importance)) or np.any(importance < -1e-8):
        raise ValueError("K must be finite and non-negative")
    gate_sums = values.sum(axis=-1)
    if not np.allclose(gate_sums[valid], 1.0, atol=1e-5, rtol=1e-5):
        raise AssertionError("actual gate weights do not sum to one on valid tokens")
    if not np.allclose(gate_sums[~valid], 0.0, atol=1e-8, rtol=0.0):
        raise AssertionError("masked tokens must carry zero gate weight")
    if np.any(np.abs(importance[~valid]) > 1e-8):
        raise AssertionError("masked tokens must carry zero K")
    named = {name: values[..., index] for index, name in enumerate(names)}
    result = {name: importance * named[name] for name in SOURCES}
    if not np.allclose(sum(result.values()), importance, atol=1e-6, rtol=1e-5):
        raise AssertionError("source-weighted components do not sum to K")
    return result
