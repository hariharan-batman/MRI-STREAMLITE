from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.ndimage import zoom


def preprocess_volume(
    volume: np.ndarray,
    metadata: Dict[str, Any],
    target_spacing: Tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, Dict[str, Any], list[str]]:
    warnings: list[str] = []

    working = np.asarray(volume, dtype=np.float32)
    working = np.nan_to_num(working, nan=0.0, posinf=0.0, neginf=0.0)

    missing_intervals = metadata.get("missing_intervals", [])
    working, interpolation_warnings = _interpolate_missing_slices(working, missing_intervals)
    warnings.extend(interpolation_warnings)

    spacing = tuple(float(value) for value in metadata.get("spacing", [1.0, 1.0, 1.0]))
    if len(spacing) != 3:
        spacing = (1.0, 1.0, 1.0)

    if target_spacing is None:
        anisotropy_ratio = max(spacing) / max(min(spacing), 1e-6)
        if anisotropy_ratio > 1.8:
            isotropic = float(np.median(spacing))
            target_spacing = (isotropic, isotropic, isotropic)
            warnings.append(
                "Anisotropic spacing detected; volume was resampled to preserve consistent 3D proportions."
            )

    if target_spacing is not None:
        working, spacing = _resample_volume(working, spacing, target_spacing)

    working = _normalize_intensity(working)

    processed_metadata = dict(metadata)
    processed_metadata["spacing"] = [float(value) for value in spacing]
    processed_metadata["slice_count"] = int(working.shape[0])

    return working, processed_metadata, warnings


def _normalize_intensity(volume: np.ndarray) -> np.ndarray:
    finite_mask = np.isfinite(volume)
    if not np.any(finite_mask):
        return np.zeros_like(volume, dtype=np.float32)

    finite_values = volume[finite_mask]
    p1 = float(np.percentile(finite_values, 1))
    p99 = float(np.percentile(finite_values, 99))

    if p99 <= p1:
        return np.zeros_like(volume, dtype=np.float32)

    clipped = np.clip(volume, p1, p99)
    normalized = (clipped - p1) / (p99 - p1)
    return normalized.astype(np.float32)


def _interpolate_missing_slices(
    volume: np.ndarray, missing_intervals: list[dict[str, int]]
) -> tuple[np.ndarray, list[str]]:
    if not missing_intervals:
        return volume, []

    interval_map: dict[int, int] = {}
    for item in missing_intervals:
        after_index = int(item.get("after_index", -1))
        count = int(item.get("count", 0))
        if after_index >= 0 and count > 0:
            interval_map[after_index] = interval_map.get(after_index, 0) + count

    if not interval_map:
        return volume, []

    rebuilt: list[np.ndarray] = []
    for index in range(max(volume.shape[0] - 1, 0)):
        rebuilt.append(volume[index])
        missing_count = interval_map.get(index, 0)
        if missing_count <= 0:
            continue

        start_slice = volume[index]
        end_slice = volume[index + 1]
        for step in range(missing_count):
            alpha = (step + 1) / (missing_count + 1)
            interpolated = (1.0 - alpha) * start_slice + alpha * end_slice
            rebuilt.append(interpolated)

    if volume.shape[0] > 0:
        rebuilt.append(volume[-1])

    if not rebuilt:
        return volume, []

    repaired = np.stack(rebuilt, axis=0).astype(np.float32)
    warning = (
        "Missing slices were estimated with linear interpolation to maintain volumetric continuity."
    )
    return repaired, [warning]


def _resample_volume(
    volume: np.ndarray,
    source_spacing: Tuple[float, float, float],
    target_spacing: Tuple[float, float, float],
) -> tuple[np.ndarray, tuple[float, float, float]]:
    zoom_factors = [
        source_spacing[axis] / max(target_spacing[axis], 1e-6)
        for axis in range(3)
    ]

    resampled = zoom(volume, zoom=zoom_factors, order=1)
    spacing = tuple(float(value) for value in target_spacing)
    return resampled.astype(np.float32), spacing
