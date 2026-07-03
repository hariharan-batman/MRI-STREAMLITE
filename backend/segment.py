from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from scipy.ndimage import gaussian_filter, label

try:
    import torch
except Exception:
    torch = None


@dataclass
class SegmentationResult:
    mask: Optional[np.ndarray]
    finding: str
    confidence: float
    mask_available: bool
    method: str
    warnings: list[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mask": self.mask,
            "finding": self.finding,
            "confidence": float(self.confidence),
            "mask_available": bool(self.mask_available),
            "method": self.method,
            "warnings": list(self.warnings),
        }


def run_segmentation(
    volume: np.ndarray,
    model_dir: str | Path,
    enable_heuristic: bool = True,
) -> Dict[str, Any]:
    model_path = _find_model_path(Path(model_dir))

    if model_path and torch is not None:
        try:
            return _segment_with_torch_model(volume, model_path).to_dict()
        except Exception as exc:
            warnings = [f"Model inference failed ({exc}); switched to heuristic highlighting."]
            if enable_heuristic:
                heuristic = _segment_with_heuristic(volume)
                heuristic.warnings = warnings + heuristic.warnings
                return heuristic.to_dict()
            return _empty_result(warnings).to_dict()

    if model_path and torch is None:
        warning = "Model file found but PyTorch is unavailable; segmentation was skipped."
        if enable_heuristic:
            heuristic = _segment_with_heuristic(volume)
            heuristic.warnings.insert(0, warning)
            return heuristic.to_dict()
        return _empty_result([warning]).to_dict()

    if enable_heuristic:
        return _segment_with_heuristic(volume).to_dict()

    return _empty_result(["No segmentation model configured; processing continued without mask."]).to_dict()


def _segment_with_torch_model(volume: np.ndarray, model_path: Path) -> SegmentationResult:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = torch.load(model_path, map_location=device)
    if hasattr(model, "eval"):
        model.eval()

    tensor = torch.from_numpy(volume[None, None]).float().to(device)

    with torch.no_grad():
        output = model(tensor)

    if isinstance(output, dict):
        output = next(iter(output.values()))
    if isinstance(output, (tuple, list)):
        output = output[0]

    probabilities = torch.sigmoid(output).detach().cpu().numpy()

    if probabilities.ndim == 5:
        probabilities = probabilities[0, 0]
    elif probabilities.ndim == 4:
        probabilities = probabilities[0]

    mask = (probabilities > 0.5).astype(np.uint8)
    voxel_count = int(mask.sum())

    if voxel_count == 0:
        confidence = float(np.max(probabilities))
        finding = "No confident suspicious region highlighted by model"
        return SegmentationResult(
            mask=None,
            finding=finding,
            confidence=confidence,
            mask_available=False,
            method="pytorch-model",
            warnings=["Model ran successfully but did not produce a confident lesion mask."],
        )

    confidence = float(np.mean(probabilities[mask > 0]))
    finding = "Suspicious region detected by model (non-diagnostic)"

    return SegmentationResult(
        mask=mask,
        finding=finding,
        confidence=confidence,
        mask_available=True,
        method="pytorch-model",
        warnings=["Automated segmentation is a prototype output and requires expert review."],
    )


def _segment_with_heuristic(volume: np.ndarray) -> SegmentationResult:
    smoothed = gaussian_filter(volume.astype(np.float32), sigma=1.0)

    threshold = float(smoothed.mean() + 2.2 * smoothed.std())
    candidate = smoothed > threshold

    connected, component_count = label(candidate)
    if component_count == 0:
        return SegmentationResult(
            mask=None,
            finding="No suspicious region automatically highlighted",
            confidence=0.0,
            mask_available=False,
            method="heuristic",
            warnings=["No trained model was found; heuristic segmentation did not detect a stable region."],
        )

    minimum_size = max(120, int(volume.size * 0.0004))
    mask = np.zeros_like(volume, dtype=np.uint8)

    for component_id in range(1, component_count + 1):
        component = connected == component_id
        if int(component.sum()) >= minimum_size:
            mask[component] = 1

    if int(mask.sum()) == 0:
        return SegmentationResult(
            mask=None,
            finding="No suspicious region passed heuristic stability thresholds",
            confidence=0.0,
            mask_available=False,
            method="heuristic",
            warnings=["Heuristic candidates were too small/noisy and were discarded."],
        )

    ratio = float(mask.sum()) / float(volume.size)
    confidence = float(min(0.68, max(0.24, 0.22 + np.sqrt(ratio) * 5.0)))

    return SegmentationResult(
        mask=mask,
        finding="Suspicious region detected (heuristic, non-diagnostic)",
        confidence=confidence,
        mask_available=True,
        method="heuristic",
        warnings=[
            "No trained model was provided; this region comes from an intensity-based heuristic.",
            "Prototype output only; confidence is moderate and requires expert review.",
        ],
    )


def _find_model_path(model_dir: Path) -> Optional[Path]:
    if not model_dir.exists():
        return None

    candidates = [
        "brain_abnormality_model.pt",
        "brain_abnormality_model.pth",
        "segmentation_model.pt",
        "segmentation_model.pth",
    ]

    for filename in candidates:
        candidate_path = model_dir / filename
        if candidate_path.exists():
            return candidate_path

    return None


def _empty_result(warnings: list[str]) -> SegmentationResult:
    return SegmentationResult(
        mask=None,
        finding="Segmentation skipped",
        confidence=0.0,
        mask_available=False,
        method="none",
        warnings=warnings,
    )
