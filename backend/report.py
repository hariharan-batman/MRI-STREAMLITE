from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict


def generate_report(
    metadata: Dict[str, Any],
    segmentation: Dict[str, Any],
    warnings: list[str],
    urls: Dict[str, Any],
) -> Dict[str, Any]:
    confidence = float(segmentation.get("confidence", 0.0))
    confidence_level = _confidence_level(confidence)

    finding = segmentation.get("finding") or "No suspicious region highlighted"
    if "suspicious" not in finding.lower() and segmentation.get("mask_available"):
        finding = "Suspicious region detected"

    summary = (
        "Prototype analysis completed on MRI brain volume. "
        f"Automated review indicates: {finding.lower()}. "
        f"Confidence {confidence_level}. "
        "This output is non-diagnostic and requires expert review."
    )

    deduped_warnings: list[str] = []
    for warning in warnings:
        if warning not in deduped_warnings:
            deduped_warnings.append(warning)

    report = {
        "status": "success",
        "modality": metadata.get("modality", "MRI"),
        "organ": "brain",
        "finding": finding,
        "confidence": round(confidence, 2),
        "warnings": deduped_warnings,
        "render_3d": urls.get("render_3d"),
        "mask_available": bool(segmentation.get("mask_available", False)),
        "report": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "recommendation": "Requires expert radiology review before any clinical interpretation.",
            "confidence_band": confidence_level,
            "method": segmentation.get("method", "none"),
            "scan_quality": metadata.get("scan_quality", "unknown"),
            "slice_count": metadata.get("slice_count", 0),
            "orientation": metadata.get("orientation", "unknown"),
        },
    }

    return report


def _confidence_level(score: float) -> str:
    if score >= 0.7:
        return "high"
    if score >= 0.4:
        return "moderate"
    if score > 0:
        return "low"
    return "none"
