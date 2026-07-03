from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import shutil
import uuid

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.dicom_loader import load_scan
from backend.preprocess import preprocess_volume
from backend.reconstruct import reconstruct_volume
from backend.report import generate_report
from backend.segment import run_segmentation

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
WORK_DIR = DATA_DIR / "work"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

for directory in (UPLOADS_DIR, WORK_DIR, OUTPUTS_DIR, MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="MedVision MRI Brain Reconstruction API",
    description="Prototype pipeline for MRI loading, optional segmentation, and 3D reconstruction.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount("/data", StaticFiles(directory=str(DATA_DIR)), name="data")


class ProcessRequest(BaseModel):
    upload_id: str = Field(..., description="Upload identifier from /upload")
    run_segmentation: bool = Field(default=True)
    enable_heuristic_segmentation: bool = Field(default=True)


UPLOAD_REGISTRY: Dict[str, Dict[str, Any]] = {}
RESULT_REGISTRY: Dict[str, Dict[str, Any]] = {}
LATEST_UPLOAD_ID: Optional[str] = None


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "status": "ok",
        "name": "MedVision MRI Prototype",
        "endpoints": ["POST /upload", "POST /process", "GET /result"],
    }


@app.post("/upload")
async def upload_scan(
    file: UploadFile | None = File(default=None),
    files: List[UploadFile] | None = File(default=None),
    preview: UploadFile | None = File(default=None),
) -> Dict[str, Any]:
    incoming_files: list[UploadFile] = []

    if files:
        incoming_files.extend([item for item in files if item and item.filename])
    if file and file.filename:
        incoming_files.append(file)

    if not incoming_files:
        raise HTTPException(
            status_code=400,
            detail="No scan file provided. Upload DICOM, NIfTI, ZIP, or JPG/PNG slices.",
        )

    upload_id = uuid.uuid4().hex
    upload_dir = UPLOADS_DIR / upload_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for index, upload in enumerate(incoming_files):
        safe_name = _safe_filename(upload.filename or f"scan_{index}")
        destination = upload_dir / safe_name
        with destination.open("wb") as buffer:
            shutil.copyfileobj(upload.file, buffer)
        saved_paths.append(destination)

    preview_path: Optional[Path] = None
    if preview and preview.filename:
        safe_name = _safe_filename(preview.filename)
        preview_path = upload_dir / f"preview_{safe_name}"
        with preview_path.open("wb") as buffer:
            shutil.copyfileobj(preview.file, buffer)

    primary_input = saved_paths[0] if len(saved_paths) == 1 else upload_dir

    try:
        volume, metadata = load_scan(primary_input)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to parse scan input: {exc}") from exc

    work_dir = WORK_DIR / upload_id
    work_dir.mkdir(parents=True, exist_ok=True)

    np.save(work_dir / "raw_volume.npy", volume.astype(np.float32))
    (work_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    record = {
        "upload_id": upload_id,
        "primary_input": str(primary_input),
        "upload_dir": str(upload_dir),
        "work_dir": str(work_dir),
        "metadata": metadata,
        "preview_path": str(preview_path) if preview_path else None,
    }

    UPLOAD_REGISTRY[upload_id] = record

    global LATEST_UPLOAD_ID
    LATEST_UPLOAD_ID = upload_id

    return {
        "status": "success",
        "upload_id": upload_id,
        "modality": metadata.get("modality", "Unknown"),
        "slice_count": int(metadata.get("slice_count", 0)),
        "orientation": metadata.get("orientation", "unknown"),
        "scan_quality": metadata.get("scan_quality", "unknown"),
        "warnings": metadata.get("warnings", []),
        "preview_url": _to_public_url(preview_path),
    }


@app.post("/process")
def process_scan(payload: ProcessRequest) -> Dict[str, Any]:
    upload = UPLOAD_REGISTRY.get(payload.upload_id)
    if upload is None:
        raise HTTPException(status_code=404, detail="Upload id not found. Call /upload first.")

    work_dir = Path(upload["work_dir"])
    raw_volume_path = work_dir / "raw_volume.npy"
    metadata_path = work_dir / "metadata.json"

    if not raw_volume_path.exists() or not metadata_path.exists():
        raise HTTPException(status_code=500, detail="Cached upload content is missing.")

    volume = np.load(raw_volume_path).astype(np.float32)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    processed_volume, processed_metadata, preprocess_warnings = preprocess_volume(volume, metadata)

    source_type = str(metadata.get("source_type", ""))
    image_only_sources = {"single_image", "image_dir", "zip_image"}

    if payload.run_segmentation and source_type not in image_only_sources:
        segmentation = run_segmentation(
            processed_volume,
            MODELS_DIR,
            enable_heuristic=payload.enable_heuristic_segmentation,
        )
    elif payload.run_segmentation and source_type in image_only_sources:
        segmentation = {
            "mask": None,
            "finding": "Segmentation skipped for image-only input",
            "confidence": 0.0,
            "mask_available": False,
            "method": "none",
            "warnings": [
                "JPG/PNG input was used for structure visualization; segmentation was skipped.",
            ],
        }
    else:
        segmentation = {
            "mask": None,
            "finding": "Segmentation skipped by request",
            "confidence": 0.0,
            "mask_available": False,
            "method": "none",
            "warnings": ["Segmentation was disabled in request."],
        }

    spacing = tuple(float(value) for value in processed_metadata.get("spacing", [1.0, 1.0, 1.0]))
    reconstruction = reconstruct_volume(
        processed_volume,
        segmentation.get("mask"),
        spacing,
        OUTPUTS_DIR,
        payload.upload_id,
    )

    urls = {
        "render_3d": _to_public_url(_path_or_none(reconstruction.get("render_path"))),
        "brain_mesh": _to_public_url(_path_or_none(reconstruction.get("brain_mesh_path"))),
        "mask_mesh": _to_public_url(_path_or_none(reconstruction.get("mask_mesh_path"))),
        "slice_previews": {
            view: _to_public_url(Path(path_value))
            for view, path_value in reconstruction.get("slice_paths", {}).items()
        },
    }

    warnings: list[str] = []
    for warning in metadata.get("warnings", []):
        if warning not in warnings:
            warnings.append(warning)
    for warning in preprocess_warnings:
        if warning not in warnings:
            warnings.append(warning)
    for warning in segmentation.get("warnings", []):
        if warning not in warnings:
            warnings.append(warning)
    for warning in reconstruction.get("warnings", []):
        if warning not in warnings:
            warnings.append(warning)

    report = generate_report(processed_metadata, segmentation, warnings, urls)
    report["upload_id"] = payload.upload_id
    report["warnings"] = warnings
    report["render_3d"] = urls["render_3d"]
    report["brain_mesh"] = urls["brain_mesh"]
    report["mask_mesh"] = urls["mask_mesh"]
    report["slice_previews"] = urls["slice_previews"]
    report["annotation_points"] = reconstruction.get("annotation_points", [])
    report["mask_available"] = bool(segmentation.get("mask_available", False))

    # Raw mask is not JSON-serializable and should not be exposed directly.
    segmentation.pop("mask", None)
    report["segmentation"] = segmentation

    RESULT_REGISTRY[payload.upload_id] = report

    return report


@app.get("/result")
def get_result(upload_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    target_upload_id = upload_id or LATEST_UPLOAD_ID
    if not target_upload_id:
        raise HTTPException(status_code=404, detail="No uploaded scan found.")

    result = RESULT_REGISTRY.get(target_upload_id)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail="No processed result found for this upload. Call /process first.",
        )

    return result


def _safe_filename(filename: str) -> str:
    raw = Path(filename).name.strip().replace(" ", "_")
    return "".join(char for char in raw if char.isalnum() or char in {"_", ".", "-"}) or "upload.bin"


def _to_public_url(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None

    try:
        relative = path.relative_to(BASE_DIR).as_posix()
        return f"/{relative}"
    except ValueError:
        return None


def _path_or_none(value: Any) -> Optional[Path]:
    if value is None:
        return None
    return Path(value)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
