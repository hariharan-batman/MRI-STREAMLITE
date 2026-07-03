from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple
import re
import tempfile
import zipfile

import cv2
import nibabel as nib
import numpy as np
import pydicom
from pydicom.dataset import Dataset

DICOM_EXTENSIONS = {".dcm", ".ima", ".dicom"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class ScanMetadata:
    modality: str = "Unknown"
    source_type: str = "unknown"
    slice_count: int = 0
    orientation: str = "unknown"
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    missing_slices: int = 0
    missing_intervals: List[Dict[str, int]] | None = None
    scan_quality: str = "unknown"
    warnings: List[str] | None = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["spacing"] = [float(value) for value in self.spacing]
        data["missing_intervals"] = self.missing_intervals or []
        data["warnings"] = self.warnings or []
        return data


def load_scan(input_path: str | Path) -> tuple[np.ndarray, Dict[str, Any]]:
    path = Path(input_path)
    if not path.exists():
        raise ValueError(f"Input path does not exist: {path}")

    if path.is_dir():
        return _load_directory(path)

    lower_name = path.name.lower()
    if lower_name.endswith(".zip"):
        with tempfile.TemporaryDirectory() as temp_dir:
            with zipfile.ZipFile(path, "r") as zip_ref:
                zip_ref.extractall(temp_dir)
            volume, metadata = _load_directory(Path(temp_dir))
            if metadata.get("source_type") == "dicom_dir":
                metadata["source_type"] = "zip_dicom"
            elif metadata.get("source_type") == "image_dir":
                metadata["source_type"] = "zip_image"
            return volume, metadata

    if _is_nifti_path(path):
        return _load_nifti(path)

    if _is_probably_dicom(path):
        return _load_single_dicom(path)

    if _is_image_path(path):
        return _load_single_image(path)

    raise ValueError(
        "Unsupported input file. Provide DICOM, NIfTI (.nii/.nii.gz), ZIP, or JPG/PNG slices."
    )


def _load_directory(root: Path) -> tuple[np.ndarray, Dict[str, Any]]:
    try:
        return _load_dicom_series(root)
    except ValueError:
        return _load_image_series(root)


def _load_image_series(root: Path) -> tuple[np.ndarray, Dict[str, Any]]:
    image_paths = sorted(
        [path for path in root.rglob("*") if path.is_file() and _is_image_path(path)],
        key=_image_sort_key,
    )

    if not image_paths:
        raise ValueError("No supported DICOM or image slices were found in the selected folder.")

    warnings: list[str] = []
    slices = [_read_grayscale_image(path) for path in image_paths]
    slices, shape_warning = _pad_image_slices(slices)
    if shape_warning:
        warnings.append(shape_warning)

    volume = np.stack(slices, axis=0).astype(np.float32)
    if volume.shape[0] == 1:
        volume = _expand_single_slice_volume(volume[0], depth=48)
        warnings.append(
            "Single 2D image was expanded into a pseudo-volume for 3D visualization only."
        )

    quality = _estimate_scan_quality(volume, 0)
    if quality == "low":
        warnings.append("Image contrast appears limited; the reconstructed surface may be coarse.")

    metadata = ScanMetadata(
        modality="MRI",
        source_type="image_dir",
        slice_count=int(volume.shape[0]),
        orientation="axial",
        spacing=(1.0, 1.0, 1.0),
        missing_slices=0,
        missing_intervals=[],
        scan_quality=quality,
        warnings=warnings,
    ).to_dict()

    return volume, metadata


def _load_single_image(path: Path) -> tuple[np.ndarray, Dict[str, Any]]:
    image = _read_grayscale_image(path)
    volume = _expand_single_slice_volume(image, depth=48)

    warnings = [
        "Single image input detected; generated pseudo-depth for visualization only.",
    ]

    metadata = ScanMetadata(
        modality="MRI",
        source_type="single_image",
        slice_count=int(volume.shape[0]),
        orientation="axial",
        spacing=(1.0, 1.0, 1.0),
        missing_slices=0,
        missing_intervals=[],
        scan_quality=_estimate_scan_quality(volume, 0),
        warnings=warnings,
    ).to_dict()

    return volume, metadata


def _read_grayscale_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unable to read image file: {path.name}")
    return image.astype(np.float32)


def _pad_image_slices(slices: list[np.ndarray]) -> tuple[list[np.ndarray], str | None]:
    if not slices:
        return slices, None

    heights = [int(item.shape[0]) for item in slices]
    widths = [int(item.shape[1]) for item in slices]
    max_height = max(heights)
    max_width = max(widths)

    if all(height == max_height for height in heights) and all(width == max_width for width in widths):
        return slices, None

    padded_slices: list[np.ndarray] = []
    for image in slices:
        height, width = image.shape
        pad_y = max_height - height
        pad_x = max_width - width

        top = pad_y // 2
        bottom = pad_y - top
        left = pad_x // 2
        right = pad_x - left

        padded_slices.append(np.pad(image, ((top, bottom), (left, right)), mode="edge"))

    warning = (
        "Input image slices had mixed dimensions; slices were edge-padded to preserve anatomy without scaling."
    )
    return padded_slices, warning


def _expand_single_slice_volume(image: np.ndarray, depth: int = 48) -> np.ndarray:
    normalized = image.astype(np.float32)
    if normalized.max() > 0:
        normalized = normalized / normalized.max()

    indices = np.linspace(0.0, 1.0, depth)
    profile = 0.86 + 0.18 * np.sin(np.pi * indices)

    volume = np.stack([normalized * scale for scale in profile], axis=0)
    return volume.astype(np.float32)


def _image_sort_key(path: Path) -> tuple[tuple[int, Any], ...]:
    tokens = re.split(r"(\d+)", path.name.lower())
    key: list[tuple[int, Any]] = []
    for token in tokens:
        if token.isdigit():
            key.append((0, int(token)))
        else:
            key.append((1, token))
    return tuple(key)


def _load_nifti(path: Path) -> tuple[np.ndarray, Dict[str, Any]]:
    image = nib.load(str(path))
    data = np.asarray(image.get_fdata(dtype=np.float32))
    if data.ndim > 3:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError("NIfTI volume must be 3D or 4D.")

    # Convert to z-y-x ordering to match DICOM-derived volumes.
    volume = np.moveaxis(data, -1, 0).astype(np.float32)

    zooms = image.header.get_zooms()[:3]
    spacing = (
        float(zooms[2]) if len(zooms) > 2 else 1.0,
        float(zooms[1]) if len(zooms) > 1 else 1.0,
        float(zooms[0]) if len(zooms) > 0 else 1.0,
    )

    orientation_codes = nib.orientations.aff2axcodes(image.affine)
    orientation = "".join(orientation_codes) if orientation_codes else "unknown"

    metadata = ScanMetadata(
        modality="MRI",
        source_type="nifti",
        slice_count=int(volume.shape[0]),
        orientation=orientation,
        spacing=spacing,
        missing_slices=0,
        missing_intervals=[],
        scan_quality=_estimate_scan_quality(volume, 0),
        warnings=[],
    ).to_dict()

    return volume, metadata


def _load_single_dicom(path: Path) -> tuple[np.ndarray, Dict[str, Any]]:
    dataset = pydicom.dcmread(str(path), force=True)
    if not hasattr(dataset, "PixelData"):
        raise ValueError("DICOM file has no pixel data.")

    pixel_data = dataset.pixel_array.astype(np.float32)
    if pixel_data.ndim == 2:
        volume = pixel_data[np.newaxis, ...]
    elif pixel_data.ndim == 3:
        volume = pixel_data
    else:
        raise ValueError("Unsupported DICOM pixel dimensions.")

    spacing = _extract_spacing(dataset)
    orientation = _infer_orientation(dataset)
    modality = _normalize_modality(getattr(dataset, "Modality", "Unknown"))

    metadata = ScanMetadata(
        modality=modality,
        source_type="single_dicom",
        slice_count=int(volume.shape[0]),
        orientation=orientation,
        spacing=spacing,
        missing_slices=0,
        missing_intervals=[],
        scan_quality=_estimate_scan_quality(volume, 0),
        warnings=[],
    ).to_dict()

    return volume, metadata


def _load_dicom_series(root: Path) -> tuple[np.ndarray, Dict[str, Any]]:
    records: list[tuple[Path, Dataset, np.ndarray]] = []
    warnings: list[str] = []

    for file_path in sorted(root.rglob("*")):
        if not file_path.is_file():
            continue
        try:
            dataset = pydicom.dcmread(str(file_path), force=True)
        except Exception:
            continue
        if not hasattr(dataset, "PixelData"):
            continue

        pixels = dataset.pixel_array.astype(np.float32)
        if pixels.ndim != 2:
            # Typical MR slices are 2D; skip non-slice datasets.
            continue

        records.append((file_path, dataset, pixels))

    if not records:
        raise ValueError("No valid DICOM slices with pixel data were found.")

    records.sort(key=_dicom_sort_key)
    volume = np.stack([record[2] for record in records], axis=0)

    missing_intervals = _estimate_missing_intervals(records)
    missing_count = sum(item["count"] for item in missing_intervals)
    if missing_count > 0:
        warnings.append(f"Detected {missing_count} potentially missing slice(s); interpolation may be applied.")

    first_dataset = records[0][1]
    modality = _normalize_modality(getattr(first_dataset, "Modality", "Unknown"))
    spacing = _extract_spacing(first_dataset, records)
    orientation = _infer_orientation(first_dataset)

    quality = _estimate_scan_quality(volume, missing_count)
    if quality == "low":
        warnings.append("Scan quality appears low; 3D reconstruction may be less reliable.")
    if volume.shape[0] < 20:
        warnings.append("Low slice count detected; volumetric continuity may be limited.")

    metadata = ScanMetadata(
        modality=modality,
        source_type="dicom_dir",
        slice_count=int(volume.shape[0]),
        orientation=orientation,
        spacing=spacing,
        missing_slices=missing_count,
        missing_intervals=missing_intervals,
        scan_quality=quality,
        warnings=warnings,
    ).to_dict()

    return volume, metadata


def _estimate_missing_intervals(records: list[tuple[Path, Dataset, np.ndarray]]) -> list[Dict[str, int]]:
    intervals: list[Dict[str, int]] = []

    instance_numbers: list[int | None] = []
    for _, dataset, _ in records:
        try:
            instance_numbers.append(int(getattr(dataset, "InstanceNumber")))
        except Exception:
            instance_numbers.append(None)

    if all(number is not None for number in instance_numbers):
        for index, diff in enumerate(np.diff(instance_numbers)):
            if diff > 1:
                intervals.append({"after_index": index, "count": int(diff - 1)})
        return intervals

    z_positions: list[float] = []
    for _, dataset, _ in records:
        position = getattr(dataset, "ImagePositionPatient", None)
        if position is None or len(position) < 3:
            z_positions.append(np.nan)
        else:
            try:
                z_positions.append(float(position[2]))
            except Exception:
                z_positions.append(np.nan)

    if any(np.isnan(z_positions)):
        return intervals

    diffs = np.abs(np.diff(z_positions))
    non_zero_diffs = diffs[diffs > 1e-6]
    if non_zero_diffs.size == 0:
        return intervals

    baseline = float(np.median(non_zero_diffs))
    if baseline <= 0:
        return intervals

    for index, delta in enumerate(diffs):
        if delta > 1.5 * baseline:
            missing_count = int(round(delta / baseline)) - 1
            if missing_count > 0:
                intervals.append({"after_index": index, "count": missing_count})

    return intervals


def _extract_spacing(
    dataset: Dataset, records: list[tuple[Path, Dataset, np.ndarray]] | None = None
) -> tuple[float, float, float]:
    row_spacing = 1.0
    col_spacing = 1.0

    pixel_spacing = getattr(dataset, "PixelSpacing", None)
    if pixel_spacing is not None and len(pixel_spacing) >= 2:
        row_spacing = float(pixel_spacing[0])
        col_spacing = float(pixel_spacing[1])

    slice_spacing = None
    for attr in ("SpacingBetweenSlices", "SliceThickness"):
        value = getattr(dataset, attr, None)
        if value is not None:
            try:
                slice_spacing = float(value)
                break
            except Exception:
                continue

    if slice_spacing is None and records and len(records) > 1:
        z_positions: list[float] = []
        for _, current_dataset, _ in records:
            position = getattr(current_dataset, "ImagePositionPatient", None)
            if position is None or len(position) < 3:
                z_positions = []
                break
            z_positions.append(float(position[2]))
        if z_positions:
            diffs = np.abs(np.diff(z_positions))
            non_zero_diffs = diffs[diffs > 1e-6]
            if non_zero_diffs.size > 0:
                slice_spacing = float(np.median(non_zero_diffs))

    if slice_spacing is None:
        slice_spacing = 1.0

    return (slice_spacing, row_spacing, col_spacing)


def _infer_orientation(dataset: Dataset) -> str:
    io_patient = getattr(dataset, "ImageOrientationPatient", None)
    if io_patient is None or len(io_patient) < 6:
        return "unknown"

    row = np.asarray(io_patient[:3], dtype=float)
    col = np.asarray(io_patient[3:6], dtype=float)
    normal = np.cross(row, col)

    axis = int(np.argmax(np.abs(normal)))
    if axis == 0:
        return "sagittal"
    if axis == 1:
        return "coronal"
    return "axial"


def _estimate_scan_quality(volume: np.ndarray, missing_count: int) -> str:
    score = 1.0

    slice_count = volume.shape[0]
    if slice_count < 24:
        score -= 0.35

    dynamic_range = float(np.percentile(volume, 99) - np.percentile(volume, 1))
    if dynamic_range < 40:
        score -= 0.2

    if missing_count > 0:
        score -= min(0.3, missing_count / max(slice_count, 1))

    if score >= 0.75:
        return "high"
    if score >= 0.5:
        return "moderate"
    return "low"


def _normalize_modality(modality: str) -> str:
    modality = (modality or "").upper()
    if modality == "MR":
        return "MRI"
    return modality or "Unknown"


def _dicom_sort_key(record: tuple[Path, Dataset, np.ndarray]) -> tuple[int, float]:
    dataset = record[1]

    position = getattr(dataset, "ImagePositionPatient", None)
    if position is not None and len(position) >= 3:
        return (0, float(position[2]))

    slice_location = getattr(dataset, "SliceLocation", None)
    if slice_location is not None:
        return (1, float(slice_location))

    instance = getattr(dataset, "InstanceNumber", None)
    if instance is not None:
        return (2, float(instance))

    return (3, 0.0)


def _is_nifti_path(path: Path) -> bool:
    lower = path.name.lower()
    return lower.endswith(".nii") or lower.endswith(".nii.gz")


def _is_image_path(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _is_probably_dicom(path: Path) -> bool:
    if path.suffix.lower() in DICOM_EXTENSIONS:
        return True

    try:
        with path.open("rb") as handle:
            header = handle.read(132)
        return len(header) >= 132 and header[128:132] == b"DICM"
    except Exception:
        return False
