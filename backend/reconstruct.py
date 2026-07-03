from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import pyvista as pv
except Exception:
    pv = None


def reconstruct_volume(
    volume: np.ndarray,
    mask: Optional[np.ndarray],
    spacing: Tuple[float, float, float],
    output_dir: str | Path,
    job_id: str,
) -> Dict[str, Any]:
    output_root = Path(output_dir) / job_id
    output_root.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []
    slice_paths = _save_slice_previews(volume, output_root)

    brain_mesh_path: Optional[Path] = None
    mask_mesh_path: Optional[Path] = None
    render_path: Optional[Path] = None

    annotation_points = _derive_annotation_points(mask, spacing)

    if pv is None:
        warnings.append("PyVista/VTK is unavailable; returned slice previews without interactive mesh files.")
        return {
            "brain_mesh_path": None,
            "mask_mesh_path": None,
            "render_path": None,
            "slice_paths": slice_paths,
            "annotation_points": annotation_points,
            "warnings": warnings,
        }

    try:
        brain_mesh = _build_surface_mesh(volume, spacing, iso_value=0.35)
        brain_mesh_path = output_root / "brain_mesh.stl"
        brain_mesh.save(str(brain_mesh_path))
    except Exception as exc:
        warnings.append(f"Unable to build brain mesh: {exc}")
        brain_mesh = None

    if mask is not None and np.any(mask):
        try:
            mask_mesh = _build_surface_mesh(mask.astype(np.float32), spacing, iso_value=0.5)
            mask_mesh_path = output_root / "mask_mesh.stl"
            mask_mesh.save(str(mask_mesh_path))
        except Exception as exc:
            warnings.append(f"Unable to build mask mesh: {exc}")
            mask_mesh = None
    else:
        mask_mesh = None

    if brain_mesh is not None:
        try:
            render_path = output_root / "render.png"
            _render_preview(brain_mesh, mask_mesh, annotation_points, render_path)
        except Exception as exc:
            warnings.append(f"Unable to generate rendered preview image: {exc}")

    return {
        "brain_mesh_path": brain_mesh_path,
        "mask_mesh_path": mask_mesh_path,
        "render_path": render_path,
        "slice_paths": slice_paths,
        "annotation_points": annotation_points,
        "warnings": warnings,
    }


def _build_surface_mesh(
    volume: np.ndarray,
    spacing: Tuple[float, float, float],
    iso_value: float,
):
    grid = pv.ImageData(dimensions=volume.shape)
    grid.spacing = (float(spacing[2]), float(spacing[1]), float(spacing[0]))
    grid.origin = (0.0, 0.0, 0.0)
    grid.point_data["values"] = volume.flatten(order="F")

    mesh = grid.contour(isosurfaces=[float(iso_value)], scalars="values")
    if mesh.n_points == 0:
        raise ValueError("Marching cubes produced an empty mesh.")

    return mesh.triangulate().clean().smooth(n_iter=40, relaxation_factor=0.08)


def _render_preview(brain_mesh, mask_mesh, annotations: list[dict[str, Any]], render_path: Path) -> None:
    plotter = pv.Plotter(off_screen=True, window_size=(1320, 940))
    plotter.set_background("#0A1118", top="#1B2635")

    key_light = pv.Light(position=(250, 200, 220), focal_point=(0, 0, 0), intensity=0.9)
    fill_light = pv.Light(position=(-220, -160, 180), focal_point=(0, 0, 0), intensity=0.5)
    rim_light = pv.Light(position=(0, 280, -200), focal_point=(0, 0, 0), intensity=0.35)
    plotter.add_light(key_light)
    plotter.add_light(fill_light)
    plotter.add_light(rim_light)

    plotter.add_mesh(
        brain_mesh,
        color="#D2D8DE",
        smooth_shading=True,
        specular=0.5,
        diffuse=0.75,
        ambient=0.2,
        opacity=1.0,
    )

    if mask_mesh is not None and mask_mesh.n_points > 0:
        plotter.add_mesh(
            mask_mesh,
            color="#FF5C69",
            smooth_shading=True,
            specular=0.2,
            opacity=0.45,
        )

    for annotation in annotations:
        start = np.asarray(annotation["start"], dtype=float)
        end = np.asarray(annotation["end"], dtype=float)
        direction = end - start
        magnitude = float(np.linalg.norm(direction))
        if magnitude > 0:
            plotter.add_arrows(start[None, :], direction[None, :], mag=1.0, color="#FFB14A")

    plotter.camera.zoom(1.25)
    plotter.show(screenshot=str(render_path), auto_close=True)


def _save_slice_previews(volume: np.ndarray, output_root: Path) -> Dict[str, str]:
    z_mid = int(volume.shape[0] // 2)
    y_mid = int(volume.shape[1] // 2)
    x_mid = int(volume.shape[2] // 2)

    views = {
        "axial": np.rot90(volume[z_mid, :, :]),
        "coronal": np.rot90(volume[:, y_mid, :]),
        "sagittal": np.rot90(volume[:, :, x_mid]),
    }

    paths: Dict[str, str] = {}
    for name, image in views.items():
        file_path = output_root / f"{name}.png"
        plt.imsave(str(file_path), image, cmap="gray")
        paths[name] = str(file_path)

    return paths


def _derive_annotation_points(
    mask: Optional[np.ndarray], spacing: Tuple[float, float, float]
) -> list[dict[str, Any]]:
    if mask is None or not np.any(mask):
        return []

    coordinates = np.argwhere(mask > 0)
    center_zyx = coordinates.mean(axis=0)
    min_zyx = coordinates.min(axis=0)
    max_zyx = coordinates.max(axis=0)

    extent = max_zyx - min_zyx
    start_zyx = center_zyx + np.array([max(8.0, extent[0] * 0.6), 0.0, extent[2] * 0.5])

    def to_xyz(point_zyx: np.ndarray) -> list[float]:
        z, y, x = point_zyx
        return [float(x * spacing[2]), float(y * spacing[1]), float(z * spacing[0])]

    return [
        {
            "label": "suspicious region",
            "start": to_xyz(start_zyx),
            "end": to_xyz(center_zyx),
        }
    ]
