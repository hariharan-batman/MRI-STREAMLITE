# MedVision: MRI Brain to 3D Reconstruction (Prototype)

Prototype full-stack application for MRI ingestion, volume preprocessing, optional abnormality segmentation, 3D reconstruction, and structured reporting.

## Important Safety Note
This project is a software prototype and is **not** a medical diagnostic system.
All findings are non-diagnostic and require qualified expert review.

## Implemented Features
- Upload support for DICOM file, DICOM folder/multi-file upload, ZIP of DICOM, NIfTI (`.nii`, `.nii.gz`), and JPG/PNG brain image slices
- Metadata extraction and scan checks:
  - modality
  - slice count
  - orientation
  - possible missing slices
  - scan quality estimate
- Pipeline stages:
  - slice ordering
  - intensity normalization
  - optional interpolation for missing slices
  - optional spacing resampling
  - segmentation via:
    - PyTorch model if present in `models/`
    - heuristic fallback when no model exists
- 3D reconstruction using PyVista/VTK:
  - marching cubes extraction
  - mesh smoothing
  - mask overlay mesh (if available)
  - annotation arrow points
  - rendered preview image
- Frontend pages:
  - upload page
  - processing page
  - result page with Three.js viewer
  - report section with JSON download

## Project Structure

```
backend/
  main.py
  dicom_loader.py
  preprocess.py
  segment.py
  reconstruct.py
  report.py
frontend/
  package.json
  src/
models/
data/
outputs/
requirements.txt
README.md
```

## Backend Setup (FastAPI)

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run backend server:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

4. Open API docs:
- http://localhost:8000/docs

## Frontend Setup (React + Three.js)

1. Install Node dependencies:

```bash
cd frontend
npm install
```

2. Configure frontend API base URL:

```bash
copy .env.example .env
```

3. Run frontend:

```bash
npm run dev
```

4. Open app:
- http://localhost:5173

## Optional Segmentation Model

If you have a trained model, place one of the following files in `models/`:
- `brain_abnormality_model.pt`
- `brain_abnormality_model.pth`
- `segmentation_model.pt`
- `segmentation_model.pth`

If no model exists, the pipeline safely continues and may use a low-confidence heuristic region proposal.

## API Endpoints

### POST `/upload`
Accepts MRI scan input and stores prepared volume cache.

### POST `/process`
Runs preprocessing, optional segmentation, reconstruction, and report generation.

### GET `/result?upload_id=<id>`
Returns final structured result for the specified upload id.

## Response Schema (Prototype)

```json
{
  "status": "success",
  "modality": "MRI",
  "organ": "brain",
  "finding": "Suspicious region detected (heuristic, non-diagnostic)",
  "confidence": 0.52,
  "warnings": [
    "Prototype output only; confidence is moderate and requires expert review."
  ],
  "render_3d": "/outputs/<upload_id>/render.png",
  "mask_available": true
}
```

## Sample Output
See `outputs/sample_result.json` for an example full response payload.

## Notes
- Incomplete scans continue with warnings where possible.
- Invalid formats return explicit API errors.
- If segmentation is unavailable, reconstruction still proceeds.
- For JPG/PNG-only inputs, segmentation is skipped and the app focuses on 3D structure rendering.
- Three.js viewer supports rotate, zoom, and pan controls.
