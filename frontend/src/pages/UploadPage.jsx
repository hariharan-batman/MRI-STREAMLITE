import { useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { API_BASE_URL, uploadScan } from '../api';

const SUPPORTED_SCAN_SUFFIXES = [
  '.dcm',
  '.ima',
  '.dicom',
  '.zip',
  '.nii',
  '.nii.gz',
  '.jpg',
  '.jpeg',
  '.png',
  '.bmp',
  '.tif',
  '.tiff',
];

function isSupportedScanFile(fileName) {
  const normalized = (fileName || '').toLowerCase();
  if (!normalized) {
    return false;
  }

  if (!normalized.includes('.')) {
    return true;
  }

  return SUPPORTED_SCAN_SUFFIXES.some((suffix) => normalized.endsWith(suffix));
}

function UploadPage() {
  const navigate = useNavigate();
  const directoryInputRef = useRef(null);

  const [scanFiles, setScanFiles] = useState([]);
  const [previewFile, setPreviewFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [uploadSummary, setUploadSummary] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const input = directoryInputRef.current;
    if (input) {
      input.setAttribute('webkitdirectory', '');
      input.setAttribute('directory', '');
    }
  }, []);

  useEffect(() => {
    if (!previewFile) {
      setPreviewUrl(null);
      return undefined;
    }

    const objectUrl = URL.createObjectURL(previewFile);
    setPreviewUrl(objectUrl);

    return () => {
      URL.revokeObjectURL(objectUrl);
    };
  }, [previewFile]);

  const scanSelectionLabel = useMemo(() => {
    if (!scanFiles.length) {
      return 'No scan file selected';
    }
    if (scanFiles.length === 1) {
      return scanFiles[0].name;
    }
    return `${scanFiles.length} scan files selected`;
  }, [scanFiles]);

  const handleScanSelection = (event) => {
    const files = Array.from(event.target.files || []);
    setScanFiles(files);
    setUploadSummary(null);
    setError('');
  };

  const handlePreviewSelection = (event) => {
    const [file] = Array.from(event.target.files || []);
    setPreviewFile(file || null);
  };

  const submitUpload = async (event) => {
    event.preventDefault();
    setError('');

    if (!scanFiles.length) {
      setError('Select DICOM, NIfTI, ZIP, or JPG/PNG slices before uploading.');
      return;
    }

    const invalidFiles = scanFiles.filter((file) => !isSupportedScanFile(file.name));
    if (invalidFiles.length > 0) {
      const names = invalidFiles.map((file) => file.name).join(', ');
      setError(`Unsupported scan file: ${names}. Use DICOM, ZIP, NIfTI, or JPG/PNG slices.`);
      return;
    }

    try {
      setIsUploading(true);
      const response = await uploadScan({ scanFiles, previewFile });
      setUploadSummary(response);
      navigate(`/processing/${response.upload_id}`, {
        state: { upload: response },
      });
    } catch (requestError) {
      let message =
        requestError?.response?.data?.detail ||
        requestError?.message ||
        'Upload failed. Please verify your file format.';

      if (!requestError?.response) {
        message = `Cannot reach backend at ${API_BASE_URL}. Confirm FastAPI is running.`;
      }

      setError(message);
    } finally {
      setIsUploading(false);
    }
  };

  return (
    <section className="panel upload-panel">
      <div className="panel-header">
        <h2>Upload MRI Scan</h2>
        <p>Supports DICOM folder/file, ZIP, NIfTI, and JPG/PNG brain slice stacks.</p>
      </div>

      <form className="upload-form" onSubmit={submitUpload}>
        <div className="upload-grid">
          <label className="file-card">
            <span>Scan Input (file or multiple files)</span>
            <input
              type="file"
              multiple
              accept=".dcm,.ima,.dicom,.zip,.nii,.nii.gz,.jpg,.jpeg,.png,.bmp,.tif,.tiff"
              onChange={handleScanSelection}
            />
          </label>

          <label className="file-card">
            <span>DICOM or Image Folder (slices only)</span>
            <input ref={directoryInputRef} type="file" multiple onChange={handleScanSelection} />
          </label>

          <label className="file-card">
            <span>Optional Preview (PNG/JPG)</span>
            <input type="file" accept=".png,.jpg,.jpeg" onChange={handlePreviewSelection} />
          </label>
        </div>

        <div className="selection-row">
          <p>{scanSelectionLabel}</p>
          {previewUrl && <img src={previewUrl} alt="preview" className="preview-thumb" />}
        </div>

        {error && <p className="status-error">{error}</p>}

        <button className="primary-button" type="submit" disabled={isUploading}>
          {isUploading ? 'Uploading...' : 'Upload and Continue'}
        </button>
      </form>

      {uploadSummary && (
        <div className="summary-grid">
          <div>
            <span>Modality</span>
            <strong>{uploadSummary.modality}</strong>
          </div>
          <div>
            <span>Slice Count</span>
            <strong>{uploadSummary.slice_count}</strong>
          </div>
          <div>
            <span>Orientation</span>
            <strong>{uploadSummary.orientation}</strong>
          </div>
          <div>
            <span>Scan Quality</span>
            <strong>{uploadSummary.scan_quality}</strong>
          </div>
        </div>
      )}
    </section>
  );
}

export default UploadPage;
