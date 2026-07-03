import axios from 'axios';

const DEFAULT_API_BASE_URL =
  typeof window !== 'undefined'
    ? `http://${window.location.hostname || '127.0.0.1'}:8000`
    : 'http://127.0.0.1:8000';

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || DEFAULT_API_BASE_URL).replace(
  /\/+$/,
  ''
);

const api = axios.create({
  baseURL: API_BASE_URL,
});

export async function uploadScan({ scanFiles, previewFile }) {
  const formData = new FormData();
  scanFiles.forEach((file) => {
    formData.append('files', file);
  });

  if (previewFile) {
    formData.append('preview', previewFile);
  }

  // Let axios/browser set multipart boundaries automatically.
  const response = await api.post('/upload', formData);

  return response.data;
}

export async function processScan(uploadId) {
  const response = await api.post('/process', {
    upload_id: uploadId,
    run_segmentation: true,
    enable_heuristic_segmentation: true,
  });
  return response.data;
}

export async function fetchResult(uploadId) {
  const response = await api.get('/result', {
    params: { upload_id: uploadId },
  });
  return response.data;
}

export function resolveApiUrl(pathValue) {
  if (!pathValue) {
    return null;
  }
  if (pathValue.startsWith('http://') || pathValue.startsWith('https://')) {
    return pathValue;
  }
  return `${API_BASE_URL}${pathValue}`;
}
