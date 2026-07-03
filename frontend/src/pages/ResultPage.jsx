import { useEffect, useMemo, useState } from 'react';
import { useLocation, useNavigate, useParams } from 'react-router-dom';
import BrainViewer from '../components/BrainViewer';
import ReportSection from '../components/ReportSection';
import SliceViewer from '../components/SliceViewer';
import { fetchResult } from '../api';

function ResultPage() {
  const { uploadId } = useParams();
  const navigate = useNavigate();
  const location = useLocation();

  const [result, setResult] = useState(location.state?.result || null);
  const [showMask, setShowMask] = useState(true);
  const [loading, setLoading] = useState(!location.state?.result);
  const [error, setError] = useState('');

  useEffect(() => {
    if (result) {
      return;
    }

    let cancelled = false;

    async function loadResult() {
      try {
        setLoading(true);
        const response = await fetchResult(uploadId);
        if (!cancelled) {
          setResult(response);
        }
      } catch (requestError) {
        if (!cancelled) {
          const message =
            requestError?.response?.data?.detail ||
            requestError?.message ||
            'Could not fetch result.';
          setError(message);
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    loadResult();

    return () => {
      cancelled = true;
    };
  }, [result, uploadId]);

  const confidencePercent = useMemo(() => {
    if (!result) {
      return 0;
    }
    return Math.round((Number(result.confidence || 0) || 0) * 100);
  }, [result]);

  if (loading) {
    return (
      <section className="panel">
        <h2>Loading Result</h2>
        <p>Fetching processed output...</p>
      </section>
    );
  }

  if (error) {
    return (
      <section className="panel">
        <h2>Result Unavailable</h2>
        <p className="status-error">{error}</p>
        <button className="primary-button" onClick={() => navigate('/')} type="button">
          Start New Upload
        </button>
      </section>
    );
  }

  return (
    <div className="result-layout">
      <section className="panel viewer-panel">
        <div className="panel-header viewer-head">
          <div>
            <h2>3D Reconstruction</h2>
            <p>{result.finding || 'No suspicious region highlighted'}</p>
          </div>
          <label className="toggle-wrap">
            <input
              type="checkbox"
              checked={showMask}
              onChange={(event) => setShowMask(event.target.checked)}
            />
            Overlay Mask
          </label>
        </div>

        <BrainViewer
          brainMeshUrl={result.brain_mesh}
          maskMeshUrl={showMask ? result.mask_mesh : null}
          renderImageUrl={result.render_3d}
          annotations={result.annotation_points || []}
          showMask={showMask}
        />
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2>Scan Summary</h2>
          <p>Modality: {result.modality} | Organ: {result.organ}</p>
        </div>

        <div className="confidence-block">
          <div className="confidence-label-row">
            <span>Confidence</span>
            <strong>{confidencePercent}%</strong>
          </div>
          <div className="progress-bar">
            <span style={{ width: `${confidencePercent}%` }} />
          </div>
          <p className="confidence-note">Confidence is non-diagnostic and requires expert review.</p>
        </div>

        {Array.isArray(result.warnings) && result.warnings.length > 0 && (
          <ul className="warning-list">
            {result.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        )}
      </section>

      <SliceViewer slicePreviews={result.slice_previews} />
      <ReportSection result={result} />
    </div>
  );
}

export default ResultPage;
