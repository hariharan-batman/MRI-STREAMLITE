import { useEffect, useMemo, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { processScan } from '../api';

const STEPS = [
  'Reading MRI metadata and sorting slices',
  'Normalizing intensities and resampling volume',
  'Running segmentation (model or heuristic fallback)',
  'Extracting surfaces for 3D reconstruction',
  'Preparing report and visualization assets',
];

function ProcessingPage() {
  const { uploadId } = useParams();
  const navigate = useNavigate();

  const [error, setError] = useState('');
  const [activeStep, setActiveStep] = useState(0);

  useEffect(() => {
    const timer = window.setInterval(() => {
      setActiveStep((current) => Math.min(current + 1, STEPS.length - 1));
    }, 1300);

    return () => {
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    let cancelled = false;

    async function runPipeline() {
      try {
        const result = await processScan(uploadId);
        if (!cancelled) {
          navigate(`/result/${uploadId}`, { replace: true, state: { result } });
        }
      } catch (requestError) {
        if (!cancelled) {
          const message =
            requestError?.response?.data?.detail ||
            requestError?.message ||
            'Processing failed.';
          setError(message);
        }
      }
    }

    runPipeline();

    return () => {
      cancelled = true;
    };
  }, [navigate, uploadId]);

  const percent = useMemo(
    () => Math.round(((activeStep + 1) / STEPS.length) * 100),
    [activeStep]
  );

  if (error) {
    return (
      <section className="panel processing-panel">
        <h2>Processing Error</h2>
        <p className="status-error">{error}</p>
        <button className="primary-button" onClick={() => navigate('/')} type="button">
          Back to Upload
        </button>
      </section>
    );
  }

  return (
    <section className="panel processing-panel">
      <div className="panel-header">
        <h2>Reconstructing 3D Brain Model</h2>
        <p>Upload ID: {uploadId}</p>
      </div>

      <div className="progress-wrap">
        <div className="progress-bar">
          <span style={{ width: `${percent}%` }} />
        </div>
        <strong>{percent}%</strong>
      </div>

      <ul className="step-list">
        {STEPS.map((step, index) => (
          <li
            key={step}
            className={
              index === activeStep ? 'step-active' : index < activeStep ? 'step-done' : ''
            }
          >
            {step}
          </li>
        ))}
      </ul>
    </section>
  );
}

export default ProcessingPage;
