import { resolveApiUrl } from '../api';

const LABELS = {
  axial: 'Axial',
  coronal: 'Coronal',
  sagittal: 'Sagittal',
};

function SliceViewer({ slicePreviews }) {
  const entries = Object.entries(slicePreviews || {});

  return (
    <section className="panel">
      <div className="panel-header">
        <h2>Slice Viewer</h2>
        <p>Reference planes extracted from the processed volume.</p>
      </div>

      {entries.length === 0 ? (
        <p>No slice preview images available.</p>
      ) : (
        <div className="slice-grid">
          {entries.map(([name, pathValue]) => (
            <figure key={name} className="slice-card">
              <img src={resolveApiUrl(pathValue)} alt={`${name} slice`} />
              <figcaption>{LABELS[name] || name}</figcaption>
            </figure>
          ))}
        </div>
      )}
    </section>
  );
}

export default SliceViewer;
