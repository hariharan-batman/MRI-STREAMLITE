function ReportSection({ result }) {
  const report = result?.report || {};

  const downloadReport = () => {
    const filename = `medvision_report_${result.upload_id || 'scan'}.json`;
    const blob = new Blob([JSON.stringify(result, null, 2)], {
      type: 'application/json',
    });

    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="panel report-panel">
      <div className="panel-header">
        <h2>Structured Report</h2>
        <p>Prototype output. Not for standalone diagnosis.</p>
      </div>

      <div className="report-grid">
        <div>
          <span>Finding</span>
          <strong>{result.finding}</strong>
        </div>
        <div>
          <span>Confidence Band</span>
          <strong>{report.confidence_band || 'none'}</strong>
        </div>
        <div>
          <span>Scan Quality</span>
          <strong>{report.scan_quality || 'unknown'}</strong>
        </div>
        <div>
          <span>Method</span>
          <strong>{report.method || 'none'}</strong>
        </div>
      </div>

      <p className="report-summary">{report.summary}</p>
      <p className="report-summary">{report.recommendation}</p>

      <button className="primary-button" type="button" onClick={downloadReport}>
        Download Report JSON
      </button>
    </section>
  );
}

export default ReportSection;
