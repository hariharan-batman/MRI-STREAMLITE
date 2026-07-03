import { Navigate, Route, Routes } from 'react-router-dom';
import UploadPage from './pages/UploadPage';
import ProcessingPage from './pages/ProcessingPage';
import ResultPage from './pages/ResultPage';

function App() {
  return (
    <div className="app-frame">
      <header className="topbar">
        <div className="brand-wrap">
          <h1>MedVision</h1>
          <p>MRI Brain 3D Reconstruction Prototype</p>
        </div>
      </header>

      <main className="content-shell">
        <Routes>
          <Route path="/" element={<UploadPage />} />
          <Route path="/processing/:uploadId" element={<ProcessingPage />} />
          <Route path="/result/:uploadId" element={<ResultPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  );
}

export default App;
