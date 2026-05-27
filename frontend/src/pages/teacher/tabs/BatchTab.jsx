import { useCallback, useEffect, useState } from 'react';
import { api } from '../../../api/client.js';
import { gradingSourceShort } from '../../../constants/gradingEngine.js';

function stepLabel(status, step) {
  if (status === 'graded') return 'Done';
  if (status === 'pending') return 'Queued';
  if (step === 'reading') return 'OCR (TrOCR)';
  if (step === 'analyzing') return 'Style profile (graphology MLP)';
  if (step === 'scoring') return 'Semantic scoring';
  return 'Processing';
}

export default function BatchTab({ examId }) {
  const [files, setFiles] = useState([]);
  const [subs, setSubs] = useState([]);
  const [busy, setBusy] = useState(false);
  const [drag, setDrag] = useState(false);

  const load = useCallback(async () => {
    const { data } = await api.get(`/submissions/exam/${examId}`);
    setSubs(data);
  }, [examId]);

  useEffect(() => {
    load().catch(() => {});
  }, [load]);

  useEffect(() => {
    const t = setInterval(() => {
      if (subs.some((s) => s.status === 'pending' || s.status === 'processing')) load().catch(() => {});
    }, 2000);
    return () => clearInterval(t);
  }, [subs, load]);

  function onDrop(e) {
    e.preventDefault();
    setDrag(false);
    const list = [...e.dataTransfer.files].filter(
      (f) => f.type.startsWith('image/') || f.type === 'application/pdf'
    );
    setFiles((prev) => [...prev, ...list]);
  }

  async function upload(e) {
    e.preventDefault();
    if (!files.length) return;
    setBusy(true);
    try {
      const fd = new FormData();
      fd.append('examId', examId);
      files.forEach((f) => fd.append('files', f));
      await api.post('/submissions/batch', fd);
      setFiles([]);
      await load();
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="stack">
      <section className="panel">
        <h3>Batch upload</h3>
        <p className="muted small">
          Drag and drop handwritten pages (JPG/PNG/PDF). Submissions are assigned to enrolled students in
          round-robin order if you do not send explicit student IDs.
        </p>
        <div
          className={`dropzone ${drag ? 'active' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={onDrop}
        >
          <p>Drop files here or</p>
          <label className="btn secondary">
            Browse
            <input
              type="file"
              multiple
              accept="image/*,application/pdf"
              hidden
              onChange={(e) => setFiles([...files, ...e.target.files])}
            />
          </label>
        </div>
        {!!files.length && (
          <ul className="file-list">
            {files.map((f) => (
              <li key={f.name + f.size}>{f.name}</li>
            ))}
          </ul>
        )}
        <form onSubmit={upload}>
          <button type="submit" className="btn primary" disabled={busy || !files.length}>
            {busy ? 'Uploading…' : 'Upload & process'}
          </button>
        </form>
      </section>

      <section className="panel">
        <h3>Processing status</h3>
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Student</th>
                <th>Status</th>
                <th>Pipeline</th>
                <th>Source</th>
              </tr>
            </thead>
            <tbody>
              {subs.map((s) => (
                <tr key={s._id}>
                  <td>{s.student?.fullName || s.studentId}</td>
                  <td>{s.status}</td>
                  <td>
                    <div className="progress-row">
                      <PipelineBar status={s.status} step={s.processingStep} />
                      <span className="small muted">{stepLabel(s.status, s.processingStep)}</span>
                    </div>
                  </td>
                  <td className="small">
                    {gradingSourceShort(s)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {!subs.length && <p className="muted">No submissions for this exam yet.</p>}
        </div>
      </section>
    </div>
  );
}

function PipelineBar({ status, step }) {
  const phases = ['reading', 'analyzing', 'scoring'];
  let idx = -1;
  if (status === 'graded') idx = 3;
  else if (step) idx = phases.indexOf(step);

  return (
    <div className="pipeline-bar">
      {[0, 1, 2].map((i) => (
        <div
          key={i}
          className={`pipeline-seg ${idx > i || status === 'graded' ? 'on' : ''} ${idx === i ? 'current' : ''}`}
        />
      ))}
    </div>
  );
}
