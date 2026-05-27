import { useCallback, useEffect, useState } from 'react';
import {
  Radar,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  ResponsiveContainer,
} from 'recharts';
import { api } from '../../../api/client.js';
import GradingEngineBadge from '../../../components/GradingEngineBadge.jsx';
import ExtractedTextPanel from '../../../components/ExtractedTextPanel.jsx';
import { listSubmissionGradingTag } from '../../../constants/gradingEngine.js';
import { traitsToRadar } from '../../../constants/graphologyTraits.js';

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

export default function ReviewTab({ examId }) {
  const [subs, setSubs] = useState([]);
  const [selected, setSelected] = useState(null);
  const [detail, setDetail] = useState(null);
  const [overrideScore, setOverrideScore] = useState('');
  const [reason, setReason] = useState('');
  const [msg, setMsg] = useState('');
  const [regrading, setRegrading] = useState(false);

  const load = useCallback(async () => {
    const { data } = await api.get(`/submissions/exam/${examId}`);
    setSubs(data);
  }, [examId]);

  useEffect(() => {
    load().catch(() => {});
  }, [load]);

  useEffect(() => {
    if (!selected) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    (async () => {
      const { data } = await api.get(`/submissions/${selected}/result`);
      if (cancelled) return;
      setDetail(data);
      if (data.grade) setOverrideScore(String(data.grade.finalScore));
    })();
    return () => {
      cancelled = true;
    };
  }, [selected]);

  async function applyOverride(e) {
    e.preventDefault();
    if (!selected) return;
    setMsg('');
    try {
      await api.patch(`/submissions/${selected}/grade`, {
        finalScore: Number(overrideScore),
        reasonForChange: reason,
      });
      setMsg('Grade updated. Audit log recorded.');
      const { data } = await api.get(`/submissions/${selected}/result`);
      setDetail(data);
      await load();
    } catch (err) {
      setMsg(err.message);
    }
  }

  async function regrade() {
    if (!selected) return;
    setRegrading(true);
    setMsg('');
    try {
      await api.post(`/submissions/${selected}/regrade`);
      setMsg('Regrading… (local Ollama OCR can take 1–3 minutes per page)');
      for (let i = 0; i < 45; i++) {
        await sleep(2000);
        const { data } = await api.get(`/submissions/${selected}/result`);
        setDetail(data);
        if (data.submission?.status === 'graded') break;
        if (data.submission?.status === 'pending' && i > 2) break;
      }
      await load();
      setMsg('Regrade finished.');
      setRegrading(false);
    } catch (err) {
      setMsg(err.message);
      setRegrading(false);
    }
  }

  const radarData = traitsToRadar(detail?.personalityProfile);

  return (
    <div className="review-layout">
      <section className="panel">
        <h3>Submissions</h3>
        <ul className="list-select">
          {subs.map((s) => (
            <li key={s._id}>
              <button
                type="button"
                className={selected === s._id ? 'active' : ''}
                onClick={() => setSelected(s._id)}
              >
                {s.student?.fullName || s.studentId} — {s.status}
                {listSubmissionGradingTag(s)}
              </button>
            </li>
          ))}
        </ul>
        {!subs.length && <p className="muted">No submissions.</p>}
      </section>

      <section className="panel stack">
        <h3>Side-by-side review</h3>
        {!detail && <p className="muted">Select a submission.</p>}
        {detail && (
          <>
            <GradingEngineBadge
              submission={detail.submission}
              aiEngine={detail.submission?.aiEngine}
            />
            <div className="row spread align-center">
              <span className={`status-pill ${detail.submission.status}`}>{detail.submission.status}</span>
              <button
                type="button"
                className="btn secondary"
                disabled={regrading || detail.submission.status === 'processing'}
                onClick={regrade}
              >
                {regrading ? 'Regrading…' : 'Regrade with AI'}
              </button>
            </div>
            <div className="split">
              <div>
                <h4>Original</h4>
                <a href={detail.submission.rawImageUrl} target="_blank" rel="noreferrer">
                  <img src={detail.submission.rawImageUrl} alt="Handwriting" className="thumb" />
                </a>
              </div>
              <div>
                <ExtractedTextPanel
                  extractedText={detail.submission.extractedText}
                  aiEngine={detail.submission.aiEngine}
                  headingLevel="h4"
                />
              </div>
            </div>
            {detail.grade && (
              <div className="scores stack">
                <div>Knowledge (semantic): <strong>{detail.grade.semanticScore}</strong></div>
                <div>
                  Style adjustment: <strong>{detail.grade.personalityAdjustment}</strong>
                </div>
                <div>
                  Final: <strong>{detail.grade.finalScore}</strong>
                </div>
                {detail.grade.cosineSimilarity != null && (
                  <p className="small muted">
                    Similarity to model answer: {(detail.grade.cosineSimilarity * 100).toFixed(0)}%
                    {detail.grade.keywordCoverage != null &&
                      ` · Keyword coverage: ${(detail.grade.keywordCoverage * 100).toFixed(0)}%`}
                  </p>
                )}
                {detail.grade.matchedKeywords?.length > 0 && (
                  <p className="small">
                    Matched: {detail.grade.matchedKeywords.join(', ')}
                  </p>
                )}
              </div>
            )}
            <p className="comments">{detail.grade?.teacherComments}</p>
            {radarData && (
              <div>
                <h4>Handwriting style profile</h4>
                <div className="chart-box chart-box-sm">
                  <ResponsiveContainer width="100%" height={260}>
                    <RadarChart data={radarData}>
                      <PolarGrid stroke="#e8e8e0" />
                      <PolarAngleAxis dataKey="trait" tick={{ fill: '#6b6b6b', fontSize: 11 }} />
                      <PolarRadiusAxis domain={[0, 100]} tick={{ fill: '#9e9e9e', fontSize: 10 }} />
                      <Radar dataKey="value" stroke="#a29bfe" fill="#b8d8ba" fillOpacity={0.45} />
                    </RadarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
            {detail.submission.status === 'graded' && detail.grade && (
              <form onSubmit={applyOverride} className="stack">
                <h4>Manual override</h4>
                <label>
                  New final score (0–100)
                  <input
                    type="number"
                    min={0}
                    max={100}
                    value={overrideScore}
                    onChange={(e) => setOverrideScore(e.target.value)}
                  />
                </label>
                <label>
                  Reason (audit log)
                  <textarea value={reason} onChange={(e) => setReason(e.target.value)} rows={2} />
                </label>
                <button type="submit" className="btn secondary">
                  Save override
                </button>
                {msg && <p className="muted">{msg}</p>}
              </form>
            )}
          </>
        )}
      </section>
    </div>
  );
}
