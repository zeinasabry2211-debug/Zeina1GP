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
import { traitsToRadar } from '../../../constants/graphologyTraits.js';

export default function TeacherStudentsTab() {
  const [roster, setRoster] = useState([]);
  const [selectedId, setSelectedId] = useState('');
  const [detail, setDetail] = useState(null);
  const [idx, setIdx] = useState(0);
  const [loading, setLoading] = useState(false);
  const [regrading, setRegrading] = useState(false);
  const [msg, setMsg] = useState('');

  const loadRoster = useCallback(async () => {
    const { data } = await api.get('/teacher/roster');
    setRoster(data);
  }, []);

  useEffect(() => {
    loadRoster().catch(() => {});
  }, [loadRoster]);

  useEffect(() => {
    if (roster.length && !selectedId) setSelectedId(roster[0]._id);
  }, [roster, selectedId]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    (async () => {
      try {
        const { data } = await api.get(`/teacher/students/${selectedId}/submissions`);
        if (!cancelled) {
          setDetail(data);
          setIdx(0);
        }
      } catch {
        if (!cancelled) setDetail(null);
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selectedId]);

  const items = detail?.items || [];
  const current = items[idx] || null;
  const radarData = traitsToRadar(current?.personalityProfile);

  async function regradeCurrent() {
    if (!current?._id) return;
    setRegrading(true);
    setMsg('');
    try {
      await api.post(`/submissions/${current._id}/regrade`);
      setMsg('Regrading…');
      for (let i = 0; i < 45; i++) {
        await new Promise((r) => setTimeout(r, 2000));
        const { data } = await api.get(`/teacher/students/${selectedId}/submissions`);
        setDetail(data);
        const updated = data.items?.find((x) => x._id === current._id);
        if (updated?.status === 'graded') break;
      }
      setMsg('Regrade finished.');
    } catch (err) {
      setMsg(err.message);
    } finally {
      setRegrading(false);
    }
  }

  return (
    <div className="students-split">
      <section className="panel roster-panel">
        <h3>Your students</h3>
        <p className="muted small">All learners enrolled in your classes. Select a name to review submissions one at a time.</p>
        <ul className="roster-list">
          {roster.map((s) => (
            <li key={s._id}>
              <button
                type="button"
                className={selectedId === s._id ? 'roster-item active' : 'roster-item'}
                onClick={() => setSelectedId(s._id)}
              >
                <span className="roster-name">{s.fullName}</span>
                <span className="roster-email muted small">{s.email}</span>
                <span className="roster-meta small muted">
                  {(s.classes || []).map((c) => c.className).join(', ')}
                </span>
              </button>
            </li>
          ))}
        </ul>
        {!roster.length && <p className="muted">No students enrolled yet. Add them from Overview.</p>}
      </section>

      <section className="panel detail-panel stack">
        {!selectedId && <p className="muted">Select a student.</p>}
        {loading && <p className="muted">Loading…</p>}
        {!loading && selectedId && detail && !items.length && (
          <p className="muted">No submissions for this student on your exams yet.</p>
        )}
        {!loading && current && (
          <>
            <div className="row spread align-center">
              <h3 style={{ margin: 0 }}>
                {detail.student?.fullName} — submission {idx + 1} of {items.length}
              </h3>
              <div className="row">
                <button
                  type="button"
                  className="btn secondary"
                  disabled={idx <= 0}
                  onClick={() => setIdx((i) => Math.max(0, i - 1))}
                >
                  Previous
                </button>
                <button
                  type="button"
                  className="btn secondary"
                  disabled={idx >= items.length - 1}
                  onClick={() => setIdx((i) => Math.min(items.length - 1, i + 1))}
                >
                  Next
                </button>
              </div>
            </div>
            <p className="muted small">
              Exam: <strong>{current.examTitle}</strong> — personality weight on file:{' '}
              {current.examPersonalityWeight != null
                ? `${Math.round(current.examPersonalityWeight * 100)}%`
                : '—'}
            </p>
            <GradingEngineBadge submission={current} aiEngine={current.aiEngine} />
            {msg && <p className="small muted">{msg}</p>}
            <div className="row wrap spread align-center">
              <div className="row wrap">
                <span className={`status-pill ${current.status}`}>{current.status}</span>
                <span className="small muted">{new Date(current.createdAt).toLocaleString()}</span>
              </div>
              <button
                type="button"
                className="btn secondary"
                disabled={regrading || current.status === 'processing'}
                onClick={regradeCurrent}
              >
                {regrading ? 'Regrading…' : 'Regrade with AI'}
              </button>
            </div>
            <div className="split">
              <div>
                <h4>Handwriting</h4>
                <a href={current.rawImageUrl} target="_blank" rel="noreferrer">
                  <img src={current.rawImageUrl} alt="" className="thumb" />
                </a>
              </div>
              <div>
                <ExtractedTextPanel
                  extractedText={current.extractedText}
                  aiEngine={current.aiEngine}
                  headingLevel="h4"
                />
              </div>
            </div>
            {current.grade && (
              <div className="panel inner-panel stack">
                <h4>Grade</h4>
                <div className="scores">
                  <span>Semantic: <strong>{current.grade.semanticScore}</strong></span>
                  <span>Personality adj.: <strong>{current.grade.personalityAdjustment}</strong></span>
                  <span>Final: <strong>{current.grade.finalScore}</strong></span>
                </div>
                <p className="comments small">{current.grade.teacherComments}</p>
              </div>
            )}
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
          </>
        )}
      </section>
    </div>
  );
}
