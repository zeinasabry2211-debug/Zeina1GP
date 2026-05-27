import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  LineChart,
  Line,
  Radar,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  PieChart,
  Pie,
  Cell,
  Legend,
} from 'recharts';
import { useAuth } from '../../context/AuthContext.jsx';
import { api } from '../../api/client.js';
import AiStatusBanner from '../../components/AiStatusBanner.jsx';
import DashboardShell from '../../components/DashboardShell.jsx';
import { GRAPHLOGY_TRAITS } from '../../constants/graphologyTraits.js';
import { gradingSourceShort } from '../../constants/gradingEngine.js';

const NAV = [
  { id: 'overview', label: 'Overview', icon: '◉' },
  { id: 'analytics', label: 'Analytics', icon: '▤' },
  { id: 'submit', label: 'Submit work', icon: '⬆' },
  { id: 'history', label: 'History', icon: '☰' },
];

const CHART = ['#a29bfe', '#b8d8ba', '#f4a261', '#ffe082'];

export default function StudentPortal() {
  const { user, logout } = useAuth();
  const nav = useNavigate();
  const [section, setSection] = useState('overview');
  const [exams, setExams] = useState([]);
  const [subs, setSubs] = useState([]);
  const [analytics, setAnalytics] = useState(null);
  const [examId, setExamId] = useState('');
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState('');

  const load = useCallback(async () => {
    const [ex, sub] = await Promise.all([
      api.get('/exams/mine/student'),
      api.get('/submissions/mine'),
    ]);
    setExams(ex.data);
    setSubs(sub.data);
  }, []);

  const loadAnalytics = useCallback(async () => {
    try {
      const { data } = await api.get('/submissions/my-analytics');
      setAnalytics(data);
    } catch {
      setAnalytics(null);
    }
  }, []);

  useEffect(() => {
    load().catch(() => {});
  }, [load]);

  useEffect(() => {
    if (section === 'analytics') loadAnalytics().catch(() => {});
  }, [section, loadAnalytics]);

  useEffect(() => {
    if (!examId && exams.length) setExamId(exams[0]._id);
  }, [exams, examId]);

  const overviewStats = useMemo(() => {
    const graded = subs.filter((s) => s.status === 'graded').length;
    const pending = subs.filter((s) => s.status === 'pending' || s.status === 'processing').length;
    return { graded, pending, total: subs.length };
  }, [subs]);

  const radarFromLatest = useMemo(() => {
    const p = analytics?.latestPersonality;
    if (!p) return null;
    return GRAPHLOGY_TRAITS.map((t) => ({
      trait: t.short,
      value: (p[t.key] ?? 0) * 100,
    }));
  }, [analytics]);

  const traitAvgBars = useMemo(() => {
    const t = analytics?.traitAverages;
    if (!t) return [];
    return GRAPHLOGY_TRAITS.map((dim) => ({
      name: dim.short,
      full: dim.full,
      value: Math.round((t[dim.key] ?? 0) * 100),
    }));
  }, [analytics]);

  const workloadPie = useMemo(() => {
    if (!analytics?.counts) return [];
    const { graded, pending, total } = analytics.counts;
    return [
      { name: 'Graded', value: graded },
      { name: 'In progress', value: pending },
      { name: 'Other', value: Math.max(0, total - graded - pending) },
    ].filter((x) => x.value > 0);
  }, [analytics]);

  async function submit(e) {
    e.preventDefault();
    if (!file || !examId) return;
    setBusy(true);
    setMsg('');
    try {
      const fd = new FormData();
      fd.append('examId', examId);
      fd.append('file', file);
      await api.post('/submissions/student', fd);
      setFile(null);
      setMsg(
        'Submitted. Grading uses local Ollama OCR — allow 1–3 minutes, then check History or Results.'
      );
      await load();
      if (analytics) loadAnalytics().catch(() => {});
      setSection('history');
    } catch (err) {
      setMsg(err.message);
    } finally {
      setBusy(false);
    }
  }

  const titles = {
    overview: 'Overview',
    analytics: 'Analytics',
    submit: 'Submit work',
    history: 'Submission history',
  };

  return (
    <DashboardShell
      brandTitle="Adaptive Grading"
      brandSubtitle="Student portal"
      navItems={NAV}
      activeId={section}
      onNavSelect={setSection}
      user={user}
      onLogout={() => {
        logout();
        nav('/login');
      }}
      headerTitle={titles[section] || 'Dashboard'}
    >
      <AiStatusBanner />
      {section === 'overview' && (
        <>
          <div className="kpi-row">
            <div className="kpi-card accent-peri">
              <div className="kpi-label">Available exams</div>
              <div className="kpi-value">{exams.length}</div>
              <div className="kpi-delta small muted">Enrolled classes</div>
            </div>
            <div className="kpi-card accent-green">
              <div className="kpi-label">Graded</div>
              <div className="kpi-value">{overviewStats.graded}</div>
              <div className="kpi-delta up">View Analytics for trends</div>
            </div>
            <div className="kpi-card accent-coral">
              <div className="kpi-label">In progress</div>
              <div className="kpi-value">{overviewStats.pending}</div>
              <div className="kpi-delta">Pending or processing</div>
            </div>
          </div>
          <section className="panel">
            <h3>Quick actions</h3>
            <div className="row wrap">
              <button type="button" className="btn primary" onClick={() => setSection('submit')}>
                Upload handwritten answer
              </button>
              <button type="button" className="btn secondary" onClick={() => setSection('history')}>
                View submission history
              </button>
              <button type="button" className="btn secondary" onClick={() => setSection('analytics')}>
                Open analytics
              </button>
            </div>
          </section>
        </>
      )}

      {section === 'analytics' && (
        <div className="charts-grid">
          {!analytics && <p className="muted">Loading analytics…</p>}
          {analytics && (
            <>
              <section className="panel chart-card">
                <h3>Final scores by attempt</h3>
                <p className="muted small">Graded work only — knowledge vs. adjustments in tooltips.</p>
                <div className="chart-box chart-tall">
                  <ResponsiveContainer width="100%" height={280}>
                    <BarChart data={analytics.scoreSeries} margin={{ top: 8, right: 8, left: 0, bottom: 32 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e8e8e0" />
                      <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#6b6b6b' }} interval={0} angle={-18} textAnchor="end" height={48} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip
                        formatter={(v, name) => [v, name === 'final' ? 'Final' : name === 'semantic' ? 'Knowledge' : 'Presentation adj.']}
                      />
                      <Legend />
                      <Bar dataKey="semantic" name="Knowledge" fill="#b8d8ba" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="presentation" name="Presentation ±" fill="#f4a261" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="final" name="Final" fill="#2d2d2d" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>

              <section className="panel chart-card">
                <h3>Score trend</h3>
                <div className="chart-box chart-tall">
                  <ResponsiveContainer width="100%" height={280}>
                    <LineChart
                      data={analytics.scoreSeries.map((r, i) => ({ step: i + 1, final: r.final }))}
                      margin={{ top: 8, right: 16, left: 0, bottom: 0 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e8e8e0" />
                      <XAxis dataKey="step" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Line type="monotone" dataKey="final" stroke="#a29bfe" strokeWidth={2} dot={{ r: 4 }} name="Final score" />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </section>

              <section className="panel chart-card">
                <h3>Submission mix</h3>
                <div className="chart-box chart-tall">
                  <ResponsiveContainer width="100%" height={260}>
                    <PieChart>
                      <Pie data={workloadPie} dataKey="value" nameKey="name" cx="50%" cy="50%" innerRadius={48} outerRadius={80} paddingAngle={2}>
                        {workloadPie.map((_, i) => (
                          <Cell key={i} fill={CHART[i % CHART.length]} />
                        ))}
                      </Pie>
                      <Tooltip />
                      <Legend />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              </section>

              {radarFromLatest && (
                <section className="panel chart-card">
                  <h3>Latest writing style profile</h3>
                  <div className="chart-box chart-tall">
                    <ResponsiveContainer width="100%" height={280}>
                      <RadarChart data={radarFromLatest}>
                        <PolarGrid stroke="#e8e8e0" />
                        <PolarAngleAxis dataKey="trait" tick={{ fontSize: 11, fill: '#6b6b6b' }} />
                        <PolarRadiusAxis domain={[0, 100]} />
                        <Radar dataKey="value" stroke="#a29bfe" fill="#b8d8ba" fillOpacity={0.45} />
                      </RadarChart>
                    </ResponsiveContainer>
                  </div>
                </section>
              )}

              {traitAvgBars.length > 0 && (
                <section className="panel chart-card chart-wide">
                  <h3>Average traits (graded attempts)</h3>
                  <p className="muted small">Mean graphology dimension scores across your graded submissions.</p>
                  <div className="chart-box chart-tall">
                    <ResponsiveContainer width="100%" height={280}>
                      <BarChart data={traitAvgBars} layout="vertical" margin={{ left: 8, right: 16 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e8e8e0" />
                        <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11 }} />
                        <YAxis type="category" dataKey="name" width={36} tick={{ fontSize: 11 }} />
                        <Tooltip formatter={(v) => [`${v}%`, 'Avg. trait']} labelFormatter={(_, p) => p?.[0]?.payload?.full || ''} />
                        <Bar dataKey="value" fill="#a29bfe" radius={[0, 6, 6, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </section>
              )}
            </>
          )}
        </div>
      )}

      {section === 'submit' && (
        <section className="panel stack student-section" id="submit">
          <h2>Exam upload</h2>
          <p className="muted small">Upload a clear scan or photo (JPG/PNG) or PDF.</p>
          <form onSubmit={submit} className="stack">
            <label>
              Exam
              <select value={examId} onChange={(e) => setExamId(e.target.value)}>
                {exams.map((ex) => (
                  <option key={ex._id} value={ex._id}>
                    {ex.title}
                  </option>
                ))}
              </select>
            </label>
            <label className="upload-btn">
              <span className="btn secondary">Choose file</span>
              <input
                type="file"
                accept="image/*,application/pdf"
                onChange={(e) => setFile(e.target.files?.[0] || null)}
              />
            </label>
            {file && <p className="small">{file.name}</p>}
            <button type="submit" className="btn primary" disabled={busy || !file || !examId}>
              {busy ? 'Uploading…' : 'Submit'}
            </button>
            {msg && <p className="muted">{msg}</p>}
          </form>
        </section>
      )}

      {section === 'history' && (
        <section className="panel student-section" id="history">
          <h2>Submission history</h2>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Status</th>
                  <th>Grading</th>
                  <th>Submitted</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {subs.map((s) => (
                  <tr key={s._id}>
                    <td>
                      <span className={`status-pill ${s.status}`}>{s.status}</span>
                    </td>
                    <td className="small">
                      {gradingSourceShort(s)}
                    </td>
                    <td className="muted small">{new Date(s.createdAt).toLocaleString()}</td>
                    <td>
                      {s.status === 'graded' && (
                        <Link to={`/student/result/${s._id}`} className="btn secondary">
                          Results
                        </Link>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {!subs.length && <p className="muted">No submissions yet.</p>}
          </div>
        </section>
      )}
    </DashboardShell>
  );
}
