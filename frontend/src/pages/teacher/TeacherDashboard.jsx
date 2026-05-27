import { useCallback, useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  PieChart,
  Pie,
  Cell,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Legend,
  LineChart,
  Line,
  CartesianGrid,
} from 'recharts';
import { useAuth } from '../../context/AuthContext.jsx';
import { api } from '../../api/client.js';
import DashboardShell from '../../components/DashboardShell.jsx';
import ConfigTab from './tabs/ConfigTab.jsx';
import BatchTab from './tabs/BatchTab.jsx';
import ReviewTab from './tabs/ReviewTab.jsx';
import InsightsTab from './tabs/InsightsTab.jsx';
import TeacherStudentsTab from './tabs/TeacherStudentsTab.jsx';
import AiStatusBanner from '../../components/AiStatusBanner.jsx';

const NAV = [
  { id: 'overview', label: 'Overview', icon: '◉' },
  { id: 'students', label: 'Students', icon: '◇' },
  { id: 'config', label: 'Exam configuration', icon: '◎' },
  { id: 'batch', label: 'Batch upload', icon: '⬆' },
  { id: 'review', label: 'Grading review', icon: '▣' },
  { id: 'insights', label: 'Class insights', icon: '◆' },
];

const HEADER_TITLES = {
  overview: 'Overview',
  students: 'Students',
  config: 'Exam configuration',
  batch: 'Batch upload & processing',
  review: 'Grading review',
  insights: 'Class insights',
};

const CHART_COLORS = ['#a29bfe', '#b8d8ba', '#f4a261', '#ffe082', '#6b6b6b'];

export default function TeacherDashboard() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [tab, setTab] = useState('overview');
  const [classes, setClasses] = useState([]);
  const [exams, setExams] = useState([]);
  const [selectedExamId, setSelectedExamId] = useState('');
  const [newClassName, setNewClassName] = useState('');
  const [enrollEmail, setEnrollEmail] = useState('student@bue.edu.eg');
  const [selectedClassId, setSelectedClassId] = useState('');
  const [roster, setRoster] = useState([]);
  const [submissions, setSubmissions] = useState([]);

  const loadClasses = useCallback(async () => {
    const { data } = await api.get('/classes');
    setClasses(data);
  }, []);

  const loadExams = useCallback(async () => {
    const { data } = await api.get('/exams/teacher');
    setExams(data);
  }, []);

  useEffect(() => {
    loadClasses().catch(() => {});
  }, [loadClasses]);

  useEffect(() => {
    loadExams().catch(() => {});
  }, [loadExams]);

  useEffect(() => {
    if (!selectedClassId && classes.length) setSelectedClassId(classes[0]._id);
  }, [classes, selectedClassId]);

  useEffect(() => {
    if (!selectedExamId && exams.length) setSelectedExamId(exams[0]._id);
  }, [exams, selectedExamId]);

  useEffect(() => {
    if (!selectedClassId) return;
    let cancelled = false;
    (async () => {
      try {
        const { data } = await api.get(`/classes/${selectedClassId}/students`);
        if (!cancelled) setRoster(data);
      } catch {
        if (!cancelled) setRoster([]);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selectedClassId]);

  useEffect(() => {
    if (!selectedExamId) {
      setSubmissions([]);
      return;
    }
    let cancelled = false;
    (async () => {
      try {
        const { data } = await api.get(`/submissions/exam/${selectedExamId}`);
        if (!cancelled) setSubmissions(data);
      } catch {
        if (!cancelled) setSubmissions([]);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selectedExamId]);

  const selectedExam = exams.find((x) => x._id === selectedExamId);

  const kpis = useMemo(() => {
    const totalStudents = roster.length;
    const pending = submissions.filter((s) => s.status === 'pending' || s.status === 'processing').length;
    const graded = submissions.filter((s) => s.status === 'graded' && s.finalScore != null);
    const avg =
      graded.length > 0
        ? Math.round(graded.reduce((a, s) => a + s.finalScore, 0) / graded.length)
        : '—';
    return { totalStudents, pending, avg, totalSubs: submissions.length };
  }, [roster, submissions]);

  const personalityBlendData = useMemo(() => {
    const w = selectedExam?.personalityWeight ?? 0.05;
    const nlpPct = Math.max(0, Math.round((1 - w) * 100));
    const personaPct = Math.min(100, Math.round(w * 100));
    return [
      { name: 'Knowledge & NLP base', value: nlpPct },
      { name: 'Personality influence cap', value: personaPct },
    ];
  }, [selectedExam]);

  const gradeDistribution = useMemo(() => {
    const buckets = [
      { name: '0–60', count: 0 },
      { name: '61–70', count: 0 },
      { name: '71–80', count: 0 },
      { name: '81–90', count: 0 },
      { name: '91–100', count: 0 },
    ];
    for (const s of submissions) {
      if (s.finalScore == null) continue;
      const sc = s.finalScore;
      if (sc <= 60) buckets[0].count++;
      else if (sc <= 70) buckets[1].count++;
      else if (sc <= 80) buckets[2].count++;
      else if (sc <= 90) buckets[3].count++;
      else buckets[4].count++;
    }
    return buckets;
  }, [submissions]);

  const statusMix = useMemo(() => {
    const g = submissions.filter((s) => s.status === 'graded').length;
    const p = submissions.filter((s) => s.status === 'pending').length;
    const pr = submissions.filter((s) => s.status === 'processing').length;
    return [
      { name: 'Graded', count: g },
      { name: 'Pending', count: p },
      { name: 'Processing', count: pr },
    ];
  }, [submissions]);

  const scoreTrend = useMemo(() => {
    return submissions
      .filter((s) => s.finalScore != null)
      .slice()
      .reverse()
      .slice(0, 12)
      .map((s, i) => ({
        n: i + 1,
        score: s.finalScore,
        student: s.student?.fullName || 'Student',
      }));
  }, [submissions]);

  async function createClass(e) {
    e.preventDefault();
    if (!newClassName.trim()) return;
    await api.post('/classes', { className: newClassName.trim() });
    setNewClassName('');
    await loadClasses();
  }

  async function enrollStudent(e) {
    e.preventDefault();
    if (!selectedClassId) return;
    await api.post(`/classes/${selectedClassId}/students`, { studentEmail: enrollEmail.trim() });
    alert('Student enrolled (if account exists).');
    const { data } = await api.get(`/classes/${selectedClassId}/students`);
    setRoster(data);
  }

  const needsExamPicker = ['config', 'batch', 'review', 'insights'].includes(tab);

  return (
    <DashboardShell
      brandTitle="Adaptive Grading"
      brandSubtitle="Teacher control center"
      navItems={NAV}
      activeId={tab}
      onNavSelect={setTab}
      user={user}
      onLogout={() => {
        logout();
        navigate('/login');
      }}
      headerTitle={HEADER_TITLES[tab] || 'Dashboard'}
    >
      <AiStatusBanner />

      {tab === 'overview' && (
        <>
          <div className="kpi-row">
            <div className="kpi-card accent-green">
              <div className="kpi-label">Students in class</div>
              <div className="kpi-value">{kpis.totalStudents}</div>
              <div className="kpi-delta up">Roster for selected class</div>
            </div>
            <div className="kpi-card accent-peri">
              <div className="kpi-label">Avg. grade (this exam)</div>
              <div className="kpi-value">{kpis.avg}</div>
              <div className="kpi-delta">{kpis.totalSubs} submission(s)</div>
            </div>
            <div className="kpi-card accent-coral">
              <div className="kpi-label">Pending / processing</div>
              <div className="kpi-value">{kpis.pending}</div>
              <div className="kpi-delta muted">Pipeline queue</div>
            </div>
          </div>

          <section className="panel">
            <h3>Classes</h3>
            <div className="row wrap">
              <form onSubmit={createClass} className="row">
                <input
                  placeholder="New class name"
                  value={newClassName}
                  onChange={(e) => setNewClassName(e.target.value)}
                />
                <button type="submit" className="btn secondary">
                  Create class
                </button>
              </form>
              <select value={selectedClassId} onChange={(e) => setSelectedClassId(e.target.value)}>
                {classes.map((c) => (
                  <option key={c._id} value={c._id}>
                    {c.className}
                  </option>
                ))}
              </select>
              <form onSubmit={enrollStudent} className="row">
                <input
                  placeholder="Student email"
                  value={enrollEmail}
                  onChange={(e) => setEnrollEmail(e.target.value)}
                />
                <button type="submit" className="btn secondary" disabled={!selectedClassId}>
                  Enroll student
                </button>
              </form>
            </div>
          </section>

          <section className="panel">
            <div className="row spread wrap">
              <label className="row">
                <span className="muted">Exam for charts & table</span>
                <select value={selectedExamId} onChange={(e) => setSelectedExamId(e.target.value)}>
                  <option value="">— Select —</option>
                  {exams.map((ex) => (
                    <option key={ex._id} value={ex._id}>
                      {ex.title}
                    </option>
                  ))}
                </select>
              </label>
              <CreateExamForm
                classId={selectedClassId}
                onCreated={async (id) => {
                  await loadExams();
                  setSelectedExamId(id);
                }}
              />
            </div>
          </section>

          {selectedExamId && (
            <div className="charts-grid">
              <section className="panel chart-card">
                <h3>Scoring blend (personality weight)</h3>
                <p className="muted small">
                  Share of the model dedicated to NLP/knowledge vs. max personality adjustment for this
                  exam ({Math.round((selectedExam?.personalityWeight ?? 0) * 100)}% weight).
                </p>
                <div className="chart-box chart-tall">
                  <ResponsiveContainer width="100%" height={260}>
                    <PieChart>
                      <Pie
                        data={personalityBlendData}
                        dataKey="value"
                        nameKey="name"
                        cx="50%"
                        cy="50%"
                        innerRadius={52}
                        outerRadius={84}
                        paddingAngle={2}
                      >
                        {personalityBlendData.map((_, i) => (
                          <Cell key={i} fill={CHART_COLORS[i % CHART_COLORS.length]} />
                        ))}
                      </Pie>
                      <Tooltip />
                      <Legend />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              </section>

              <section className="panel chart-card">
                <h3>Grade distribution</h3>
                <p className="muted small">Final scores for the selected exam (graded only).</p>
                <div className="chart-box chart-tall">
                  <ResponsiveContainer width="100%" height={260}>
                    <BarChart data={gradeDistribution} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e8e8e0" />
                      <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#6b6b6b' }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="count" fill="#2d2d2d" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>

              <section className="panel chart-card">
                <h3>Pipeline status mix</h3>
                <div className="chart-box chart-tall">
                  <ResponsiveContainer width="100%" height={260}>
                    <BarChart data={statusMix} layout="vertical" margin={{ left: 16, right: 16 }}>
                      <XAxis type="number" allowDecimals={false} />
                      <YAxis type="category" dataKey="name" width={88} tick={{ fontSize: 12 }} />
                      <Tooltip />
                      <Bar dataKey="count" radius={[0, 6, 6, 0]}>
                        {statusMix.map((_, i) => (
                          <Cell key={i} fill={CHART_COLORS[i % CHART_COLORS.length]} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>

              <section className="panel chart-card chart-wide">
                <h3>Recent graded scores (order)</h3>
                <p className="muted small">Latest graded attempts on this exam.</p>
                <div className="chart-box chart-tall">
                  <ResponsiveContainer width="100%" height={260}>
                    <LineChart data={scoreTrend} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e8e8e0" />
                      <XAxis dataKey="n" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Line type="monotone" dataKey="score" stroke="#a29bfe" strokeWidth={2} dot={{ r: 4 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </section>
            </div>
          )}

          {selectedExamId && (
            <section className="panel">
              <h3>Recent submissions</h3>
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>Student</th>
                      <th>Status</th>
                      <th>Score</th>
                      <th>Submitted</th>
                    </tr>
                  </thead>
                  <tbody>
                    {submissions.slice(0, 12).map((s) => (
                      <tr key={s._id}>
                        <td>{s.student?.fullName || s.studentId}</td>
                        <td>
                          <span className={`status-pill ${s.status}`}>{s.status}</span>
                        </td>
                        <td>{s.finalScore != null ? s.finalScore : '—'}</td>
                        <td className="muted small">{new Date(s.createdAt).toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {!submissions.length && <p className="muted">No submissions for this exam yet.</p>}
              </div>
            </section>
          )}

          {!selectedExamId && (
            <p className="muted">Select an exam above to see analytics and the submissions table.</p>
          )}
        </>
      )}

      {tab === 'students' && <TeacherStudentsTab />}

      {needsExamPicker && (
        <section className="panel workspace-exam-bar">
          <div className="row spread wrap">
            <label className="row">
              <span className="muted">Working exam</span>
              <select value={selectedExamId} onChange={(e) => setSelectedExamId(e.target.value)}>
                <option value="">— Select —</option>
                {exams.map((ex) => (
                  <option key={ex._id} value={ex._id}>
                    {ex.title}
                  </option>
                ))}
              </select>
            </label>
            <CreateExamForm
              classId={selectedClassId}
              onCreated={async (id) => {
                await loadExams();
                setSelectedExamId(id);
              }}
            />
          </div>
        </section>
      )}

      {needsExamPicker && !selectedExamId && (
        <p className="muted panel">Choose an exam to use this tool.</p>
      )}

      {tab === 'config' && selectedExamId && <ConfigTab examId={selectedExamId} onSaved={loadExams} />}
      {tab === 'batch' && selectedExamId && <BatchTab examId={selectedExamId} />}
      {tab === 'review' && selectedExamId && <ReviewTab examId={selectedExamId} />}
      {tab === 'insights' && selectedExamId && selectedExam && (
        <InsightsTab classId={selectedExam.classId} />
      )}
    </DashboardShell>
  );
}

function CreateExamForm({ classId, onCreated }) {
  const [title, setTitle] = useState('New exam');
  const [busy, setBusy] = useState(false);

  async function submit(e) {
    e.preventDefault();
    if (!classId) {
      alert('Select or create a class first (use Overview).');
      return;
    }
    setBusy(true);
    try {
      const { data } = await api.post('/exams', {
        classId,
        title: title.trim() || 'Untitled exam',
        modelAnswerText: '<p>Write the gold-standard answer here.</p>',
        personalityWeight: 0.05,
        keywords: [],
      });
      await onCreated(data._id);
      setTitle('New exam');
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="row">
      <input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Exam title" />
      <button type="submit" className="btn primary" disabled={busy || !classId}>
        New exam
      </button>
    </form>
  );
}
