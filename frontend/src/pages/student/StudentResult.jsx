import { useEffect, useState } from 'react';

import { Link, useNavigate, useParams } from 'react-router-dom';

import {

  Radar,

  RadarChart,

  PolarGrid,

  PolarAngleAxis,

  PolarRadiusAxis,

  ResponsiveContainer,

} from 'recharts';

import { api } from '../../api/client.js';

import DashboardShell from '../../components/DashboardShell.jsx';

import GradingEngineBadge from '../../components/GradingEngineBadge.jsx';
import ExtractedTextPanel from '../../components/ExtractedTextPanel.jsx';

import { traitsToRadar, traitsToTable } from '../../constants/graphologyTraits.js';

import { useAuth } from '../../context/AuthContext.jsx';



export default function StudentResult() {

  const { submissionId } = useParams();

  const navigate = useNavigate();

  const { user, logout } = useAuth();

  const [data, setData] = useState(null);



  useEffect(() => {

    let cancelled = false;

    (async () => {

      const { data: d } = await api.get(`/submissions/${submissionId}/result`);

      if (!cancelled) setData(d);

    })();

    return () => {

      cancelled = true;

    };

  }, [submissionId]);



  if (!data) {

    return (

      <DashboardShell

        brandTitle="Adaptive Grading"

        brandSubtitle="Student portal"

        navItems={[{ id: 'home', label: 'My dashboard', icon: '←' }]}

        activeId="home"

        onNavSelect={() => navigate('/student')}

        user={user}

        onLogout={() => {

          logout();

          navigate('/login');

        }}

        headerTitle="Results"

      >

        <p className="muted centered" style={{ padding: '2rem' }}>

          Loading…

        </p>

      </DashboardShell>

    );

  }



  const { submission, grade, personalityProfile, exam } = data;

  const chartData = traitsToRadar(personalityProfile);

  const traitRows = traitsToTable(personalityProfile);



  return (

    <DashboardShell

      brandTitle="Adaptive Grading"

      brandSubtitle="Student portal"

      navItems={[{ id: 'home', label: 'My dashboard', icon: '←' }]}

      activeId="home"

      onNavSelect={() => navigate('/student')}

      user={user}

      onLogout={() => {

        logout();

        navigate('/login');

      }}

      headerTitle="Exam results"

      headerRight={

        <Link to="/student" className="btn secondary">

          Back

        </Link>

      }

    >

      <p className="muted small" style={{ marginTop: 0 }}>

        {exam?.title}

      </p>



      <GradingEngineBadge submission={submission} aiEngine={submission?.aiEngine} />



      <section className="panel stack">

        <h2>Unbiased score</h2>

        {grade ? (

          <div className="score-cards">

            <div className="score-card">

              <div className="muted small">Knowledge (semantic)</div>

              <div className="big">{grade.semanticScore}</div>

            </div>

            <div className="score-card">

              <div className="muted small">Presentation (style adj.)</div>

              <div className="big">

                {grade.personalityAdjustment >= 0 ? '+' : ''}

                {grade.personalityAdjustment}

              </div>

            </div>

            <div className="score-card highlight">

              <div className="muted small">Final</div>

              <div className="big">{grade.finalScore}</div>

            </div>

          </div>

        ) : (

          <p className="muted">Grading not ready yet.</p>

        )}

      </section>



      <ExtractedTextPanel
        extractedText={submission?.extractedText}
        aiEngine={submission?.aiEngine}
      />



      <section className="panel stack">

        <h2>AI-driven feedback</h2>

        <p className="lead">{grade?.teacherComments}</p>

        {grade?.missingKeywords?.length > 0 && (

          <p className="small muted">

            Topics to strengthen: {grade.missingKeywords.slice(0, 8).join(', ')}

            {grade.missingKeywords.length > 8 ? '…' : ''}

          </p>

        )}

      </section>



      {chartData && (

        <section className="panel stack">

          <h2>Handwriting style profile (graphology)</h2>

          <p className="muted small">

            Graphology-derived dimensions from your script — not a clinical personality test.

          </p>

          <div className="chart-box">

            <ResponsiveContainer width="100%" height={320}>

              <RadarChart data={chartData}>

                <PolarGrid stroke="#e8e8e0" />

                <PolarAngleAxis dataKey="trait" tick={{ fill: '#6b6b6b', fontSize: 12 }} />

                <PolarRadiusAxis domain={[0, 100]} tick={{ fill: '#9e9e9e' }} />

                <Radar

                  name="You"

                  dataKey="value"

                  stroke="#a29bfe"

                  fill="#b8d8ba"

                  fillOpacity={0.5}

                />

              </RadarChart>

            </ResponsiveContainer>

          </div>

          <table className="table trait-table">

            <thead>

              <tr>

                <th>Dimension</th>

                <th>Score</th>

              </tr>

            </thead>

            <tbody>

              {traitRows.map((row) => (

                <tr key={row.key}>

                  <td>

                    <strong>{row.full}</strong>

                    <div className="muted small">{row.description}</div>

                  </td>

                  <td>{row.percent}%</td>

                </tr>

              ))}

            </tbody>

          </table>

        </section>

      )}

    </DashboardShell>

  );

}

