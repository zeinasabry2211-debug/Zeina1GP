import { useEffect, useState } from 'react';
import { api } from '../../../api/client.js';
import { GRAPHLOGY_TRAITS } from '../../../constants/graphologyTraits.js';

const TRAIT_LABEL = Object.fromEntries(GRAPHLOGY_TRAITS.map((t) => [t.key, t.full]));

export default function InsightsTab({ classId }) {
  const [data, setData] = useState(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const { data: d } = await api.get(`/analytics/class/${classId}/personality`);
      if (!cancelled) setData(d);
    })();
    return () => {
      cancelled = true;
    };
  }, [classId]);

  if (!data) return <p className="muted">Loading analytics…</p>;

  return (
    <section className="panel stack">
      <h3>Class handwriting style snapshot (graphology MLP)</h3>
      <p className="lead">{data.narrative}</p>
      {data.averages && (
        <div className="avg-grid">
          {Object.entries(data.averages).map(([k, v]) => (
            <div key={k} className="avg-card">
              <div className="muted small">{TRAIT_LABEL[k] || k}</div>
              <div className="avg-val">{(v * 100).toFixed(0)}%</div>
            </div>
          ))}
        </div>
      )}
      <p className="muted small">Sample size: {data.sampleSize} graded submissions.</p>
    </section>
  );
}
