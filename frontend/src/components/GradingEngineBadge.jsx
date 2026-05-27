import { gradingSourceLabel, isDemoGrading } from '../constants/graphologyTraits.js';
import { ocrProviderLabel } from '../constants/gradingEngine.js';

export default function GradingEngineBadge({ submission, aiEngine }) {
  const engine = aiEngine || submission?.aiEngine;
  const demo = isDemoGrading(submission);
  const label = gradingSourceLabel(submission);

  if (!label && !engine) return null;

  return (
    <div className={`engine-badge ${demo ? 'engine-badge--demo' : 'engine-badge--ai'}`}>
      <span className="engine-badge__title">{demo ? 'Demo grading' : 'Live AI grading'}</span>
      {label && <span className="engine-badge__detail">{label}</span>}
      {engine && !demo && (
        <span className="engine-badge__detail small muted">
          OCR: {ocrProviderLabel(engine)} · Graphology: {engine.personality?.active || '—'}
          {engine.grading ? ` · Score: ${engine.grading}` : ''}
        </span>
      )}
      {engine?.ocr_error && !demo && (
        <span className="engine-badge__warn small">OCR: {engine.ocr_error}</span>
      )}
      {demo && (
        <span className="engine-badge__warn small">
          Run <code>ai-service\restart-ai.bat</code> and <code>ollama serve</code> (or start Ollama app).
          For finetuned OCR set <code>OCR_PROVIDER=trocr</code> and run{' '}
          <code>sync_zeina_models.py</code>, then Regrade.
        </span>
      )}
    </div>
  );
}
