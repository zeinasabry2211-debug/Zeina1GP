import { useEffect, useState } from 'react';
import { api } from '../api/client.js';

export default function AiStatusBanner() {
  const [status, setStatus] = useState(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const { data } = await api.get('/system/ai-status');
        if (!cancelled) setStatus(data);
      } catch {
        if (!cancelled) setStatus({ available: false, reason: 'Could not reach API' });
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  if (!status) return null;

  const ready = status.available;
  const ocr = status.health?.ocr;
  const groqKeyMissing = ocr?.provider === 'groq' && ocr?.api_key_configured === false;
  const ollamaDown = ocr?.provider === 'ollama' && ocr?.ollama_running === false;
  const ollamaNoModel = ocr?.provider === 'ollama' && ocr?.model_pulled === false;
  const ollamaOom = ocr?.provider === 'ollama' && ocr?.inference_ready === false && ocr?.model_pulled;
  const ollamaWarn = ollamaOom && ready;
  const personality = status.health?.personality;
  let ocrLabel = `TrOCR (${ocr?.active || '—'})`;
  if (ocr?.provider === 'groq' || ocr?.active === 'groq') {
    const m = ocr?.model || 'vision';
    ocrLabel = `Groq (${m.includes('/') ? m.split('/').pop() : m})`;
  } else if (ocr?.provider === 'ollama' || ocr?.active === 'ollama') {
    ocrLabel = `Ollama (${ocr?.model || '—'})`;
  }

  return (
    <div
      className={`ai-status-banner ${
        ready && !ollamaWarn ? 'ai-status-banner--ok' : 'ai-status-banner--warn'
      }`}
    >
      <strong>
        {ready && !ollamaWarn
          ? 'AI engine online'
          : ollamaWarn
            ? 'AI online — Ollama cannot load model (low RAM)'
            : ollamaDown
              ? 'AI online — Ollama not running'
              : ollamaNoModel
                ? 'AI online — run ollama pull'
                : groqKeyMissing
                  ? 'AI online — Groq API key missing'
                  : 'AI engine offline'}
      </strong>
      {ready ? (
        <span className="small">
          OCR: {ocrLabel}
          {ocr?.provider === 'ollama' && ocr?.model_pulled && ocr?.inference_ready
            ? ' (local, no cloud)'
            : ''}
          {ollamaWarn && ocr?.runtime_error ? ` · ${ocr.runtime_error}` : ''}
          {' · '}
          Graphology ({personality?.active})
          {personality?.zeina_ready ? ' · IAM MLP loaded' : ''}
          {groqKeyMissing ? ' · add GROQ_API_KEY to ai-service/.env' : ''}
          {ollamaNoModel && ocr?.model ? ` · run: ollama pull ${ocr.model_requested || ocr.model}` : ''}
          {ollamaWarn ? ' · Using TrOCR fallback until you fix Ollama or switch OCR_PROVIDER=trocr' : ''}
        </span>
      ) : (
        <span className="small">
          {status.reason ||
            'Run ai-service\\restart-ai.bat (port 8000), then regrade submissions.'}
          {!status.useAi && ' (USE_AI=0)'}
        </span>
      )}
    </div>
  );
}
