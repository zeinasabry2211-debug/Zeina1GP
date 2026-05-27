const AI_URL = (process.env.AI_SERVICE_URL || 'http://localhost:8000').replace(/\/$/, '');

function isAiHealthReady(body) {
  if (!body || body.status !== 'ok') return false;
  const ocr = body.ocr || {};
  if (ocr.provider === 'ollama' && ocr.ollama_running === false) return false;
  if (ocr.provider === 'groq' && ocr.api_key_configured === false) return false;
  if (ocr.provider === 'trocr' && ocr.finetuned_available === false && ocr.active === 'finetuned') {
    return false;
  }
  return true;
}

/** Proxy AI /health so the UI can show whether real grading is available. */
export async function getAiStatus(_req, res) {
  const useAi = process.env.USE_AI !== '0';
  if (!useAi) {
    return res.json({
      useAi: false,
      available: false,
      reason: 'USE_AI=0 in backend/.env — stub grading only',
    });
  }

  try {
    const r = await fetch(`${AI_URL}/health`, { signal: AbortSignal.timeout(15000) });
    const health = await r.json().catch(() => ({}));
    const ready = r.ok && isAiHealthReady(health);
    let reason;
    if (!r.ok) reason = `AI HTTP ${r.status}`;
    else if (health?.ocr?.provider === 'ollama' && health?.ocr?.ollama_running === false) {
      reason = 'Ollama not running — install from https://ollama.com and start the app';
    } else if (health?.ocr?.provider === 'ollama' && health?.ocr?.model_pulled === false) {
      reason = `Ollama model missing — run: ollama pull ${health?.ocr?.model_requested || health?.ocr?.model || 'llama3.2-vision'}`;
    } else if (health?.ocr?.provider === 'ollama' && health?.ocr?.inference_ready === false) {
      reason = health?.ocr?.runtime_error || 'Ollama model cannot load (usually not enough RAM)';
    } else if (health?.ocr?.provider === 'trocr' && health?.ocr?.finetuned_available === false) {
      reason = 'TrOCR finetuned weights missing — run ai-service/sync_zeina_models.py';
    } else if (health?.ocr?.provider === 'groq' && health?.ocr?.api_key_configured === false) {
      reason = 'GROQ_API_KEY missing in ai-service/.env';
    } else if (!isAiHealthReady(health)) reason = 'AI health check failed';

    const warning =
      ready && health?.ocr?.provider === 'ollama' && health?.ocr?.inference_ready === false
        ? health?.ocr?.runtime_error
        : undefined;

    return res.json({
      useAi: true,
      available: ready,
      url: AI_URL,
      health: r.ok ? health : null,
      warning,
      reason: ready ? undefined : reason,
    });
  } catch (err) {
    return res.json({
      useAi: true,
      available: false,
      url: AI_URL,
      reason: err.message || 'AI service not reachable',
    });
  }
}
