/** Labels and helpers for AI vs stub grading and OCR engine metadata. */

function isVisionFallback(ocr) {
  return Boolean(ocr?.vision_fallback);
}

export function ocrProviderLabel(aiEngine) {
  const ocr = aiEngine?.ocr;
  if (!ocr) return 'OCR';
  if (isVisionFallback(ocr)) {
    const primary = ocr.ocr_primary || 'cloud';
    return `TrOCR (${ocr.ocr_active || 'local'}) — ${primary} fallback`;
  }
  if (ocr.provider === 'groq' || ocr.active === 'groq') {
    const model = ocr.model;
    return model ? `Groq (${model})` : 'Groq vision';
  }
  if (ocr.provider === 'ollama' || ocr.active === 'ollama') {
    const model = ocr.model;
    return model ? `Ollama (${model})` : 'Ollama vision';
  }
  const active = ocr.active || ocr.source || 'TrOCR';
  const lines = ocr.line_count;
  return lines > 1 ? `TrOCR (${active}, ${lines} lines)` : `TrOCR (${active})`;
}

export function ocrSectionTitle(aiEngine) {
  const ocr = aiEngine?.ocr;
  if (isVisionFallback(ocr)) {
    return `Recognized text (TrOCR — ${ocr.ocr_primary || 'cloud'} fallback)`;
  }
  if (ocr?.provider === 'groq' || ocr?.active === 'groq') {
    return 'Recognized text (Groq vision OCR)';
  }
  if (ocr?.provider === 'ollama' || ocr?.active === 'ollama') {
    return 'Recognized text (Ollama local OCR)';
  }
  if (ocr?.provider === 'trocr' && ocr?.active === 'finetuned') {
    return 'Recognized text (TrOCR — IAM finetuned)';
  }
  if (ocr?.provider === 'trocr' || ocr?.active) {
    return 'Recognized text (TrOCR)';
  }
  return 'Recognized text';
}

export function ocrMetaHint(aiEngine) {
  const ocr = aiEngine?.ocr;
  if (!ocr) return null;
  const parts = [];
  if (ocr.provider === 'groq' || ocr.provider === 'ollama' || ocr.active === 'groq' || ocr.active === 'ollama') {
    if (ocr.ocr_infer_ms) parts.push(`${ocr.ocr_infer_ms} ms`);
  } else if (ocr.line_count > 1) {
    parts.push(`${ocr.line_count} lines`);
  }
  if (ocr.layout && !['groq_vision', 'ollama_vision'].includes(ocr.layout)) {
    parts.push(ocr.layout);
  }
  return parts.length ? parts.join(' · ') : null;
}

export function isOcrFailureText(text) {
  if (!text) return false;
  return (
    text.startsWith('[OCR could not read') ||
    text.startsWith('[Groq could not transcribe') ||
    text.startsWith('[Ollama could not transcribe') ||
    text.startsWith('[Cloud vision unavailable') ||
    text.startsWith('[handwritten simulation]') ||
    text.startsWith('[DEMO — AI service was offline')
  );
}

export function gradingSourceShort(submission) {
  if (!submission) return '—';
  if (submission.gradingSource === 'stub') return 'Demo';
  if (submission.gradingSource !== 'ai') return '—';
  const ocr = submission.aiEngine?.ocr;
  if (ocr?.provider === 'groq' || ocr?.active === 'groq') {
    return ocr.model ? `AI · ${ocr.model.split('/').pop()}` : 'AI · Groq';
  }
  if (ocr?.provider === 'ollama' || ocr?.active === 'ollama') {
    return ocr.model ? `AI · ${ocr.model}` : 'AI · Ollama';
  }
  if (ocr?.provider === 'trocr' && ocr?.active === 'finetuned') {
    return 'AI · TrOCR finetuned';
  }
  if (ocr?.active) return `AI · ${ocr.active}`;
  return 'AI';
}

export function listSubmissionGradingTag(submission) {
  if (submission?.gradingSource === 'stub') return ' (demo)';
  if (submission?.gradingSource === 'ai') {
    const short = gradingSourceShort(submission);
    return short !== 'AI' ? ` (${short})` : ' (AI)';
  }
  return '';
}
