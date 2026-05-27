import {
  isOcrFailureText,
  ocrMetaHint,
  ocrSectionTitle,
} from '../constants/gradingEngine.js';

export default function ExtractedTextPanel({
  extractedText,
  aiEngine,
  headingLevel = 'h2',
  showTip = true,
}) {
  if (!extractedText) return null;

  const Title = headingLevel;
  const failed = isOcrFailureText(extractedText);
  const hint = ocrMetaHint(aiEngine);
  const ocr = aiEngine?.ocr;
  const apiError = aiEngine?.ocr_error || ocr?.vision_error || ocr?.runtime_error;
  const quotaFallback = ocr?.vision_fallback;

  return (
    <section className="panel stack">
      <Title>{ocrSectionTitle(aiEngine)}</Title>
      <p className="muted small">
        Text extracted from the uploaded page — used with the model answer for semantic scoring.
        {hint ? ` ${hint}.` : ''}
      </p>
      {quotaFallback && !failed && (
        <p className="engine-badge__warn small">
          Primary OCR failed; this text came from finetuned TrOCR fallback. Check Ollama or sync
          TrOCR weights (sync_zeina_models.py).
        </p>
      )}
      {failed && showTip && (
        <p className="engine-badge__warn small">
          {apiError
            ? `OCR error: ${apiError}`
            : 'Tip: use a clear photo of handwritten text, good lighting, then regrade.'}
        </p>
      )}
      <pre className="extracted">{extractedText}</pre>
    </section>
  );
}
