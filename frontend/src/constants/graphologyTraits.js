import { ocrProviderLabel } from './gradingEngine.js';

/** Graphology style dimensions (maps to DB Big Five keys). */
export const GRAPHLOGY_TRAITS = [
  {
    key: 'openness',
    short: 'Variation',
    full: 'Expressive variation',
    description: 'Size and spacing variability in the writing line.',
  },
  {
    key: 'conscientiousness',
    short: 'Structure',
    full: 'Structure & control',
    description: 'Slant consistency, margins, and baseline regularity.',
  },
  {
    key: 'extraversion',
    short: 'Energy',
    full: 'Energy & pressure',
    description: 'Stroke pressure, speed, and ink density.',
  },
  {
    key: 'agreeableness',
    short: 'Harmony',
    full: 'Baseline harmony',
    description: 'Smoothness and evenness of the writing baseline.',
  },
  {
    key: 'neuroticism',
    short: 'Tension',
    full: 'Tension & irregularity',
    description: 'Shakiness, erratic spacing, and irregular forms.',
  },
];

export function traitsToRadar(profile) {
  if (!profile) return null;
  return GRAPHLOGY_TRAITS.map((t) => ({
    trait: t.short,
    full: t.full,
    key: t.key,
    value: Math.round((profile[t.key] ?? 0) * 100),
  }));
}

export function traitsToTable(profile) {
  if (!profile) return [];
  return GRAPHLOGY_TRAITS.map((t) => ({
    ...t,
    percent: Math.round((profile[t.key] ?? 0) * 100),
  }));
}

export function isDemoGrading(submission) {
  if (!submission) return false;
  if (submission.gradingSource === 'stub') return true;
  const text = submission.extractedText || '';
  return (
    text.includes('[handwritten simulation]') ||
    text.includes('[DEMO — AI service was offline') ||
    text.includes('[Ollama could not transcribe') ||
    text.includes('[Groq could not transcribe') ||
    text.includes('[Gemini could not transcribe') ||
    text.includes('[Cloud vision unavailable') ||
    text.includes('stub text, not TrOCR')
  );
}

export function gradingSourceLabel(submission) {
  if (!submission?.gradingSource) return null;
  if (submission.gradingSource === 'ai') {
    const ocr = ocrProviderLabel(submission.aiEngine);
    return `AI pipeline (${ocr} + graphology MLP + semantic score)`;
  }
  if (submission.gradingSource === 'stub') return 'Offline demo (AI unavailable)';
  return submission.gradingSource;
}
