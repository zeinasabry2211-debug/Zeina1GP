import path from 'path';
import fs from 'fs';
import { Submission } from '../models/Submission.js';
import { Exam } from '../models/Exam.js';
import { PersonalityProfile } from '../models/PersonalityProfile.js';
import { Grade } from '../models/Grade.js';
import { runStubGrading } from './gradingStub.js';

const AI_URL = (process.env.AI_SERVICE_URL || 'http://localhost:8000').replace(/\/$/, '');
const USE_AI = process.env.USE_AI !== '0';

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function uploadsPathFromUrl(rawImageUrl) {
  if (!rawImageUrl) return null;
  try {
    const u = new URL(rawImageUrl);
    const name = path.basename(u.pathname);
    if (!name) return null;
    return path.join(process.cwd(), 'uploads', name);
  } catch {
    const name = path.basename(rawImageUrl);
    return path.join(process.cwd(), 'uploads', name);
  }
}

async function callAiGrade({ imagePath, exam }) {
  const res = await fetch(`${AI_URL}/grade`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      image_path: path.resolve(imagePath),
      model_answer_text: exam.modelAnswerText || '',
      keywords: (exam.keywords || []).map((k) => ({ text: k.text, weight: k.weight ?? 1 })),
      max_score: 100,
      personality_weight: exam.personalityWeight ?? 0.05,
    }),
    signal: AbortSignal.timeout(300000),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || err.message || `AI service HTTP ${res.status}`);
  }
  return res.json();
}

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

export async function aiServiceHealthy() {
  try {
    const res = await fetch(`${AI_URL}/health`, { signal: AbortSignal.timeout(5000) });
    if (!res.ok) return false;
    const body = await res.json().catch(() => ({}));
    return isAiHealthReady(body);
  } catch {
    return false;
  }
}

function snapshotAiEngine(result) {
  if (!result?.engine) return undefined;
  const engine = { ...result.engine };
  if (result.ocr_error) engine.ocr_error = result.ocr_error;
  return engine;
}

function canGrade(sub) {
  return sub && (sub.status === 'pending' || sub.status === 'processing');
}

/**
 * Real pipeline via Python AI service (Ollama / TrOCR / cloud OCR + graphology MLP + semantic grading).
 */
export async function runAiGrading(submissionId) {
  const sub = await Submission.findById(submissionId);
  if (!canGrade(sub)) return;

  const exam = await Exam.findById(sub.examId).lean();
  if (!exam) return;

  const imagePath = uploadsPathFromUrl(sub.rawImageUrl);
  if (!imagePath || !fs.existsSync(imagePath)) {
    console.error('AI grading: image missing', submissionId, imagePath);
    await Submission.findByIdAndUpdate(submissionId, { status: 'pending', $unset: { processingStep: '' } });
    return runStubGrading(submissionId);
  }

  sub.status = 'processing';
  sub.processingStep = 'reading';
  await sub.save();

  let result;
  try {
    result = await callAiGrade({ imagePath, exam });
  } catch (err) {
    console.error('AI grading failed, falling back to stub:', err.message);
    await Submission.findByIdAndUpdate(submissionId, {
      status: 'pending',
      $unset: { processingStep: '' },
    });
    return runStubGrading(submissionId);
  }

  const details = result.grading_details || {};

  sub.extractedText = result.extracted_text || '';
  sub.gradingSource = 'ai';
  sub.aiEngine = snapshotAiEngine(result);
  sub.processingStep = 'analyzing';
  await sub.save();
  await sleep(400);

  const traits = result.traits || {};
  await PersonalityProfile.findOneAndUpdate(
    { submissionId: sub._id },
    {
      $set: {
        submissionId: sub._id,
        openness: traits.openness ?? 0.5,
        conscientiousness: traits.conscientiousness ?? 0.5,
        extraversion: traits.extraversion ?? 0.5,
        agreeableness: traits.agreeableness ?? 0.5,
        neuroticism: traits.neuroticism ?? 0.5,
      },
    },
    { upsert: true, new: true }
  );

  sub.processingStep = 'scoring';
  await sub.save();
  await sleep(300);

  const semanticScore = Number(result.semantic_score) || 0;
  const personalityAdjustment = Number(result.personality_adjustment) || 0;
  const finalScore = Number(result.final_score) || 0;
  const comments = result.teacher_comments || '';

  await Grade.findOneAndUpdate(
    { submissionId: sub._id },
    {
      $set: {
        submissionId: sub._id,
        semanticScore,
        personalityAdjustment,
        finalScore,
        teacherComments: comments,
        matchedKeywords: details.matched_keywords || [],
        missingKeywords: details.missing_keywords || [],
        cosineSimilarity: details.cosine_similarity,
        keywordCoverage: details.keyword_coverage,
      },
    },
    { upsert: true, new: true }
  );

  await Submission.findByIdAndUpdate(sub._id, {
    status: 'graded',
    gradingSource: 'ai',
    aiEngine: snapshotAiEngine(result),
    $unset: { processingStep: '' },
  });

  const engine = result.engine || {};
  console.log(
    `[graded:ai] ${submissionId} OCR=${engine.ocr?.provider || engine.ocr?.active} model=${engine.ocr?.model || '—'} personality=${engine.personality?.active}`
  );
}

/** Reset to pending and run AI (or stub) grading again — for teachers after fixing AI service. */
export async function regradeSubmission(submissionId) {
  const sub = await Submission.findById(submissionId);
  if (!sub) throw new Error('Submission not found');
  await Submission.findByIdAndUpdate(submissionId, {
    status: 'pending',
    $unset: { processingStep: '' },
  });
  if (USE_AI && (await aiServiceHealthy())) {
    await runAiGrading(submissionId);
  } else {
    if (USE_AI) console.warn('AI service unavailable — using stub grading');
    await runStubGrading(submissionId);
  }
}

export function queueGrading(submissionId) {
  setImmediate(async () => {
    try {
      if (USE_AI && (await aiServiceHealthy())) {
        await runAiGrading(submissionId);
      } else {
        if (USE_AI) {
          console.warn(
            `[grading:stub] AI at ${AI_URL} not reachable — start ai-service\\start-ai.bat then regrade submissions`
          );
        }
        await runStubGrading(submissionId);
      }
    } catch (err) {
      console.error('Grading failed', submissionId, err);
      await Submission.findByIdAndUpdate(submissionId, {
        status: 'pending',
        $unset: { processingStep: '' },
      }).catch(() => {});
    }
  });
}
