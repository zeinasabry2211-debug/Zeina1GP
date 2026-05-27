import { Submission } from '../models/Submission.js';
import { Exam } from '../models/Exam.js';
import { PersonalityProfile } from '../models/PersonalityProfile.js';
import { Grade } from '../models/Grade.js';

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function stripHtml(html) {
  if (!html) return '';
  return html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
}

function tokenize(text) {
  return text
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter(Boolean);
}

function overlapScore(modelPlain, studentText) {
  const a = new Set(tokenize(modelPlain));
  const b = new Set(tokenize(studentText));
  if (a.size === 0) return 50;
  let hit = 0;
  for (const t of b) if (a.has(t)) hit++;
  const ratio = hit / a.size;
  return Math.min(100, Math.round(40 + ratio * 55));
}

function keywordBonus(keywords, studentText) {
  if (!keywords?.length) return 0;
  const lower = studentText.toLowerCase();
  let bonus = 0;
  for (const k of keywords) {
    if (lower.includes((k.text || '').toLowerCase())) bonus += (k.weight ?? 1) * 3;
  }
  return Math.min(15, bonus);
}

function randomTrait() {
  return Math.round((0.25 + Math.random() * 0.65) * 1000) / 1000;
}

function buildFeedback(traits, semanticScore, adj) {
  const parts = [];
  if (traits.openness > 0.65) parts.push('Your ideas show high openness to new concepts.');
  else if (traits.openness < 0.35) parts.push('Try exploring alternative angles to deepen your answers.');
  if (traits.conscientiousness > 0.65) parts.push('Your structure reflects strong conscientiousness.');
  if (traits.neuroticism > 0.65) parts.push('The writing style suggests elevated stress or urgency during the exam.');
  if (traits.neuroticism < 0.35) parts.push('The tone appears calm and steady under exam conditions.');
  parts.push(
    `Knowledge score was ${semanticScore.toFixed(0)}; presentation adjustment ${adj >= 0 ? '+' : ''}${adj.toFixed(1)} points.`
  );
  return parts.join(' ');
}

/**
 * Simulates TrOCR → ResNet → NLP → fusion. Updates DB progressively.
 */
function canGrade(sub) {
  return sub && (sub.status === 'pending' || sub.status === 'processing');
}

export async function runStubGrading(submissionId) {
  const sub = await Submission.findById(submissionId);
  if (!canGrade(sub)) return;

  const exam = await Exam.findById(sub.examId).lean();
  if (!exam) return;

  sub.status = 'processing';
  sub.processingStep = 'reading';
  await sub.save();
  await sleep(800 + Math.random() * 700);

  const modelPlain = stripHtml(exam.modelAnswerText);
  const fakeOcr =
    '[DEMO — AI service was offline when this was graded] ' +
    modelPlain.slice(0, 120) +
    ' … (stub text, not TrOCR)';

  sub.extractedText = fakeOcr;
  sub.gradingSource = 'stub';
  sub.aiEngine = undefined;
  sub.processingStep = 'analyzing';
  await sub.save();
  await sleep(700 + Math.random() * 600);

  const traits = {
    openness: randomTrait(),
    conscientiousness: randomTrait(),
    extraversion: randomTrait(),
    agreeableness: randomTrait(),
    neuroticism: randomTrait(),
  };

  await PersonalityProfile.findOneAndUpdate(
    { submissionId: sub._id },
    { $set: { ...traits, submissionId: sub._id } },
    { upsert: true, new: true }
  );

  sub.processingStep = 'scoring';
  await sub.save();
  await sleep(600 + Math.random() * 500);

  let semanticScore = overlapScore(modelPlain, fakeOcr) + keywordBonus(exam.keywords, fakeOcr);
  semanticScore = Math.min(100, Math.round(semanticScore));

  const stressSignal = traits.neuroticism - 0.5;
  const personalityAdjustment = Math.round(stressSignal * 20 * (exam.personalityWeight ?? 0.05) * 10) / 10;
  let finalScore = Math.round(semanticScore + personalityAdjustment);
  finalScore = Math.max(0, Math.min(100, finalScore));

  const comments = buildFeedback(traits, semanticScore, personalityAdjustment);

  await Grade.findOneAndUpdate(
    { submissionId: sub._id },
    {
      $set: {
        submissionId: sub._id,
        semanticScore,
        personalityAdjustment,
        finalScore,
        teacherComments: comments,
      },
    },
    { upsert: true, new: true }
  );

  await Submission.findByIdAndUpdate(sub._id, {
    status: 'graded',
    gradingSource: 'stub',
    $unset: { processingStep: '', aiEngine: '' },
  });

  console.log(`[graded:stub] ${submissionId} — demo OCR text (AI service was offline)`);
}

export function queueStubProcessing(submissionId) {
  setImmediate(() => {
    runStubGrading(submissionId).catch((err) => console.error('Stub grading failed', submissionId, err));
  });
}
