import { Submission } from '../models/Submission.js';
import { Exam } from '../models/Exam.js';
import { Grade } from '../models/Grade.js';
import { PersonalityProfile } from '../models/PersonalityProfile.js';

/** Aggregated progress + chart-friendly series for the logged-in student. */
export async function getMyAnalytics(req, res, next) {
  try {
    const studentId = req.user.userId;
    const subs = await Submission.find({ studentId }).sort({ createdAt: 1 }).lean();
    const examIds = [...new Set(subs.map((s) => s.examId))];
    const exams = await Exam.find({ _id: { $in: examIds } }).select('title').lean();
    const examTitles = Object.fromEntries(exams.map((e) => [e._id, e.title]));

    const subIds = subs.map((s) => s._id);
    const [grades, profiles] = await Promise.all([
      Grade.find({ submissionId: { $in: subIds } }).lean(),
      PersonalityProfile.find({ submissionId: { $in: subIds } }).lean(),
    ]);
    const gradeBy = Object.fromEntries(grades.map((g) => [g.submissionId, g]));
    const profBy = Object.fromEntries(profiles.map((p) => [p.submissionId, p]));

    const timeline = subs.map((s, idx) => {
      const g = gradeBy[s._id];
      return {
        index: idx + 1,
        submissionId: s._id,
        examId: s.examId,
        examTitle: examTitles[s.examId] || 'Exam',
        status: s.status,
        createdAt: s.createdAt,
        finalScore: g?.finalScore ?? null,
        semanticScore: g?.semanticScore ?? null,
        personalityAdjustment: g?.personalityAdjustment ?? null,
      };
    });

    const gradedSubs = subs.filter((s) => s.status === 'graded' && gradeBy[s._id]);
    const scoreSeries = gradedSubs.map((s, i) => ({
      name: `${examTitles[s.examId] || 'Exam'}`.slice(0, 18),
      fullName: examTitles[s.examId] || 'Exam',
      final: gradeBy[s._id].finalScore,
      semantic: gradeBy[s._id].semanticScore,
      presentation: gradeBy[s._id].personalityAdjustment,
    }));

    let latestPersonality = null;
    for (let i = subs.length - 1; i >= 0; i--) {
      const sid = subs[i]._id;
      if (profBy[sid]) {
        latestPersonality = profBy[sid];
        break;
      }
    }

    const traitsAgg = { openness: 0, conscientiousness: 0, extraversion: 0, agreeableness: 0, neuroticism: 0 };
    let traitCount = 0;
    for (const s of gradedSubs) {
      const p = profBy[s._id];
      if (!p) continue;
      traitCount += 1;
      traitsAgg.openness += p.openness;
      traitsAgg.conscientiousness += p.conscientiousness;
      traitsAgg.extraversion += p.extraversion;
      traitsAgg.agreeableness += p.agreeableness;
      traitsAgg.neuroticism += p.neuroticism;
    }
    const traitAverages =
      traitCount > 0
        ? Object.fromEntries(Object.entries(traitsAgg).map(([k, v]) => [k, Math.round((v / traitCount) * 1000) / 1000]))
        : null;

    res.json({
      timeline,
      scoreSeries,
      latestPersonality,
      traitAverages,
      counts: {
        total: subs.length,
        graded: gradedSubs.length,
        pending: subs.filter((s) => s.status === 'pending' || s.status === 'processing').length,
      },
    });
  } catch (e) {
    next(e);
  }
}
