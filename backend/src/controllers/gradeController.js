import { Submission } from '../models/Submission.js';
import { Exam } from '../models/Exam.js';
import { Grade } from '../models/Grade.js';
import { AuditLog } from '../models/AuditLog.js';
import { regradeSubmission } from '../services/gradingService.js';

/** Re-run AI grading pipeline on a submission (pending or re-process after AI was offline). */
export async function triggerRegrade(req, res, next) {
  try {
    const { submissionId } = req.params;
    const sub = await Submission.findById(submissionId);
    if (!sub) return res.status(404).json({ message: 'Submission not found' });

    const exam = await Exam.findOne({ _id: sub.examId, teacherId: req.user.userId });
    if (!exam) return res.status(403).json({ message: 'Forbidden' });

    res.status(202).json({ message: 'Grading started', submissionId });
    setImmediate(() => {
      regradeSubmission(submissionId).catch((err) =>
        console.error('Regrade failed', submissionId, err)
      );
    });
  } catch (e) {
    next(e);
  }
}

export async function overrideGrade(req, res, next) {
  try {
    const { submissionId } = req.params;
    const { finalScore, reasonForChange } = req.body;

    const sub = await Submission.findById(submissionId);
    if (!sub) return res.status(404).json({ message: 'Submission not found' });

    const exam = await Exam.findOne({ _id: sub.examId, teacherId: req.user.userId });
    if (!exam) return res.status(403).json({ message: 'Forbidden' });

    const score = Number(finalScore);
    if (Number.isNaN(score) || score < 0 || score > 100)
      return res.status(400).json({ message: 'finalScore must be 0–100' });

    let grade = await Grade.findOne({ submissionId });
    const oldScore = grade ? grade.finalScore : null;
    if (oldScore === null) return res.status(400).json({ message: 'No grade to override yet' });

    await AuditLog.create({
      submissionId,
      teacherId: req.user.userId,
      oldScore,
      newScore: score,
      reasonForChange: String(reasonForChange || ''),
    });

    grade.finalScore = Math.round(score);
    grade.teacherComments =
      (grade.teacherComments ? grade.teacherComments + '\n\n' : '') +
      `[Manual override by teacher] ${String(reasonForChange || 'No reason provided')}`;
    await grade.save();

    res.json(grade);
  } catch (e) {
    next(e);
  }
}
