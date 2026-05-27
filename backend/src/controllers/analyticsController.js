import { ClassGroup } from '../models/ClassGroup.js';
import { Exam } from '../models/Exam.js';
import { Submission } from '../models/Submission.js';
import { PersonalityProfile } from '../models/PersonalityProfile.js';

function avg(arr) {
  if (!arr.length) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

export async function classPersonalitySnapshot(req, res, next) {
  try {
    const { classId } = req.params;
    const cg = await ClassGroup.findOne({ _id: classId, teacherId: req.user.userId });
    if (!cg) return res.status(404).json({ message: 'Class not found' });

    const exams = await Exam.find({ classId }).select('_id').lean();
    const examIds = exams.map((e) => e._id);
    const subs = await Submission.find({ examId: { $in: examIds }, status: 'graded' }).select('_id').lean();
    const subIds = subs.map((s) => s._id);
    const profiles = await PersonalityProfile.find({ submissionId: { $in: subIds } }).lean();

    if (!profiles.length) {
      return res.json({
        classId,
        sampleSize: 0,
        averages: null,
        narrative: 'No graded handwriting style profiles yet for this class.',
      });
    }

    const n = profiles.length;
    const averages = {
      openness: avg(profiles.map((p) => p.openness)),
      conscientiousness: avg(profiles.map((p) => p.conscientiousness)),
      extraversion: avg(profiles.map((p) => p.extraversion)),
      agreeableness: avg(profiles.map((p) => p.agreeableness)),
      neuroticism: avg(profiles.map((p) => p.neuroticism)),
    };

    const highStressPct = Math.round(
      (profiles.filter((p) => p.neuroticism >= 0.65).length / n) * 100
    );
    const narrative =
      `${highStressPct}% of graded scripts in this class showed elevated tension/irregularity (graphology proxy). ` +
      `Class averages — variation ${averages.openness.toFixed(2)}, structure ${averages.conscientiousness.toFixed(2)}, ` +
      `energy ${averages.extraversion.toFixed(2)}, harmony ${averages.agreeableness.toFixed(2)}, tension ${averages.neuroticism.toFixed(2)}.`;

    res.json({
      classId,
      sampleSize: n,
      averages,
      highStressPct,
      narrative,
    });
  } catch (e) {
    next(e);
  }
}
