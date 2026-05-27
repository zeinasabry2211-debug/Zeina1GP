import { ClassGroup } from '../models/ClassGroup.js';
import { ClassMembership } from '../models/ClassMembership.js';
import { User } from '../models/User.js';
import { Exam } from '../models/Exam.js';
import { Submission } from '../models/Submission.js';
import { Grade } from '../models/Grade.js';
import { PersonalityProfile } from '../models/PersonalityProfile.js';

/** All students enrolled in any of the teacher's classes (deduped). */
export async function listRoster(req, res, next) {
  try {
    const teacherId = req.user.userId;
    const classes = await ClassGroup.find({ teacherId }).lean();
    const classMap = Object.fromEntries(classes.map((c) => [c._id, c.className]));
    const memberships = await ClassMembership.find({ classId: { $in: classes.map((c) => c._id) } }).lean();
    const studentIds = [...new Set(memberships.map((m) => m.studentId))];
    const users = await User.find({ _id: { $in: studentIds }, role: 'student' })
      .select('fullName email')
      .lean();

    const classesByStudent = {};
    for (const m of memberships) {
      if (!classesByStudent[m.studentId]) classesByStudent[m.studentId] = [];
      classesByStudent[m.studentId].push({ classId: m.classId, className: classMap[m.classId] });
    }

    res.json(
      users.map((u) => ({
        _id: u._id,
        fullName: u.fullName,
        email: u.email,
        classes: classesByStudent[u._id] || [],
      }))
    );
  } catch (e) {
    next(e);
  }
}

/** Submissions for one student across this teacher's exams only (with grades + profiles). */
export async function listStudentSubmissionsForTeacher(req, res, next) {
  try {
    const { studentId } = req.params;
    const teacherId = req.user.userId;

    const teacherClassIds = await ClassGroup.find({ teacherId }).distinct('_id');
    const enrolled = await ClassMembership.findOne({
      classId: { $in: teacherClassIds },
      studentId,
    }).lean();
    if (!enrolled) return res.status(403).json({ message: 'Student is not in any of your classes' });

    const exams = await Exam.find({ teacherId }).select('_id title personalityWeight').lean();
    const examIds = exams.map((e) => e._id);
    const examMeta = Object.fromEntries(exams.map((e) => [e._id, { title: e.title, personalityWeight: e.personalityWeight }]));

    const subs = await Submission.find({ studentId, examId: { $in: examIds } })
      .sort({ createdAt: -1 })
      .lean();
    const subIds = subs.map((s) => s._id);
    const [grades, profiles] = await Promise.all([
      Grade.find({ submissionId: { $in: subIds } }).lean(),
      PersonalityProfile.find({ submissionId: { $in: subIds } }).lean(),
    ]);
    const gradeBy = Object.fromEntries(grades.map((g) => [g.submissionId, g]));
    const profBy = Object.fromEntries(profiles.map((p) => [p.submissionId, p]));

    const student = await User.findOne({ _id: studentId, role: 'student' }).select('fullName email').lean();

    res.json({
      student,
      items: subs.map((s) => {
        const ex = examMeta[s.examId];
        return {
          ...s,
          examTitle: ex?.title,
          examPersonalityWeight: ex?.personalityWeight,
          grade: gradeBy[s._id] || null,
          personalityProfile: profBy[s._id] || null,
        };
      }),
    });
  } catch (e) {
    next(e);
  }
}
