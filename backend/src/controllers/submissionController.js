import path from 'path';
import { Submission } from '../models/Submission.js';
import { Exam } from '../models/Exam.js';
import { ClassGroup } from '../models/ClassGroup.js';
import { ClassMembership } from '../models/ClassMembership.js';
import { Grade } from '../models/Grade.js';
import { PersonalityProfile } from '../models/PersonalityProfile.js';
import { User } from '../models/User.js';
import { queueGrading } from '../services/gradingService.js';

function publicUploadUrl(req, filename) {
  const base = `${req.protocol}://${req.get('host')}`;
  return `${base}/uploads/${filename}`;
}

export async function createStudentSubmission(req, res, next) {
  try {
    const { examId } = req.body;
    if (!req.file) return res.status(400).json({ message: 'Image file required' });
    if (!examId) return res.status(400).json({ message: 'examId required' });

    const exam = await Exam.findById(examId).lean();
    if (!exam) return res.status(404).json({ message: 'Exam not found' });

    const member = await ClassMembership.findOne({ classId: exam.classId, studentId: req.user.userId });
    if (!member) return res.status(403).json({ message: 'Not enrolled in this class' });

    const url = publicUploadUrl(req, req.file.filename);
    const sub = await Submission.create({
      examId,
      studentId: req.user.userId,
      rawImageUrl: url,
      status: 'pending',
    });
    queueGrading(sub._id);
    res.status(201).json(sub);
  } catch (e) {
    next(e);
  }
}

/** Teacher uploads batch: fields examId, optional studentIds (JSON array string) matching files order */
export async function teacherBatchUpload(req, res, next) {
  try {
    const examId = req.body.examId;
    if (!examId) return res.status(400).json({ message: 'examId required' });
    const files = req.files || [];
    if (!files.length) return res.status(400).json({ message: 'At least one file required' });

    const exam = await Exam.findOne({ _id: examId, teacherId: req.user.userId }).lean();
    if (!exam) return res.status(404).json({ message: 'Exam not found' });

    let studentIds = [];
    try {
      if (req.body.studentIds) studentIds = JSON.parse(req.body.studentIds);
    } catch {
      return res.status(400).json({ message: 'studentIds must be JSON array' });
    }
    if (!Array.isArray(studentIds)) studentIds = [];

    const roster = await ClassMembership.find({ classId: exam.classId }).lean();
    const rosterStudentIds = roster.map((r) => r.studentId);
    if (!rosterStudentIds.length)
      return res.status(400).json({ message: 'No students enrolled in this class' });

    const created = [];
    for (let i = 0; i < files.length; i++) {
      const file = files[i];
      let studentId = studentIds[i];
      if (!studentId) studentId = rosterStudentIds[i % rosterStudentIds.length];
      const u = await User.findOne({ _id: studentId, role: 'student' });
      if (!u) continue;
      const member = rosterStudentIds.includes(studentId);
      if (!member) continue;

      const url = publicUploadUrl(req, file.filename);
      const sub = await Submission.create({
        examId,
        studentId,
        rawImageUrl: url,
        status: 'pending',
      });
      queueGrading(sub._id);
      created.push(sub);
    }

    if (!created.length) return res.status(400).json({ message: 'No valid submissions created' });
    res.status(201).json({ submissions: created });
  } catch (e) {
    next(e);
  }
}

export async function listMySubmissions(req, res, next) {
  try {
    const list = await Submission.find({ studentId: req.user.userId })
      .sort({ createdAt: -1 })
      .lean();
    res.json(list);
  } catch (e) {
    next(e);
  }
}

export async function listExamSubmissions(req, res, next) {
  try {
    const { examId } = req.params;
    const exam = await Exam.findOne({ _id: examId, teacherId: req.user.userId }).lean();
    if (!exam) return res.status(404).json({ message: 'Exam not found' });

    const subs = await Submission.find({ examId }).sort({ createdAt: -1 }).lean();
    const studentIds = [...new Set(subs.map((s) => s.studentId))];
    const students = await User.find({ _id: { $in: studentIds } }).select('fullName email').lean();
    const map = Object.fromEntries(students.map((s) => [s._id, s]));
    const subIds = subs.map((s) => s._id);
    const grades = await Grade.find({ submissionId: { $in: subIds } }).select('submissionId finalScore').lean();
    const gradeBySub = Object.fromEntries(grades.map((g) => [g.submissionId, g.finalScore]));
    res.json(
      subs.map((s) => ({
        ...s,
        student: map[s.studentId] || null,
        finalScore: gradeBySub[s._id] ?? null,
      }))
    );
  } catch (e) {
    next(e);
  }
}

export async function getSubmissionResult(req, res, next) {
  try {
    const { submissionId } = req.params;
    const sub = await Submission.findById(submissionId).lean();
    if (!sub) return res.status(404).json({ message: 'Not found' });

    if (sub.studentId !== req.user.userId && req.user.role !== 'teacher')
      return res.status(403).json({ message: 'Forbidden' });

    if (req.user.role === 'teacher') {
      const exam = await Exam.findOne({ _id: sub.examId, teacherId: req.user.userId });
      if (!exam) return res.status(403).json({ message: 'Forbidden' });
    }

    const [grade, profile, exam] = await Promise.all([
      Grade.findOne({ submissionId: sub._id }).lean(),
      PersonalityProfile.findOne({ submissionId: sub._id }).lean(),
      Exam.findById(sub.examId).lean(),
    ]);

    res.json({ submission: sub, grade, personalityProfile: profile, exam });
  } catch (e) {
    next(e);
  }
}

export async function getClassGroupForTeacher(classId, teacherId) {
  return ClassGroup.findOne({ _id: classId, teacherId });
}
