import { Exam } from '../models/Exam.js';
import { ClassGroup } from '../models/ClassGroup.js';
import { ClassMembership } from '../models/ClassMembership.js';

async function assertTeacherOwnsClass(teacherId, classId) {
  const cg = await ClassGroup.findOne({ _id: classId, teacherId });
  return cg;
}

export async function createExam(req, res, next) {
  try {
    const { classId, title, modelAnswerText, personalityWeight, keywords } = req.body;
    const cg = await assertTeacherOwnsClass(req.user.userId, classId);
    if (!cg) return res.status(404).json({ message: 'Class not found' });

    const exam = await Exam.create({
      classId,
      teacherId: req.user.userId,
      title: String(title || '').trim() || 'Untitled exam',
      modelAnswerText: String(modelAnswerText ?? ''),
      personalityWeight: Math.min(1, Math.max(0, Number(personalityWeight ?? 0.05))),
      keywords: Array.isArray(keywords) ? keywords : [],
    });
    res.status(201).json(exam);
  } catch (e) {
    next(e);
  }
}

export async function updateExam(req, res, next) {
  try {
    const { examId } = req.params;
    const exam = await Exam.findOne({ _id: examId, teacherId: req.user.userId });
    if (!exam) return res.status(404).json({ message: 'Exam not found' });

    const { title, modelAnswerText, personalityWeight, keywords } = req.body;
    if (title !== undefined) exam.title = String(title).trim() || exam.title;
    if (modelAnswerText !== undefined) exam.modelAnswerText = String(modelAnswerText);
    if (personalityWeight !== undefined)
      exam.personalityWeight = Math.min(1, Math.max(0, Number(personalityWeight)));
    if (keywords !== undefined) exam.keywords = Array.isArray(keywords) ? keywords : [];
    await exam.save();
    res.json(exam);
  } catch (e) {
    next(e);
  }
}

export async function listTeacherExams(req, res, next) {
  try {
    const { classId } = req.query;
    const q = { teacherId: req.user.userId };
    if (classId) q.classId = classId;
    const list = await Exam.find(q).sort({ createdAt: -1 }).lean();
    res.json(list);
  } catch (e) {
    next(e);
  }
}

export async function getExam(req, res, next) {
  try {
    const { examId } = req.params;
    const exam = await Exam.findById(examId).lean();
    if (!exam) return res.status(404).json({ message: 'Exam not found' });

    if (exam.teacherId === req.user.userId) return res.json(exam);

    const member = await ClassMembership.findOne({ classId: exam.classId, studentId: req.user.userId });
    if (req.user.role === 'student' && member) return res.json(exam);

    return res.status(403).json({ message: 'Forbidden' });
  } catch (e) {
    next(e);
  }
}

/** Exams for classes the student is enrolled in */
export async function listStudentExams(req, res, next) {
  try {
    const memberships = await ClassMembership.find({ studentId: req.user.userId }).lean();
    const classIds = memberships.map((m) => m.classId);
    const exams = await Exam.find({ classId: { $in: classIds } }).sort({ createdAt: -1 }).lean();
    res.json(exams);
  } catch (e) {
    next(e);
  }
}
