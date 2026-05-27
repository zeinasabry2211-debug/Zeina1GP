import { ClassGroup } from '../models/ClassGroup.js';
import { ClassMembership } from '../models/ClassMembership.js';
import { User } from '../models/User.js';

export async function createClass(req, res, next) {
  try {
    const { className } = req.body;
    const cg = await ClassGroup.create({
      className: String(className || '').trim() || 'Untitled class',
      teacherId: req.user.userId,
    });
    res.status(201).json(cg);
  } catch (e) {
    next(e);
  }
}

export async function listTeacherClasses(req, res, next) {
  try {
    const list = await ClassGroup.find({ teacherId: req.user.userId }).sort({ className: 1 }).lean();
    res.json(list);
  } catch (e) {
    next(e);
  }
}

export async function addStudentToClass(req, res, next) {
  try {
    const { classId } = req.params;
    const { studentId, studentEmail } = req.body;
    const cg = await ClassGroup.findOne({ _id: classId, teacherId: req.user.userId });
    if (!cg) return res.status(404).json({ message: 'Class not found' });

    let sid = studentId;
    if (!sid && studentEmail) {
      const u = await User.findOne({ email: String(studentEmail).toLowerCase(), role: 'student' });
      if (!u) return res.status(404).json({ message: 'Student not found' });
      sid = u._id;
    }
    if (!sid) return res.status(400).json({ message: 'studentId or studentEmail required' });

    const student = await User.findOne({ _id: sid, role: 'student' });
    if (!student) return res.status(400).json({ message: 'Invalid student' });

    await ClassMembership.findOneAndUpdate(
      { classId, studentId: sid },
      { $setOnInsert: { classId, studentId: sid } },
      { upsert: true }
    );
    res.status(201).json({ classId, studentId: sid });
  } catch (e) {
    if (e.code === 11000) return res.status(409).json({ message: 'Already enrolled' });
    next(e);
  }
}

export async function listClassStudents(req, res, next) {
  try {
    const { classId } = req.params;
    const cg = await ClassGroup.findOne({ _id: classId, teacherId: req.user.userId });
    if (!cg) return res.status(404).json({ message: 'Class not found' });

    const members = await ClassMembership.find({ classId }).lean();
    const ids = members.map((m) => m.studentId);
    const users = await User.find({ _id: { $in: ids } }).select('fullName email').lean();
    res.json(users);
  } catch (e) {
    next(e);
  }
}
