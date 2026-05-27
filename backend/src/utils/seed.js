import 'dotenv/config';
import bcrypt from 'bcryptjs';
import fs from 'fs';
import path from 'path';
import mongoose from 'mongoose';
import { connectDb } from '../config/db.js';
import { User } from '../models/User.js';
import { ClassGroup } from '../models/ClassGroup.js';
import { ClassMembership } from '../models/ClassMembership.js';
import { Exam } from '../models/Exam.js';
import { Submission } from '../models/Submission.js';
import { PersonalityProfile } from '../models/PersonalityProfile.js';
import { Grade } from '../models/Grade.js';
import { AuditLog } from '../models/AuditLog.js';

const DEMO_EMAILS = ['zeina@bue.edu.eg', 'student@bue.edu.eg', 'student2@bue.edu.eg'];

async function main() {
  await connectDb();

  const raw = mongoose.connection.collection('users');
  await raw.dropIndex('user_id_1').catch(() => {});

  const demoUsers = await User.find({ email: { $in: DEMO_EMAILS } }).select('_id').lean();
  const demoIds = demoUsers.map((u) => u._id);
  const demoClasses = await ClassGroup.find({ teacherId: { $in: demoIds } }).select('_id').lean();
  const classIds = demoClasses.map((c) => c._id);
  const demoExams = await Exam.find({ $or: [{ teacherId: { $in: demoIds } }, { classId: { $in: classIds } }] })
    .select('_id')
    .lean();
  const examIds = demoExams.map((e) => e._id);
  const demoSubs = await Submission.find({
    $or: [{ studentId: { $in: demoIds } }, { examId: { $in: examIds } }],
  })
    .select('_id')
    .lean();
  const subIds = demoSubs.map((s) => s._id);

  await AuditLog.deleteMany({ submissionId: { $in: subIds } });
  await Grade.deleteMany({ submissionId: { $in: subIds } });
  await PersonalityProfile.deleteMany({ submissionId: { $in: subIds } });
  await Submission.deleteMany({ _id: { $in: subIds } });
  await Exam.deleteMany({ _id: { $in: examIds } });
  await ClassMembership.deleteMany({ $or: [{ classId: { $in: classIds } }, { studentId: { $in: demoIds } }] });
  await ClassGroup.deleteMany({ _id: { $in: classIds } });
  await User.deleteMany({ email: { $in: DEMO_EMAILS } });

  const uploadDir = path.join(process.cwd(), 'uploads');
  if (!fs.existsSync(uploadDir)) fs.mkdirSync(uploadDir, { recursive: true });
  const tinyPng = Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
    'base64'
  );
  fs.writeFileSync(path.join(uploadDir, 'placeholder-demo.png'), tinyPng);
  fs.writeFileSync(path.join(uploadDir, 'placeholder-pending.png'), tinyPng);
  fs.writeFileSync(path.join(uploadDir, 'placeholder-graded-2.png'), tinyPng);

  const apiBase = process.env.API_PUBLIC_URL || `http://localhost:${process.env.PORT || 5000}`;

  const teacherPass = await bcrypt.hash('zeina1234', 10);
  const studentPass = await bcrypt.hash('student1234', 10);

  const teacher = await User.create({
    email: 'zeina@bue.edu.eg',
    passwordHash: teacherPass,
    fullName: 'Zeina Teacher',
    role: 'teacher',
  });

  const student = await User.create({
    email: 'student@bue.edu.eg',
    passwordHash: studentPass,
    fullName: 'Demo Student',
    role: 'student',
  });

  const student2 = await User.create({
    email: 'student2@bue.edu.eg',
    passwordHash: studentPass,
    fullName: 'Second Student',
    role: 'student',
  });

  const classA = await ClassGroup.create({
    className: 'History 101 — Section A',
    teacherId: teacher._id,
  });

  const classB = await ClassGroup.create({
    className: 'English Composition — Class B',
    teacherId: teacher._id,
  });

  for (const [cid, sid] of [
    [classA._id, student._id],
    [classA._id, student2._id],
    [classB._id, student._id],
    [classB._id, student2._id],
  ]) {
    await ClassMembership.create({ classId: cid, studentId: sid });
  }

  const examHistory = await Exam.create({
    classId: classA._id,
    teacherId: teacher._id,
    title: 'History Midterm (Demo)',
    modelAnswerText:
      '<p>The primary causes included economic tension, political fragmentation, and social unrest. Key figures: <b>X</b> and <b>Y</b>. Students should cite at least two primary sources.</p>',
    personalityWeight: 0.08,
    keywords: [
      { text: 'economic', weight: 1 },
      { text: 'primary sources', weight: 2 },
    ],
  });

  const examEnglish = await Exam.create({
    classId: classB._id,
    teacherId: teacher._id,
    title: 'Essay — Argument structure',
    modelAnswerText:
      '<p>A strong response states a clear thesis, develops two body paragraphs with evidence, and concludes by synthesizing the argument.</p>',
    personalityWeight: 0.05,
    keywords: [
      { text: 'thesis', weight: 2 },
      { text: 'evidence', weight: 1 },
    ],
  });

  const gradedSub1 = await Submission.create({
    examId: examHistory._id,
    studentId: student._id,
    rawImageUrl: `${apiBase}/uploads/placeholder-demo.png`,
    extractedText:
      'The answer discusses economic tension and political issues. Mentions primary sources briefly.',
    status: 'graded',
  });

  await PersonalityProfile.create({
    submissionId: gradedSub1._id,
    openness: 0.62,
    conscientiousness: 0.71,
    extraversion: 0.45,
    agreeableness: 0.58,
    neuroticism: 0.68,
  });

  await Grade.create({
    submissionId: gradedSub1._id,
    semanticScore: 78,
    personalityAdjustment: -1.2,
    finalScore: 80,
    teacherComments:
      'Your ideas are very creative (high openness), but try to focus more on the requested structure next time. Knowledge score was 78; presentation adjustment -1.2 points. [Score adjusted after review.]',
  });

  await AuditLog.create({
    submissionId: gradedSub1._id,
    teacherId: teacher._id,
    oldScore: 77,
    newScore: 80,
    reasonForChange: 'Demo audit: aligned partial credit with department rubric.',
  });

  await Submission.create({
    examId: examHistory._id,
    studentId: student._id,
    rawImageUrl: `${apiBase}/uploads/placeholder-pending.png`,
    extractedText: '',
    status: 'pending',
  });

  const gradedSub2 = await Submission.create({
    examId: examHistory._id,
    studentId: student2._id,
    rawImageUrl: `${apiBase}/uploads/placeholder-graded-2.png`,
    extractedText:
      'Economic causes are explained in detail; cites one primary source; missing second source.',
    status: 'graded',
  });

  await PersonalityProfile.create({
    submissionId: gradedSub2._id,
    openness: 0.55,
    conscientiousness: 0.8,
    extraversion: 0.52,
    agreeableness: 0.6,
    neuroticism: 0.42,
  });

  await Grade.create({
    submissionId: gradedSub2._id,
    semanticScore: 85,
    personalityAdjustment: 0.5,
    finalScore: 86,
    teacherComments: 'Solid structure and good conscientiousness signal in handwriting layout.',
  });

  await Submission.create({
    examId: examHistory._id,
    studentId: student2._id,
    rawImageUrl: `${apiBase}/uploads/placeholder-pending.png`,
    extractedText: '',
    status: 'pending',
  });

  const gradedEnglish = await Submission.create({
    examId: examEnglish._id,
    studentId: student._id,
    rawImageUrl: `${apiBase}/uploads/placeholder-demo.png`,
    extractedText: 'Thesis stated in intro. Two paragraphs with examples. Brief conclusion.',
    status: 'graded',
  });

  await PersonalityProfile.create({
    submissionId: gradedEnglish._id,
    openness: 0.7,
    conscientiousness: 0.65,
    extraversion: 0.5,
    agreeableness: 0.55,
    neuroticism: 0.5,
  });

  await Grade.create({
    submissionId: gradedEnglish._id,
    semanticScore: 88,
    personalityAdjustment: 0,
    finalScore: 88,
    teacherComments: 'Clear thesis and evidence. Strong sample for class analytics.',
  });

  console.log('Seed complete.');
  console.log('Teacher: zeina@bue.edu.eg / zeina1234');
  console.log('Students: student@bue.edu.eg / student1234 | student2@bue.edu.eg / student1234');
  await mongoose.disconnect();
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
