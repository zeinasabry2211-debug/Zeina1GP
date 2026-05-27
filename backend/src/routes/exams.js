import { Router } from 'express';
import * as e from '../controllers/examController.js';
import { authRequired, requireRole } from '../middleware/auth.js';

const r = Router();
r.use(authRequired);

r.get('/mine/student', requireRole('student'), e.listStudentExams);
r.get('/teacher', requireRole('teacher'), e.listTeacherExams);
r.post('/', requireRole('teacher'), e.createExam);
r.patch('/:examId', requireRole('teacher'), e.updateExam);
r.get('/:examId', e.getExam);

export default r;
