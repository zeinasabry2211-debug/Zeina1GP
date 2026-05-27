import { Router } from 'express';
import * as c from '../controllers/classController.js';
import { authRequired, requireRole } from '../middleware/auth.js';

const r = Router();
r.use(authRequired);

r.post('/', requireRole('teacher'), c.createClass);
r.get('/', requireRole('teacher'), c.listTeacherClasses);
r.post('/:classId/students', requireRole('teacher'), c.addStudentToClass);
r.get('/:classId/students', requireRole('teacher'), c.listClassStudents);

export default r;
