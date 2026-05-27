import { Router } from 'express';
import * as t from '../controllers/teacherRosterController.js';
import { authRequired, requireRole } from '../middleware/auth.js';

const r = Router();
r.use(authRequired);
r.get('/roster', requireRole('teacher'), t.listRoster);
r.get('/students/:studentId/submissions', requireRole('teacher'), t.listStudentSubmissionsForTeacher);
export default r;
