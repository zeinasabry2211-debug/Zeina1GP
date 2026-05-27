import { Router } from 'express';
import * as a from '../controllers/analyticsController.js';
import { authRequired, requireRole } from '../middleware/auth.js';

const r = Router();
r.use(authRequired);
r.get('/class/:classId/personality', requireRole('teacher'), a.classPersonalitySnapshot);
export default r;
