import { Router } from 'express';
import { authRequired } from '../middleware/auth.js';
import { getAiStatus } from '../controllers/systemController.js';

const r = Router();
r.get('/ai-status', authRequired, getAiStatus);
export default r;
