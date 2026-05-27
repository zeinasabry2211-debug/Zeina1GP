import { Router } from 'express';
import multer from 'multer';
import path from 'path';
import { randomUUID } from 'crypto';
import fs from 'fs';
import * as s from '../controllers/submissionController.js';
import * as g from '../controllers/gradeController.js';
import * as progress from '../controllers/studentProgressController.js';
import { authRequired, requireRole } from '../middleware/auth.js';

const uploadDir = path.join(process.cwd(), 'uploads');
if (!fs.existsSync(uploadDir)) fs.mkdirSync(uploadDir, { recursive: true });

const storage = multer.diskStorage({
  destination: (_req, _file, cb) => cb(null, uploadDir),
  filename: (_req, file, cb) => {
    const ext = path.extname(file.originalname) || '';
    cb(null, `${randomUUID()}${ext}`);
  },
});

const upload = multer({
  storage,
  limits: { fileSize: 15 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    if (/^image\//.test(file.mimetype) || file.mimetype === 'application/pdf') cb(null, true);
    else cb(new Error('Only images and PDF are allowed'));
  },
});

const r = Router();
r.use(authRequired);

r.post('/student', requireRole('student'), (req, res, next) => {
  upload.single('file')(req, res, (err) => {
    if (err) return next(err);
    s.createStudentSubmission(req, res, next);
  });
});
r.get('/mine', requireRole('student'), s.listMySubmissions);
r.get('/my-analytics', requireRole('student'), progress.getMyAnalytics);
r.get('/exam/:examId', requireRole('teacher'), s.listExamSubmissions);
r.post('/batch', requireRole('teacher'), (req, res, next) => {
  upload.array('files', 50)(req, res, (err) => {
    if (err) return next(err);
    s.teacherBatchUpload(req, res, next);
  });
});
r.get('/:submissionId/result', s.getSubmissionResult);
r.post('/:submissionId/regrade', requireRole('teacher'), g.triggerRegrade);
r.patch('/:submissionId/grade', requireRole('teacher'), g.overrideGrade);

export default r;
