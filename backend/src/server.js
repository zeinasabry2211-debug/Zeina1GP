import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import path from 'path';
import fs from 'fs';
import { connectDb } from './config/db.js';
import authRoutes from './routes/auth.js';
import classRoutes from './routes/classes.js';
import examRoutes from './routes/exams.js';
import submissionRoutes from './routes/submissions.js';
import analyticsRoutes from './routes/analytics.js';
import teacherRoutes from './routes/teacher.js';
import systemRoutes from './routes/system.js';

const app = express();
const PORT = Number(process.env.PORT) || 5000;
const clientOrigin = process.env.CLIENT_ORIGIN || 'http://localhost:5173';

const uploadDir = path.join(process.cwd(), 'uploads');
if (!fs.existsSync(uploadDir)) fs.mkdirSync(uploadDir, { recursive: true });

app.use(
  cors({
    origin: clientOrigin,
    credentials: true,
  })
);
app.use(express.json({ limit: '2mb' }));
app.use('/uploads', express.static(uploadDir));

app.use('/api/auth', authRoutes);
app.use('/api/classes', classRoutes);
app.use('/api/exams', examRoutes);
app.use('/api/submissions', submissionRoutes);
app.use('/api/analytics', analyticsRoutes);
app.use('/api/teacher', teacherRoutes);
app.use('/api/system', systemRoutes);

app.use((err, _req, res, _next) => {
  console.error(err);
  const msg = err.message || 'Server error';
  res.status(err.status || 500).json({ message: msg });
});

await connectDb();

const AI_URL = (process.env.AI_SERVICE_URL || 'http://localhost:8000').replace(/\/$/, '');
const USE_AI = process.env.USE_AI !== '0';
if (USE_AI) {
  try {
    const r = await fetch(`${AI_URL}/health`, { signal: AbortSignal.timeout(15000) });
    if (r.ok) {
      const h = await r.json();
      const grading = h.grading || {};
      const gradingLabel =
        grading.active === 'stsb_bert'
          ? 'STS-B BERT'
          : grading.active === 'minilm'
            ? 'MiniLM'
            : grading.active || grading.model || 'unknown';
      console.log(
        `AI engine OK — OCR=${h.ocr?.active}, grading=${gradingLabel}, personality=${h.personality?.active} (${AI_URL})`
      );
    } else {
      console.warn(`AI engine returned HTTP ${r.status} — submissions will use demo stub until fixed`);
    }
  } catch {
    console.warn(`AI engine not reachable at ${AI_URL} — start ai-service\\start-ai.bat before grading`);
  }
} else {
  console.warn('USE_AI=0 — all grading uses demo stub');
}

const server = app.listen(PORT, () => {
  console.log(`API listening on http://localhost:${PORT}`);
});

server.on('error', (err) => {
  if (err.code === 'EADDRINUSE') {
    console.error(
      `[EADDRINUSE] Port ${PORT} is already in use. Stop the other Node process (Task Manager / close the other terminal running the API), or set PORT to a free port in backend/.env and match VITE_API_URL in frontend/.env.`
    );
  } else {
    console.error(err);
  }
  process.exit(1);
});
