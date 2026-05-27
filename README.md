# AI Adaptive Grading System (MERN)

Web application for an AI-assisted grading workflow: **teacher dashboard** (exam configuration, batch upload, review, class analytics) and **student portal** (upload, history, scored feedback with Big Five radar). The **Python AI engine** (`ai-service/`) runs the zeina-gp pipeline: TrOCR handwriting OCR, graphology-based Big Five traits (MLP), and sentence-transformer semantic grading.

## Prerequisites

- Node.js 18+ (LTS recommended)
- MongoDB Atlas cluster or local MongoDB
- Atlas: allow your current IP in **Network Access** (or `0.0.0.0/0` for demos only)

## Quick start

### 0. AI engine (Python)

Requires Python 3.10+ and ~2GB disk for first-run model downloads (TrOCR + MiniLM).

**Windows (recommended — avoids “Python was not found” from Microsoft Store):**

```powershell
cd c:\Users\DELL\Desktop\Zeina1GP\ai-service
.\setup-ai.bat    # once: venv, pip install, train MLP
.\start-ai.bat    # every time: runs http://localhost:8000
```

In **PowerShell** you must prefix with `.\` (e.g. `.\start-ai.bat`, not `start-ai.bat`). In **cmd.exe**, `start-ai.bat` alone is fine.

**Windows: “Python was not found” fix**

Windows often runs a **Store stub** instead of real Python. Do one of the following:

1. Use `setup-ai.bat` and `start-ai.bat` above (they use `ai-service\.venv\Scripts\python.exe` directly), **or**
2. Install Python from [python.org](https://www.python.org/downloads/) (check **Add python.exe to PATH**), **and**
3. Turn off aliases: **Settings → Apps → Advanced app settings → App execution aliases** → disable **python.exe** and **python3.exe**.

Manual setup (if `py` works but `python` does not):

```powershell
cd ai-service
py -3 -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python scripts\train_mlp.py
.\.venv\Scripts\python app.py
```

**macOS / Linux:**

```bash
cd ai-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/train_mlp.py
python app.py
```

Keep the AI terminal open while grading submissions. Set `USE_AI=0` in `backend/.env` to use the legacy stub instead.

**Important:** If the AI service is not running when a submission is uploaded, the backend uses **demo stub grading** (fake OCR text containing `[handwritten simulation]`). Start `start-ai.bat` first, then use **Regrade with AI** on the teacher Review tab for old submissions.

After copying Colab checkpoints, run `sync_zeina_models.py` so `models/zeina/mlp/` and `trait_calibrator.pkl` are present.

**Line detection (YOLOv8) before TrOCR** — full pages are split into text lines top-to-bottom:

```powershell
cd ai-service
.\.venv\Scripts\python scripts\train_yolo_line_detector.py --pages 2000 --epochs 40
# LINE_DETECTOR=auto uses models/zeina/line_yolo/weights/best.pt when present
```

**Zeina-gp models (latest `zeina_results`):**

| Module | Metric | Verdict |
|--------|--------|---------|
| TrOCR fine-tuned | CER **9.36%** (was 12.45%) | Improved, but zero-shot **4.45%** still wins on IAM → default `OCR_MODE=zeroshot` |
| Sentence Transformer | Pearson **0.83** | Used for exam content score |
| Graphology MLP (IAM) | Composite **0.94** vs rule labels | Handwriting style profile (not clinical Big Five) |

After `setup-ai.bat`, checkpoints are copied from `zeina-gp/project copy/zeina_results` into `ai-service/models/zeina/`. To force your fine-tuned OCR: set `OCR_MODE=finetuned` in the environment before starting `app.py`.

### 1. Backend

```bash
cd backend
cp .env.example .env
```

Edit `backend/.env`:

- `MONGODB_URI` — your Mongo connection string
- `JWT_SECRET` — long random string
- `CLIENT_ORIGIN` — `http://localhost:5173` (Vite default)
- `API_PUBLIC_URL` — `http://localhost:5000` (used by seed for image URLs)

```bash
npm install
npm run seed
npm run dev
```

API: [http://localhost:5000](http://localhost:5000)  
Uploaded files are served at `/uploads/...`.

### 2. Frontend

```bash
cd frontend
cp .env.example .env
```

Ensure `VITE_API_URL=http://localhost:5000`.

```bash
npm install
npm run dev
```

App: [http://localhost:5173](http://localhost:5173)

## Dummy accounts (after `npm run seed`)

| Role    | Email                 | Password     |
|---------|----------------------|--------------|
| Teacher | zeina@bue.edu.eg      | zeina1234    |
| Student | student@bue.edu.eg    | student1234  |
| Student | student2@bue.edu.eg   | student1234  |

The seed creates two classes, two exams, enrolls both students in both classes, multiple graded and pending submissions, one **audit log** (manual override demo), and placeholder images under `/uploads`.

## API overview

| Method | Path | Notes |
|--------|------|--------|
| POST | `/api/auth/login` | `{ email, password }` → JWT |
| GET | `/api/auth/me` | Bearer token |
| GET/POST | `/api/classes` | Teacher: list / create |
| POST | `/api/classes/:classId/students` | `{ studentEmail }` enroll |
| GET | `/api/classes/:classId/students` | Roster |
| GET | `/api/exams/teacher` | Teacher exams |
| GET | `/api/exams/mine/student` | Student’s exams |
| POST | `/api/exams` | Create exam |
| PATCH | `/api/exams/:examId` | Update model answer, keywords, weight |
| GET | `/api/exams/:examId` | Teacher or enrolled student |
| POST | `/api/submissions/student` | Multipart `file`, `examId` |
| POST | `/api/submissions/batch` | Teacher multipart `files[]`, `examId` |
| GET | `/api/submissions/mine` | Student list |
| GET | `/api/submissions/my-analytics` | Student: chart-friendly timeline and trait averages |
| GET | `/api/teacher/roster` | Teacher: all students in your classes |
| GET | `/api/teacher/students/:studentId/submissions` | Teacher: one student’s submissions on your exams |
| GET | `/api/submissions/exam/:examId` | Teacher list |
| GET | `/api/submissions/:submissionId/result` | Submission + grade + profile |
| POST | `/api/submissions/:submissionId/regrade` | Teacher: re-run AI grading |
| PATCH | `/api/submissions/:submissionId/grade` | Manual override + audit log |
| GET | `/api/analytics/class/:classId/personality` | Class snapshot |

## Project layout

- `ai-service/` — FastAPI pipeline (TrOCR, MLP personality, semantic grading)
- `backend/` — Express, Mongoose, JWT, multer, calls AI service (stub fallback)
- `frontend/` — Vite, React Router, TipTap, Recharts, SaaS-themed UI
- `backend/uploads/` — handwritten uploads (gitignored except `.gitkeep`)

Do **not** commit `.env` files or real database passwords.

## Progress log

### 2026-03-28

- Scaffolded backend with Mongoose models (Users, ClassGroup, ClassMembership, Exams, Submissions, PersonalityProfile, Grades, AuditLog), JWT auth, multer uploads, stub grading pipeline, REST routes, and seed script.
- Scaffolded frontend with auth, teacher dashboard (exam config, batch upload with pipeline UI, side-by-side review, manual override, class personality snapshot), and student portal (upload, history, results with radar chart).
- Added root `README.md`, `.gitignore`, and env examples.
- Frontend: added `react-is` (Recharts peer).
- User model: `user_id` synced from `_id` on save; seed drops legacy `user_id_1` index if present (fixes Atlas collections that had a conflicting unique index).
- SaaS-style UI (cream workspace, dark sidebar, pastel accents); TipTap replaces react-quill for **React 19** compatibility; teacher KPI row + submission table; student desktop shell with Overview / Submit / History; expanded seed (two students, two classes/exams, audit log).
- Teacher **Overview**-centric nav (each sidebar item switches the main view); **Students** tab with roster and per-student submission viewer (prev/next); analytics charts (personality weight pie, grade distribution, pipeline mix, score trend). Student **Analytics** tab with score bars, trend line, trait radar/averages.

### 2026-05-21

- Integrated zeina-gp ML pipeline as `ai-service/` (FastAPI): zero-shot TrOCR OCR, sentence-transformer grading, graphology MLP for Big Five traits.
- Backend calls `AI_SERVICE_URL` with stub fallback; trained MLP on synthetic handwriting aligned with live feature extraction.
- Synced latest `zeina_results` checkpoints (TrOCR + Kaggle MLP); `sync_zeina_models.py`; teacher `POST .../regrade` endpoint.

---

*Update this log with a short dated bullet whenever you complete a milestone.*
