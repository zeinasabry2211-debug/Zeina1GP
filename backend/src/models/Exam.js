import mongoose from 'mongoose';
import { randomUUID } from 'crypto';

const keywordSchema = new mongoose.Schema(
  {
    text: { type: String, required: true, trim: true },
    weight: { type: Number, default: 1, min: 0 },
  },
  { _id: false }
);

const examSchema = new mongoose.Schema(
  {
    _id: { type: String, default: () => randomUUID() },
    classId: { type: String, ref: 'ClassGroup', required: true },
    teacherId: { type: String, ref: 'User', required: true },
    title: { type: String, required: true, trim: true },
    modelAnswerText: { type: String, default: '' },
    personalityWeight: { type: Number, default: 0.05, min: 0, max: 1 },
    keywords: { type: [keywordSchema], default: [] },
    createdAt: { type: Date, default: Date.now },
  },
  { _id: false }
);

export const Exam = mongoose.model('Exam', examSchema);
