import mongoose from 'mongoose';
import { randomUUID } from 'crypto';

const gradeSchema = new mongoose.Schema(
  {
    _id: { type: String, default: () => randomUUID() },
    submissionId: { type: String, ref: 'Submission', required: true, unique: true },
    semanticScore: { type: Number, required: true },
    personalityAdjustment: { type: Number, required: true },
    finalScore: { type: Number, required: true },
    teacherComments: { type: String, default: '' },
    matchedKeywords: { type: [String], default: [] },
    missingKeywords: { type: [String], default: [] },
    cosineSimilarity: { type: Number, default: undefined },
    keywordCoverage: { type: Number, default: undefined },
  },
  { _id: false }
);

export const Grade = mongoose.model('Grade', gradeSchema);
