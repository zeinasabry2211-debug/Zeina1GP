import mongoose from 'mongoose';
import { randomUUID } from 'crypto';

const submissionSchema = new mongoose.Schema(
  {
    _id: { type: String, default: () => randomUUID() },
    examId: { type: String, ref: 'Exam', required: true },
    studentId: { type: String, ref: 'User', required: true },
    rawImageUrl: { type: String, required: true },
    extractedText: { type: String, default: '' },
    status: {
      type: String,
      enum: ['pending', 'processing', 'graded'],
      default: 'pending',
    },
    /** UI progress while status is processing */
    processingStep: { type: String, enum: ['reading', 'analyzing', 'scoring'], default: undefined },
    /** ai = Python pipeline; stub = offline demo when AI unavailable */
    gradingSource: { type: String, enum: ['ai', 'stub'], default: undefined },
    /** Snapshot from AI /grade response engine block */
    aiEngine: { type: mongoose.Schema.Types.Mixed, default: undefined },
    createdAt: { type: Date, default: Date.now },
  },
  { _id: false }
);

submissionSchema.index({ examId: 1, studentId: 1 });

export const Submission = mongoose.model('Submission', submissionSchema);
