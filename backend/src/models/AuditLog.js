import mongoose from 'mongoose';
import { randomUUID } from 'crypto';

const auditLogSchema = new mongoose.Schema(
  {
    _id: { type: String, default: () => randomUUID() },
    submissionId: { type: String, ref: 'Submission', required: true },
    teacherId: { type: String, ref: 'User', required: true },
    oldScore: { type: Number, required: true },
    newScore: { type: Number, required: true },
    reasonForChange: { type: String, default: '' },
    createdAt: { type: Date, default: Date.now },
  },
  { _id: false }
);

export const AuditLog = mongoose.model('AuditLog', auditLogSchema);
