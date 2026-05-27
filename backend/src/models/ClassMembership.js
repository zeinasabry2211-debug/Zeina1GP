import mongoose from 'mongoose';
import { randomUUID } from 'crypto';

const classMembershipSchema = new mongoose.Schema(
  {
    _id: { type: String, default: () => randomUUID() },
    classId: { type: String, ref: 'ClassGroup', required: true },
    studentId: { type: String, ref: 'User', required: true },
  },
  { _id: false }
);

classMembershipSchema.index({ classId: 1, studentId: 1 }, { unique: true });

export const ClassMembership = mongoose.model('ClassMembership', classMembershipSchema);
