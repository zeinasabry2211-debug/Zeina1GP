import mongoose from 'mongoose';
import { randomUUID } from 'crypto';

const classGroupSchema = new mongoose.Schema(
  {
    _id: { type: String, default: () => randomUUID() },
    className: { type: String, required: true, trim: true },
    teacherId: { type: String, ref: 'User', required: true },
  },
  { _id: false }
);

export const ClassGroup = mongoose.model('ClassGroup', classGroupSchema);
