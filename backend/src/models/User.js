import mongoose from 'mongoose';
import { randomUUID } from 'crypto';

const userSchema = new mongoose.Schema(
  {
    _id: { type: String, default: () => randomUUID() },
    /** ERD field name; kept in sync with `_id` for Atlas indexes */
    user_id: { type: String, unique: true },
    email: { type: String, required: true, unique: true, lowercase: true, trim: true },
    passwordHash: { type: String, required: true },
    fullName: { type: String, required: true, trim: true },
    role: { type: String, enum: ['teacher', 'student'], required: true },
    createdAt: { type: Date, default: Date.now },
  },
  { _id: false }
);

userSchema.pre('save', function syncUserId(next) {
  if (!this.user_id) this.user_id = this._id;
  next();
});

export const User = mongoose.model('User', userSchema);
