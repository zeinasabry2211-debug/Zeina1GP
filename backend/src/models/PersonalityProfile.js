import mongoose from 'mongoose';
import { randomUUID } from 'crypto';

const personalityProfileSchema = new mongoose.Schema(
  {
    _id: { type: String, default: () => randomUUID() },
    submissionId: { type: String, ref: 'Submission', required: true, unique: true },
    openness: { type: Number, min: 0, max: 1, required: true },
    conscientiousness: { type: Number, min: 0, max: 1, required: true },
    extraversion: { type: Number, min: 0, max: 1, required: true },
    agreeableness: { type: Number, min: 0, max: 1, required: true },
    neuroticism: { type: Number, min: 0, max: 1, required: true },
  },
  { _id: false }
);

export const PersonalityProfile = mongoose.model('PersonalityProfile', personalityProfileSchema);
