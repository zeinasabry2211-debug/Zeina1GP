import jwt from 'jsonwebtoken';
import { User } from '../models/User.js';

function getSecret() {
  const s = process.env.JWT_SECRET;
  if (!s) throw new Error('JWT_SECRET is not set');
  return s;
}

export function authRequired(req, res, next) {
  const h = req.headers.authorization;
  const token = h?.startsWith('Bearer ') ? h.slice(7) : null;
  if (!token) return res.status(401).json({ message: 'Authentication required' });
  try {
    const payload = jwt.verify(token, getSecret());
    req.user = { userId: payload.sub, role: payload.role, email: payload.email };
    next();
  } catch {
    return res.status(401).json({ message: 'Invalid or expired token' });
  }
}

export function requireRole(...roles) {
  return (req, res, next) => {
    if (!req.user) return res.status(401).json({ message: 'Authentication required' });
    if (!roles.includes(req.user.role)) return res.status(403).json({ message: 'Forbidden' });
    next();
  };
}

export async function attachUserDoc(req, res, next) {
  try {
    const u = await User.findById(req.user.userId).lean();
    if (!u) return res.status(401).json({ message: 'User not found' });
    req.userDoc = u;
    next();
  } catch (e) {
    next(e);
  }
}

export function signToken(user) {
  return jwt.sign(
    { sub: user._id, role: user.role, email: user.email },
    getSecret(),
    { expiresIn: '7d' }
  );
}
