import crypto from 'crypto';

const KEY_LENGTH = 64;

export const hashPassword = (plainText: string): string => {
  const salt = crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(plainText, salt, KEY_LENGTH).toString('hex');
  return `${salt}:${derived}`;
};

export const verifyPassword = (plainText: string, encodedHash: string): boolean => {
  const [salt, stored] = encodedHash.split(':');
  if (!salt || !stored) {
    return false;
  }

  const derived = crypto.scryptSync(plainText, salt, KEY_LENGTH).toString('hex');
  const a = Buffer.from(stored, 'hex');
  const b = Buffer.from(derived, 'hex');

  if (a.length !== b.length) {
    return false;
  }

  return crypto.timingSafeEqual(a, b);
};
