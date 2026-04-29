import crypto from 'crypto';
import { AuthContext } from './types';

interface TokenPayload extends AuthContext {
  exp: number;
}

const encode = (value: unknown): string => {
  return Buffer.from(JSON.stringify(value), 'utf8').toString('base64url');
};

const decode = <T>(value: string): T => {
  return JSON.parse(Buffer.from(value, 'base64url').toString('utf8')) as T;
};

const sign = (unsigned: string, secret: string): string => {
  return crypto.createHmac('sha256', secret).update(unsigned).digest('base64url');
};

export const createAccessToken = (ctx: AuthContext, secret: string, ttlSeconds = 60 * 15): string => {
  const payload: TokenPayload = {
    ...ctx,
    exp: Math.floor(Date.now() / 1000) + ttlSeconds,
  };

  const unsigned = encode({ alg: 'HS256', typ: 'JWT' }) + '.' + encode(payload);
  const signature = sign(unsigned, secret);
  return `${unsigned}.${signature}`;
};

export const verifyAccessToken = (token: string, secret: string): AuthContext | undefined => {
  const [header, payload, signature] = token.split('.');
  if (!header || !payload || !signature) {
    return undefined;
  }

  const unsigned = `${header}.${payload}`;
  if (sign(unsigned, secret) !== signature) {
    return undefined;
  }

  const parsed = decode<TokenPayload>(payload);
  const now = Math.floor(Date.now() / 1000);
  if (parsed.exp <= now) {
    return undefined;
  }

  return {
    userId: parsed.userId,
    companyId: parsed.companyId,
    role: parsed.role,
  };
};
