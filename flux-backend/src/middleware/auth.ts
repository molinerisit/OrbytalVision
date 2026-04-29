import { NextFunction, Request, Response } from 'express';
import { verifyAccessToken } from '../common/token';
import { AuthContext, Role } from '../common/types';

declare global {
  namespace Express {
    interface Request {
      auth?: AuthContext;
    }
  }
}

const parseRole = (value: string | undefined): Role => {
  return value === 'admin' ? 'admin' : 'employee';
};

const isTruthy = (value: string | undefined): boolean => {
  return value === '1' || value === 'true' || value === 'yes';
};

const parseBearerToken = (authorization: string | undefined, secret: string): AuthContext | undefined => {
  if (!authorization?.startsWith('Bearer ')) {
    return undefined;
  }

  const token = authorization.slice(7).trim();
  return verifyAccessToken(token, secret);
};

export const authMiddleware = (req: Request, res: Response, next: NextFunction): void => {
  const authSecret = process.env.FLUX_AUTH_SECRET ?? 'dev-secret-change-me';
  const tokenAuth = parseBearerToken(req.header('authorization'), authSecret);
  if (tokenAuth) {
    req.auth = tokenAuth;
    next();
    return;
  }

  const allowHeaderFallback = isTruthy(process.env.ALLOW_HEADER_AUTH_FALLBACK);
  if (!allowHeaderFallback) {
    res.status(401).json({ message: 'Missing valid bearer token' });
    return;
  }

  const companyId = req.header('x-company-id');
  const userId = req.header('x-user-id');

  if (!companyId || !userId) {
    res.status(401).json({ message: 'Missing auth context headers or valid bearer token' });
    return;
  }

  req.auth = {
    companyId,
    userId,
    role: parseRole(req.header('x-role')),
  };

  next();
};
