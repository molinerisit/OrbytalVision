import { NextFunction, Request, Response } from 'express';
import { Role } from '../common/types';

export const requireRole = (allowed: Role[]) => {
  return (req: Request, res: Response, next: NextFunction): void => {
    if (!req.auth) {
      res.status(401).json({ message: 'Unauthorized' });
      return;
    }

    if (!allowed.includes(req.auth.role)) {
      res.status(403).json({ message: 'Forbidden' });
      return;
    }

    next();
  };
};
