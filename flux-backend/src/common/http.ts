import { Response } from 'express';

interface ErrorBody {
  code: string;
  message: string;
  details?: Record<string, unknown>;
}

export const sendError = (res: Response, status: number, body: ErrorBody): void => {
  res.status(status).json(body);
};

export const badRequest = (
  res: Response,
  message: string,
  details?: Record<string, unknown>,
): void => {
  sendError(res, 400, { code: 'BAD_REQUEST', message, details });
};

export const unauthorized = (res: Response, message = 'Unauthorized'): void => {
  sendError(res, 401, { code: 'UNAUTHORIZED', message });
};

export const conflict = (res: Response, message: string): void => {
  sendError(res, 409, { code: 'CONFLICT', message });
};

export const notFound = (res: Response, message: string): void => {
  sendError(res, 404, { code: 'NOT_FOUND', message });
};
