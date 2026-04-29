import { Router } from 'express';
import { pushAuditEvent } from '../../../common/audit';
import { conflict, unauthorized, badRequest } from '../../../common/http';
import { createId } from '../../../common/id';
import { hashPassword, verifyPassword } from '../../../common/password';
import { createAccessToken } from '../../../common/token';
import { validateRequiredStringFields, readStringField } from '../../../common/validation';
import { Role } from '../../../common/types';
import { companies, refreshSessions, usersByEmail } from '../store';

export const authRouter = Router();

const authSecret = process.env.FLUX_AUTH_SECRET ?? 'dev-secret-change-me';
const refreshTtlSeconds = 60 * 60 * 24 * 7;

const buildSession = (payload: { userId: string; companyId: string; role: Role }) => {
  const refreshToken = createId('rft');
  refreshSessions[refreshToken] = {
    ...payload,
    refreshToken,
    expiresAt: Math.floor(Date.now() / 1000) + refreshTtlSeconds,
  };

  return {
    accessToken: createAccessToken(payload, authSecret),
    refreshToken,
  };
};

authRouter.post('/register', (req, res) => {
  const validation = validateRequiredStringFields(req.body, [
    { field: 'companyName', minLength: 2 },
    { field: 'email', minLength: 5 },
    { field: 'password', minLength: 8 },
  ]);

  if (!validation.ok) {
    badRequest(res, 'Invalid register payload', validation.errors);
    return;
  }

  const companyName = readStringField(req.body, 'companyName');
  const timezone = readStringField(req.body, 'timezone') || 'UTC';
  const email = readStringField(req.body, 'email').toLowerCase();
  const password = readStringField(req.body, 'password');

  if (usersByEmail[email]) {
    conflict(res, 'User already exists');
    return;
  }

  const companyId = createId('cmp');
  const userId = createId('usr');

  companies[companyId] = { id: companyId, name: companyName, timezone };
  usersByEmail[email] = {
    id: userId,
    companyId,
    email,
    passwordHash: hashPassword(password),
    role: 'admin',
  };

  pushAuditEvent({
    id: createId('aud'),
    companyId,
    action: 'register',
    entity: 'auth',
    actorId: userId,
    metadata: { email },
    timestamp: new Date().toISOString(),
  });

  res.status(201).json({
    company: companies[companyId],
    user: { id: userId, email, role: 'admin' },
    ...buildSession({ companyId, userId, role: 'admin' }),
  });
});

authRouter.post('/login', (req, res) => {
  const validation = validateRequiredStringFields(req.body, [
    { field: 'email', minLength: 5 },
    { field: 'password', minLength: 8 },
  ]);

  if (!validation.ok) {
    badRequest(res, 'Invalid login payload', validation.errors);
    return;
  }

  const email = readStringField(req.body, 'email').toLowerCase();
  const password = readStringField(req.body, 'password');

  const user = usersByEmail[email];
  if (!user || !verifyPassword(password, user.passwordHash)) {
    unauthorized(res, 'Invalid credentials');
    return;
  }

  pushAuditEvent({
    id: createId('aud'),
    companyId: user.companyId,
    action: 'login',
    entity: 'auth',
    actorId: user.id,
    metadata: { email },
    timestamp: new Date().toISOString(),
  });

  res.json({
    user: { id: user.id, email: user.email, role: user.role },
    ...buildSession({ companyId: user.companyId, userId: user.id, role: user.role }),
  });
});

authRouter.post('/refresh', (req, res) => {
  const refreshToken = readStringField(req.body, 'refreshToken');
  const session = refreshSessions[refreshToken];

  if (!refreshToken || !session) {
    unauthorized(res, 'Invalid refresh token');
    return;
  }

  const now = Math.floor(Date.now() / 1000);
  if (session.expiresAt <= now) {
    delete refreshSessions[refreshToken];
    unauthorized(res, 'Refresh token expired');
    return;
  }

  const next = buildSession({
    userId: session.userId,
    companyId: session.companyId,
    role: session.role,
  });

  delete refreshSessions[refreshToken];

  pushAuditEvent({
    id: createId('aud'),
    companyId: session.companyId,
    action: 'refresh',
    entity: 'auth',
    actorId: session.userId,
    timestamp: new Date().toISOString(),
  });

  res.json(next);
});

authRouter.post('/logout', (req, res) => {
  const refreshToken = readStringField(req.body, 'refreshToken');
  const session = refreshSessions[refreshToken];

  if (refreshToken && session) {
    delete refreshSessions[refreshToken];
    pushAuditEvent({
      id: createId('aud'),
      companyId: session.companyId,
      action: 'logout',
      entity: 'auth',
      actorId: session.userId,
      timestamp: new Date().toISOString(),
    });
  }

  res.status(204).send();
});
