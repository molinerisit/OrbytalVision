import { Router } from 'express';
import { pushAuditEvent } from '../../../common/audit';
import { badRequest, conflict } from '../../../common/http';
import { createId } from '../../../common/id';
import { hashPassword } from '../../../common/password';
import { readStringField, validateRequiredStringFields } from '../../../common/validation';
import { Role } from '../../../common/types';
import { usersByEmail } from '../../auth/store';

export const usersRouter = Router();

usersRouter.get('/', (req, res) => {
  const companyId = req.auth!.companyId;
  const users = Object.values(usersByEmail)
    .filter((u) => u.companyId === companyId)
    .map((u) => ({ id: u.id, email: u.email, role: u.role }));

  res.json({ items: users });
});

usersRouter.post('/invite', (req, res) => {
  const companyId = req.auth!.companyId;
  const actorId = req.auth!.userId;

  const validation = validateRequiredStringFields(req.body, [{ field: 'email', minLength: 5 }]);
  if (!validation.ok) {
    badRequest(res, 'Invalid invite payload', validation.errors);
    return;
  }

  const email = readStringField(req.body, 'email').toLowerCase();
  const roleValue = readStringField(req.body, 'role') || 'employee';
  const role = (roleValue === 'admin' ? 'admin' : 'employee') as Role;

  if (usersByEmail[email]) {
    conflict(res, 'User already exists');
    return;
  }

  usersByEmail[email] = {
    id: createId('usr'),
    companyId,
    email,
    passwordHash: hashPassword('temporary-password-change-me'),
    role,
  };

  pushAuditEvent({
    id: createId('aud'),
    companyId,
    action: 'invite',
    entity: 'user',
    actorId,
    metadata: { email, role },
    timestamp: new Date().toISOString(),
  });

  res.status(201).json({ message: 'Invitation created', email, role });
});
