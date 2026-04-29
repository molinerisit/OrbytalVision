import express from 'express';
import { authMiddleware } from './middleware/auth';
import { requireRole } from './middleware/require-role';
import { attendanceRouter } from './modules/attendance/routes';
import { auditRouter } from './modules/audit/routes';
import { authRouter } from './modules/auth/routes';
import { companiesRouter } from './modules/companies/routes';
import { employeesRouter } from './modules/employees/routes';
import { usersRouter } from './modules/users/routes';

export const createApp = () => {
  const app = express();
  app.use(express.json());

  app.get('/health', (_req, res) => {
    res.json({ status: 'ok', service: 'flux-backend' });
  });

  app.use('/auth', authRouter);

  app.use(authMiddleware);
  app.use('/companies', companiesRouter);
  app.use('/users', requireRole(['admin']), usersRouter);
  app.use('/employees', employeesRouter);
  app.use('/attendance', attendanceRouter);
  app.use('/audit', requireRole(['admin']), auditRouter);

  return app;
};
