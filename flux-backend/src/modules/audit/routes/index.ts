import { Router } from 'express';
import { listAuditEvents } from '../../../common/audit';

export const auditRouter = Router();

auditRouter.get('/events', (req, res) => {
  const companyId = req.auth!.companyId;
  const limitRaw = Number(req.query.limit ?? 50);
  const limit = Number.isFinite(limitRaw) ? limitRaw : 50;

  res.json({ items: listAuditEvents(companyId, limit) });
});
