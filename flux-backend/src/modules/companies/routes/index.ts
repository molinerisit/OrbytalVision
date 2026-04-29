import { Router } from 'express';
import { companies } from '../../auth/store';

export const companiesRouter = Router();

companiesRouter.get('/me', (req, res) => {
  const company = companies[req.auth!.companyId];

  if (!company) {
    res.status(404).json({ message: 'Company not found' });
    return;
  }

  res.json(company);
});
