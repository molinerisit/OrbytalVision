import { Router } from 'express';
import { badRequest, notFound } from '../../../common/http';
import { createId } from '../../../common/id';
import { readStringField, validateRequiredStringFields } from '../../../common/validation';

interface Employee {
  id: string;
  fullName: string;
}

const inMemoryByTenant: Record<string, Employee[]> = {};

export const employeesRouter = Router();

employeesRouter.get('/', (req, res) => {
  const companyId = req.auth!.companyId;
  res.json({ items: inMemoryByTenant[companyId] ?? [] });
});

employeesRouter.post('/', (req, res) => {
  const companyId = req.auth!.companyId;

  const validation = validateRequiredStringFields(req.body, [{ field: 'fullName', minLength: 2 }]);
  if (!validation.ok) {
    badRequest(res, 'Invalid employee payload', validation.errors);
    return;
  }

  const fullName = readStringField(req.body, 'fullName');
  const created = { id: createId('emp'), fullName };
  inMemoryByTenant[companyId] = [...(inMemoryByTenant[companyId] ?? []), created];

  res.status(201).json(created);
});

employeesRouter.patch('/:id', (req, res) => {
  const companyId = req.auth!.companyId;
  const employeeId = req.params.id;

  const validation = validateRequiredStringFields(req.body, [{ field: 'fullName', minLength: 2 }]);
  if (!validation.ok) {
    badRequest(res, 'Invalid employee payload', validation.errors);
    return;
  }

  const fullName = readStringField(req.body, 'fullName');
  const current = inMemoryByTenant[companyId] ?? [];
  const index = current.findIndex((e) => e.id === employeeId);

  if (index === -1) {
    notFound(res, 'Employee not found');
    return;
  }

  const updated = { ...current[index], fullName };
  current[index] = updated;

  res.json(updated);
});

employeesRouter.delete('/:id', (req, res) => {
  const companyId = req.auth!.companyId;
  const employeeId = req.params.id;

  const current = inMemoryByTenant[companyId] ?? [];
  const filtered = current.filter((e) => e.id !== employeeId);

  if (filtered.length === current.length) {
    notFound(res, 'Employee not found');
    return;
  }

  inMemoryByTenant[companyId] = filtered;
  res.status(204).send();
});
