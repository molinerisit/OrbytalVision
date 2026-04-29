import { Router } from 'express';
import { pushAuditEvent } from '../../../common/audit';
import { badRequest, conflict } from '../../../common/http';
import { createId } from '../../../common/id';
import { readStringField, validateRequiredStringFields } from '../../../common/validation';

type AttendanceType = 'clock_in' | 'clock_out';

interface AttendanceRecord {
  id: string;
  employeeId: string;
  type: AttendanceType;
  timestamp: string;
}

const recordsByTenant: Record<string, AttendanceRecord[]> = {};

const getRecords = (tenantId: string): AttendanceRecord[] => recordsByTenant[tenantId] ?? [];

const getLastRecord = (tenantId: string, employeeId: string): AttendanceRecord | undefined => {
  return [...getRecords(tenantId)].reverse().find((r) => r.employeeId === employeeId);
};

export const attendanceRouter = Router();

attendanceRouter.post('/clock-in', (req, res) => {
  const companyId = req.auth!.companyId;
  const actorId = req.auth!.userId;

  const validation = validateRequiredStringFields(req.body, [{ field: 'employeeId', minLength: 2 }]);
  if (!validation.ok) {
    badRequest(res, 'Invalid clock-in payload', validation.errors);
    return;
  }

  const employeeId = readStringField(req.body, 'employeeId');
  const last = getLastRecord(companyId, employeeId);
  if (last?.type === 'clock_in') {
    conflict(res, 'Employee already clocked in');
    return;
  }

  const record: AttendanceRecord = {
    id: createId('att'),
    employeeId,
    type: 'clock_in',
    timestamp: new Date().toISOString(),
  };

  recordsByTenant[companyId] = [...getRecords(companyId), record];

  pushAuditEvent({
    id: createId('aud'),
    companyId,
    action: 'clock_in',
    entity: 'attendance',
    actorId,
    metadata: { employeeId, recordId: record.id },
    timestamp: record.timestamp,
  });

  res.status(201).json(record);
});

attendanceRouter.post('/clock-out', (req, res) => {
  const companyId = req.auth!.companyId;
  const actorId = req.auth!.userId;

  const validation = validateRequiredStringFields(req.body, [{ field: 'employeeId', minLength: 2 }]);
  if (!validation.ok) {
    badRequest(res, 'Invalid clock-out payload', validation.errors);
    return;
  }

  const employeeId = readStringField(req.body, 'employeeId');
  const last = getLastRecord(companyId, employeeId);
  if (!last || last.type === 'clock_out') {
    conflict(res, 'Employee has no open shift to clock out');
    return;
  }

  const record: AttendanceRecord = {
    id: createId('att'),
    employeeId,
    type: 'clock_out',
    timestamp: new Date().toISOString(),
  };

  recordsByTenant[companyId] = [...getRecords(companyId), record];

  pushAuditEvent({
    id: createId('aud'),
    companyId,
    action: 'clock_out',
    entity: 'attendance',
    actorId,
    metadata: { employeeId, recordId: record.id },
    timestamp: record.timestamp,
  });

  res.status(201).json(record);
});

attendanceRouter.get('/employees/:employeeId/status', (req, res) => {
  const companyId = req.auth!.companyId;
  const employeeId = req.params.employeeId;
  const last = getLastRecord(companyId, employeeId);

  res.json({
    employeeId,
    isClockedIn: last?.type === 'clock_in',
    lastRecord: last ?? null,
  });
});

attendanceRouter.get('/employees/:employeeId/history', (req, res) => {
  const companyId = req.auth!.companyId;
  const employeeId = req.params.employeeId;
  const records = getRecords(companyId).filter((r) => r.employeeId === employeeId);

  res.json({ items: records });
});

attendanceRouter.get('/summary/today', (req, res) => {
  const companyId = req.auth!.companyId;
  const records = getRecords(companyId);

  const openEmployeeIds = new Set<string>();
  for (const record of records) {
    if (record.type === 'clock_in') {
      openEmployeeIds.add(record.employeeId);
    }
    if (record.type === 'clock_out') {
      openEmployeeIds.delete(record.employeeId);
    }
  }

  res.json({
    totalRecords: records.length,
    currentlyClockedIn: openEmployeeIds.size,
  });
});
