export interface AuditEvent {
  id: string;
  companyId: string;
  action: string;
  entity: string;
  actorId?: string;
  metadata?: Record<string, unknown>;
  timestamp: string;
}

const eventsByTenant: Record<string, AuditEvent[]> = {};

export const pushAuditEvent = (event: AuditEvent): void => {
  eventsByTenant[event.companyId] = [...(eventsByTenant[event.companyId] ?? []), event];
};

export const listAuditEvents = (companyId: string, limit = 50): AuditEvent[] => {
  const events = eventsByTenant[companyId] ?? [];
  return [...events].reverse().slice(0, Math.max(1, Math.min(limit, 200)));
};
