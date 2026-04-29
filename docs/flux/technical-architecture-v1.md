# Flux — Arquitectura Técnica Inicial (v1)

## Stack
- **Frontend:** Flutter Web
- **Backend:** Node.js + TypeScript (arquitectura modular)
- **DB:** PostgreSQL
- **Auth:** JWT (access + refresh)
- **Jobs:** cola para resúmenes/alertas (cron + worker)

## Principios
1. Multi-tenant first (`tenant_id` en entidades de negocio).
2. Módulos desacoplados por dominio.
3. Reglas determinísticas para cálculos críticos; IA para insights.
4. Auditoría desde día 1.

## Módulos backend
- `auth`: registro/login, refresh, recuperación.
- `companies`: alta y configuración de empresa.
- `users`: gestión de usuarios internos.
- `employees`: ficha de empleado.
- `attendance`: clock in/out, validaciones, historial.
- `calendar`: turnos y calendario.
- `leaves`: solicitudes y aprobaciones.
- `reports`: agregaciones y métricas.
- `ai`: alertas, resumen diario, patrones básicos.
- `billing`: planes y límites (post-MVP inmediato).

## Modelo de datos (entidades principales)
- `Company(id, name, timezone, plan, created_at)`
- `User(id, company_id, email, password_hash, role, status, created_at)`
- `Employee(id, company_id, code, full_name, status, hire_date, created_at)`
- `AttendanceRecord(id, company_id, employee_id, type, ts_utc, source, location, device_id)`
- `WorkShift(id, company_id, employee_id, start_ts, end_ts, status)`
- `LeaveRequest(id, company_id, employee_id, type, start_date, end_date, status, approver_id)`
- `DailyMetric(id, company_id, date, attendance_pct, late_count, extra_hours)`
- `AiAlert(id, company_id, date, level, category, message, status)`
- `AuditEvent(id, company_id, actor_type, actor_id, action, entity, entity_id, metadata, ts_utc)`

## Relaciones
- Company 1—N Users
- Company 1—N Employees
- Employee 1—N AttendanceRecords
- Employee 1—N LeaveRequests
- Employee 1—N WorkShifts
- Company 1—N AiAlerts / DailyMetrics / AuditEvents

## Endpoints principales (MVP)

### Auth
- `POST /auth/register`
- `POST /auth/login`
- `POST /auth/refresh`
- `POST /auth/logout`

### Company / Users
- `POST /companies`
- `GET /companies/me`
- `POST /companies/:id/invitations`
- `GET /users`
- `PATCH /users/:id/role`

### Employees
- `POST /employees`
- `GET /employees`
- `GET /employees/:id`
- `PATCH /employees/:id`
- `DELETE /employees/:id`

### Attendance
- `POST /attendance/clock-in`
- `POST /attendance/clock-out`
- `GET /attendance/me/today-status`
- `GET /attendance/me/history`
- `GET /attendance/employees/:employeeId/history`

### Calendar/Shifts
- `POST /calendar/shifts`
- `GET /calendar/shifts?from=&to=`
- `PATCH /calendar/shifts/:id`

### Leaves
- `POST /leaves`
- `GET /leaves`
- `PATCH /leaves/:id/approve`
- `PATCH /leaves/:id/reject`

### Reports
- `GET /reports/attendance-summary?from=&to=`
- `GET /reports/overtime?from=&to=`
- `GET /reports/absences?from=&to=`

### AI
- `GET /ai/daily-summary?date=`
- `GET /ai/alerts?from=&to=`
- `POST /ai/alerts/recompute`

## Validaciones críticas
- No permitir doble `clock-in` abierto.
- No permitir `clock-out` sin `clock-in` previo.
- Soporte turnos cruzando medianoche.
- Toda consulta filtrada por `company_id`.

## Seguridad
- JWT con rotación de refresh tokens.
- RBAC inicial: `admin`, `manager`, `employee`.
- Rate limiting por IP + tenant.
- Hash seguro de contraseñas.
- Registro en `AuditEvent` para acciones sensibles.

## IA: política de uso
Usar IA solo para:
- resumen diario,
- alertas de patrones.

No usar IA para:
- cálculos de horas,
- reglas de aprobación,
- validaciones core de asistencia.

## Estrategia de despliegue
- Entornos: dev / staging / prod.
- Migraciones DB versionadas.
- Feature flags por módulo para despliegue gradual.
