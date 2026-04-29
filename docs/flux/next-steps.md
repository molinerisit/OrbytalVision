# Flux — Qué sigue (ejecución recomendada)

## Prioridad 1 (inmediata)
1. Persistir `Company`, `User`, `Employee`, `AttendanceRecord`, `AuditEvent` en PostgreSQL.
2. Reemplazar stores en memoria por repositorios con filtro obligatorio por `company_id`.
3. Agregar migraciones iniciales y seeds para entorno local.

## Prioridad 2 (estabilización)
1. Tests unitarios de auth (token firmado, expiración, refresh/logout).
2. Tests de integración para asistencia (doble clock-in, clock-out inválido, historial, summary).
3. Tests de auditoría (`register/login/invite/clock-in/clock-out` deben generar eventos).

## Prioridad 3 (valor producto)
1. Endpoint de reporte diario (horas trabajadas básicas).
2. Alertas automáticas simples (ausencia y tardanza).
3. Dashboard inicial para admin con métricas de hoy.
