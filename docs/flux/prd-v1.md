# Flux — PRD v1 (Producto)

## 1) Visión
**Flux: Tu equipo en movimiento, supervisado por IA.**  
SaaS de asistencia y RRHH que no solo registra fichajes, sino que ayuda a prevenir problemas operativos con alertas inteligentes.

## 2) Problema
Las PyMEs suelen resolver asistencia con planillas o herramientas parciales:
- baja trazabilidad,
- errores de cálculo de horas,
- poca anticipación de ausencias y tardanzas,
- escasa visibilidad para líderes.

## 3) Propuesta de valor
- Fichaje simple (clock in/out) con validaciones.
- Control horario y ausencias centralizado por empresa.
- Reportes accionables para gestión.
- IA liviana para alertas y resumen diario (solo donde agrega valor).

## 4) Segmento objetivo (MVP)
- Empresas de 10 a 300 empleados.
- Sectores con operación por turnos o fuerte disciplina horaria.
- Decisor: dueño/a, gerente de RRHH, operaciones.

## 5) Alcance MVP (6–10 semanas)
Incluye:
1. Autenticación + multi-tenant.
2. Empleados + roles básicos.
3. Fichaje (clock in/out) con historial.
4. Calendario y turnos básicos.
5. Reportes iniciales (horas, ausencias, puntualidad).
6. IA básica (alertas + resumen diario).

No incluye en MVP:
- Nómina completa,
- App mobile nativa completa,
- IA predictiva avanzada de alta complejidad.

## 6) Objetivos de negocio (primeros 90 días)
- Activar 10 empresas piloto.
- Retención mensual > 85% en pilotos.
- Tiempo medio de fichaje < 5 segundos.
- 80% de líderes consultan dashboard al menos 2 veces/semana.

## 7) Métricas de producto
- % asistencia por empresa y equipo.
- puntualidad (llegadas tarde / total jornadas).
- horas extra por empleado.
- tasa de aprobación de licencias.
- alertas útiles (alertas confirmadas / alertas emitidas).

## 8) Requisitos no funcionales
- Multi-tenant seguro por `tenant_id`.
- Auditoría de eventos clave.
- Escalable horizontalmente en backend.
- Cumplimiento de timezone por empresa.
- Disponibilidad objetivo MVP: 99.5%.

## 9) Riesgos y mitigación
- **Scope creep** → definición de “No MVP”.
- **Costo IA** → presupuesto por tenant + fallback por reglas.
- **Errores de cálculo horario** → pruebas unitarias por edge cases (turnos nocturnos, DST, fichaje faltante).

## 10) Criterios de aceptación del MVP
- Una empresa puede crear cuenta, cargar empleados, fichar y ver reportes básicos en < 1 hora de setup.
- Reportes de horas y ausencias son consistentes con eventos de asistencia.
- Alertas IA diarias se generan automáticamente y con bajo costo.
