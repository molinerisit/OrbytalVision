# Flux — Sprint 2 Backlog (Asistencia Core)

## Objetivo del sprint
Entregar fichaje operativo (clock in/out) con validaciones base y trazabilidad por empleado.

## Historias priorizadas

### FLX-201 — Clock in
**Como** empleado  
**Quiero** registrar entrada  
**Para** iniciar mi jornada.

**Criterios de aceptación**
- Endpoint registra `clock_in` con timestamp.
- No permite doble entrada sin salida previa.
- Responde error claro en conflicto.

### FLX-202 — Clock out
**Como** empleado  
**Quiero** registrar salida  
**Para** cerrar mi jornada.

**Criterios de aceptación**
- Endpoint registra `clock_out`.
- No permite salida sin entrada abierta.
- Conserva orden cronológico por empleado.

### FLX-203 — Historial de asistencia
**Como** admin o empleado  
**Quiero** consultar historial de fichajes  
**Para** verificar asistencia.

**Criterios de aceptación**
- Listado por empleado.
- Aislamiento multi-tenant garantizado.
- Formato consistente para integraciones.

### FLX-204 — Hardening de API
**Como** equipo técnico  
**Quiero** robustecer manejo de errores y validaciones  
**Para** reducir fallas en producción.

**Criterios de aceptación**
- Respuestas 400/401/403/404/409 consistentes.
- Logging básico de requests sensibles.
- Documentación de flujos principales actualizada.

## DoD del sprint
- Endpoints de asistencia estables en entorno local.
- Sin cruces de datos entre tenants.
- Casos borde principales cubiertos en pruebas.
