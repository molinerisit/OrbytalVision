# Flux — Sprint 1 Backlog (1 semana)

## Objetivo del sprint
Tener base funcional multi-tenant con autenticación, empresas, usuarios y empleados.

## Historias priorizadas

### FLX-001 — Registro y login
**Como** admin de empresa  
**Quiero** registrarme e iniciar sesión  
**Para** acceder al sistema de mi empresa.

**Criterios de aceptación**
- Registro crea `Company` + `User admin`.
- Login devuelve access/refresh token.
- Password hasheada.

### FLX-002 — Contexto multi-tenant
**Como** sistema  
**Quiero** asociar datos a `company_id`  
**Para** aislar información por empresa.

**Criterios de aceptación**
- Middleware inyecta `company_id` autenticado.
- Todos los endpoints de dominio filtran por tenant.
- Test de aislamiento entre 2 empresas.

### FLX-003 — CRUD de empleados
**Como** admin  
**Quiero** crear/editar/listar empleados  
**Para** preparar operación de fichaje.

**Criterios de aceptación**
- Endpoints CRUD operativos.
- Validación de campos obligatorios.
- Listado paginado simple.

### FLX-004 — Roles básicos
**Como** admin  
**Quiero** asignar roles  
**Para** controlar permisos de acceso.

**Criterios de aceptación**
- Roles `admin` y `employee` activos.
- Endpoints protegidos por rol.

### FLX-005 — Auditoría mínima
**Como** admin  
**Quiero** trazabilidad de acciones críticas  
**Para** investigar incidentes.

**Criterios de aceptación**
- Registrar login, creación de empleado y cambio de rol.
- Guardar actor, entidad, timestamp.

## Definición de Done (DoD)
- Código modular y tipado.
- Pruebas unitarias de auth + tenant guard.
- Variables de entorno documentadas.
- Sin errores críticos en lint/test.

## Riesgos del sprint
- Complejidad inicial de auth + tenant.
- Falta de convención de módulos.

## Entregables
- API base corriendo en local.
- Colección de endpoints (Postman/Bruno).
- Documento de decisiones técnicas actualizado.
