# Flux Backend (Scaffold+)

Base técnica inicial para Sprint 1 + inicio del core de asistencia.

## Incluye
- Estructura modular por dominio (`auth`, `companies`, `users`, `employees`, `attendance`, `audit`).
- Middleware de auth con soporte para `Bearer token` firmado HMAC-SHA256.
- Fallback por headers solo si `ALLOW_HEADER_AUTH_FALLBACK=true`.
- Sesiones refresh en memoria con rotación (`/auth/refresh`) y cierre de sesión (`/auth/logout`).
- Passwords hasheadas con `crypto.scryptSync` + comparación segura.
- Validación de payloads con util común (`validateRequiredStringFields`).
- Errores HTTP consistentes (`code`, `message`, `details`).
- Tipados mínimos locales en `src/types/shims.d.ts` para permitir `tsc --noEmit` en entornos sin instalación de dependencias.
- Protección por rol para endpoints de usuarios y auditoría.
- CRUD de empleados en memoria aislado por tenant.
- Clock in/out en memoria por tenant con validación de doble fichaje.
- Registro de eventos de auditoría para acciones críticas.

## Variables de entorno
Copiar `.env.example` y ajustar:
- `PORT`
- `FLUX_AUTH_SECRET` (**obligatorio** en producción).
- `ALLOW_HEADER_AUTH_FALLBACK` (usar `false` fuera de desarrollo).
- `NODE_ENV`

## Ejecutar
```bash
npm install
npm run dev
```

Pruebas unitarias utilitarias (sin DB):
```bash
npm run test:common
```

## Flujo rápido
1. `POST /auth/register` con `{ companyName, timezone, email, password }`
2. Usar `accessToken` en `Authorization: Bearer <token>`
3. Crear empleados y fichar:
   - `POST /employees`
   - `POST /attendance/clock-in`
   - `POST /attendance/clock-out`
4. Renovar sesión con `POST /auth/refresh`.
5. Revisar auditoría desde admin en `GET /audit/events`.

## Endpoints
- `GET /health`
- `POST /auth/register`
- `POST /auth/login`
- `POST /auth/refresh`
- `POST /auth/logout`
- `GET /companies/me`
- `GET /users` (admin)
- `POST /users/invite` (admin)
- `GET /employees`
- `POST /employees`
- `PATCH /employees/:id`
- `DELETE /employees/:id`
- `POST /attendance/clock-in`
- `POST /attendance/clock-out`
- `GET /attendance/employees/:employeeId/status`
- `GET /attendance/employees/:employeeId/history`
- `GET /attendance/summary/today`
- `GET /audit/events?limit=50` (admin)


## Deploy en Railway
1. Crear proyecto en Railway y conectar este repositorio.
2. Railway detectará `railway.toml` en la raíz y usará `flux-backend/Dockerfile`.
3. Configurar variables de entorno en Railway:
   - `FLUX_AUTH_SECRET` (obligatoria)
   - `NODE_ENV=production`
   - `ALLOW_HEADER_AUTH_FALLBACK=false`
4. Deploy y validar `GET /health`.

> Nota: GitHub Pages solo publica docs estáticas; el backend se despliega en Railway.


## CI Deploy a Railway (opcional)
Se agregó workflow `.github/workflows/deploy-railway.yml` para deploy automático.

Secrets requeridos en GitHub:
- `RAILWAY_TOKEN`
- `RAILWAY_PROJECT_ID`
- `RAILWAY_SERVICE_ID`

Se dispara en push a `main/master/work` cuando cambia `flux-backend/**` o `railway.toml`.
