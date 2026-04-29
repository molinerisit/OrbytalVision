# ADR-001 — Multi-tenant strategy for Flux MVP

- **Date:** 2026-04-13
- **Status:** Accepted
- **Decision makers:** Product + Architecture

## Context
Flux MVP needs strict tenant isolation with fast delivery and low ops overhead.

## Decision
For MVP we will use a **shared PostgreSQL schema** with **row-level isolation via `company_id`** in all business tables.

## Why this option
- Faster development for Sprint 1.
- Simpler migrations and reporting queries.
- Lower infrastructure cost for early-stage SaaS.

## Mandatory rules
1. Every business table must include `company_id`.
2. Every query must filter by `company_id` from auth context.
3. APIs must reject cross-tenant resource access.
4. Composite indexes must include `company_id` first.
5. Audit events must include `company_id` and actor metadata.

## Security controls
- JWT contains `company_id`, `user_id`, `role`.
- Middleware resolves tenant context before handlers.
- Role checks are performed after tenant checks.

## Consequences
### Positive
- Rapid MVP implementation.
- Easy local development and CI.

### Negative
- Requires strong discipline in repositories/query builders.
- Potential noisy-neighbor risk at large scale.

## Future evolution
If scale or enterprise needs require stronger isolation, migrate high-value tenants to **schema-per-tenant** using a controlled migration plan.
