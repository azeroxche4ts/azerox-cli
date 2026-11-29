---
name: fastapi-services
description: Build production-grade FastAPI services with Pydantic v2 models, dependency injection, async endpoints, structured error handling, and pytest tests.
---

# FastAPI Service Engineering

Use this skill when creating or extending FastAPI microservices or REST backends.

## Guidelines
1. **Typed contracts**: Define Pydantic v2 request/response models with strict constraints (`Field(..., min_length=1, max_length=...)`).
2. **Async & DI**: Keep I/O non-blocking (`httpx.AsyncClient`, async DB drivers), use `Depends()` for shared resources, and use `lifespan` for startup/shutdown cleanup.
3. **Errors & status codes**: Return proper HTTP status codes (`201`, `400`, `404`, `422`) and `HTTPException` without leaking internal tracebacks.
4. **Verify**: Write `TestClient` / `httpx.AsyncClient` pytest tests covering normal, validation (`422`), and not-found (`404`) paths.
