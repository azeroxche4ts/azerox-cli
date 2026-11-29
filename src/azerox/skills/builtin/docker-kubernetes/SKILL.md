---
name: docker-kubernetes
description: Author multi-stage Dockerfiles, Compose stacks, non-root container hardening, healthchecks, and Kubernetes/Helm deployment manifests.
---

# Docker & Kubernetes Engineering

Use this skill when containerizing services, optimizing image sizes, or authoring Kubernetes manifests.

## Best Practices
1. **Multi-stage builds**: Separate build dependencies from minimal runtime images (`python:3.12-slim`, `node:22-alpine`, `distroless`), and pin base image tags.
2. **Container security**: Run as a non-root `USER`, add `.dockerignore`, never bake secrets into `ENV`/`ARG`, and include a `HEALTHCHECK`.
3. **Kubernetes readiness**: Define `requests`/`limits`, `readinessProbe`, `livenessProbe`, and `ConfigMap`/`Secret` references explicitly.
4. **Verify**: Validate with `docker build`, `docker compose config`, or `kubectl apply --dry-run=client` when available.
