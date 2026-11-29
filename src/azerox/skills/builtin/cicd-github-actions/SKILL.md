---
name: cicd-github-actions
description: Build fast, reliable GitHub Actions and CI/CD pipelines with dependency caching, matrix tests, lint/security gates, and release workflows.
---

# CI/CD & GitHub Actions

Use this skill when creating or troubleshooting `.github/workflows/*.yml` or automated build/test pipelines.

## Guidelines
1. **Least-privilege permissions**: Declare explicit `permissions:` (e.g. `contents: read`) at workflow or job level.
2. **Fast feedback**: Enable pip/npm/cargo caching, fail fast on lint/type errors, and separate unit tests from slow E2E jobs.
3. **Security hygiene**: Pin third-party action versions, never echo secrets in logs, and quote untrusted context variables (`github.event.*`).
4. **Verify**: Validate YAML syntax and ensure local `pytest` / lint commands match CI steps exactly.
