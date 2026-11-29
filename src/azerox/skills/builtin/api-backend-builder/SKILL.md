---
name: api-backend-builder
description: Design and implement reliable REST/API backends with input validation, error handling, secret hygiene, and tests.
---

# API & Backend Builder

Use this skill when creating or modifying backend services, APIs, databases, or integrations.

## Standards
1. **Schema validation**: validate all incoming payloads and query parameters explicitly; return clear `4xx` errors on invalid input.
2. **Security & secrets**: never hardcode API keys or credentials; read from environment variables or `SecretVault`.
3. **Error handling**: handle timeouts, upstream failures, and edge cases gracefully without leaking stack traces.
4. **Automated tests**: add unit/integration tests covering happy paths and error cases, and run them before finishing.
