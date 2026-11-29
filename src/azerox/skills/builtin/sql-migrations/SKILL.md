---
name: sql-migrations
description: Design normalized SQL schemas, zero-downtime Alembic/SQL migrations, EXPLAIN ANALYZE index tuning, and parameterized queries.
---

# SQL & Schema Migrations

Use this skill when designing relational schemas, writing migrations, or fixing slow queries and N+1 bottlenecks.

## Guidelines
1. **Safe queries**: Always use parameterized queries (`?`, `$1`, `:param`)—never interpolate user input into SQL strings.
2. **Reversible migrations**: Write explicit `upgrade` and `downgrade` steps; keep schema changes backward-compatible when deploying rolling updates.
3. **Performance**: Inspect `EXPLAIN` / `EXPLAIN ANALYZE` output, add targeted composite/partial indexes for `WHERE`/`JOIN`/`ORDER BY` columns, and eliminate N+1 loops.
4. **Verify**: Test migrations on a fresh/temporary database (e.g. SQLite in `tmp_path`) before finalizing.
