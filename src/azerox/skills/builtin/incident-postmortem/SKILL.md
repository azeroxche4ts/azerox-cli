---
name: incident-postmortem
description: Triage production outages, reconstruct log timelines, isolate root causes, verify mitigations, and author blameless postmortems.
---

# Incident Triage & Postmortem

Use this skill when investigating live errors, regressions, service crashes, or authoring incident reports.

## Workflow
1. **Stabilize & scope**: Identify blast radius, recent deployments/commits (`git log`), and immediate safe mitigation.
2. **Timeline reconstruction**: Correlate timestamps across logs, HTTP status codes, and tracebacks without guessing missing facts.
3. **Root cause & follow-ups**: Document exact trigger, contributing factors, verification checks, and concrete prevention tasks with owners.
