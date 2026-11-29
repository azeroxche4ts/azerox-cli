---
name: spec-first
description: Clarify ambiguous requirements, write an implementation plan artifact, and confirm acceptance criteria before coding.
---

# Spec-First Workflow

Use this skill whenever a user request is broad, ambiguous, or creates a new app/page/system.

## Steps
1. **Extract the core requirements**: target deliverable, key sections/features, tech stack, visual style, and file paths.
2. **Resolve ambiguity early**: if critical design choices are unspecified (e.g., framework, layout, or data model), use `ask_question` with clear options instead of guessing blindly.
3. **Plan non-trivial builds**: for multi-file or complex tasks, write a concise plan with `write_artifact(..., user_facing=True, request_feedback=True)` listing exact files and verification steps.
4. **Stay scoped**: implement only what was asked for without inventing unrelated features.
