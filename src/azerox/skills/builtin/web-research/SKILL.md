---
name: web-research
description: Search the web for current documentation, releases, APIs, news, and technical facts with source citations.
---

# Web Research Skill

Use this skill when the user needs current/live information, library versions, API specs, CVEs, or documentation beyond static files.

## Workflow
1. **Query cleanly**: Run targeted `web_search` queries for current facts, official docs, or release notes.
2. **Inspect primary sources**: Use `fetch_url` or `browser_action` (`open` / `text`) on authoritative URLs to verify exact details rather than relying on short snippets alone.
3. **Synthesize with citations**: Cross-check facts across sources, clearly note publication/version dates when relevant, and include clickable source URLs.
