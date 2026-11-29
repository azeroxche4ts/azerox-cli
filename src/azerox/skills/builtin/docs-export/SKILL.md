---
name: docs-export
description: Create clean, editable documents in Markdown/HTML and export them cleanly to Word (.docx) or PDF for sharing.
---

# Shareable Docs & Export Skill

Use this skill when the user wants editable, shareable documents (reports, specs, proposals, SOPs) ready to export to Word (`.docx`) or PDF.

## Guidelines
1. **Clean source structure**: Write well-structured Markdown (or clean semantic HTML) with clear hierarchy (`H1`–`H3`), tables, callout sections, and a concise executive summary.
2. **Multi-format export**:
   - Export to `.docx` via `pandoc` or `python-docx`.
   - Export to `.pdf` via `pandoc`, `libreoffice --headless --convert-to pdf`, `weasyprint`, or `reportlab`.
3. **Verification**: Confirm both the editable source file and the exported `.docx`/`.pdf` artifact exist, are non-empty, and preserve tables/headings cleanly.
