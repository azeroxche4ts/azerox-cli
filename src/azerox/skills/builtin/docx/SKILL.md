---
name: docx
description: Create and edit Word (.docx) documents, including styles, tables, tracked changes, comments, and find-and-replace.
---

# Word (.docx) Document Skill

Use this skill whenever creating, editing, reviewing, or converting Microsoft Word (`.docx`) files.

## Recommended Workflow
1. **Creation & standard formatting**: Use `python-docx` (`Document`, headings, paragraphs, runs, tables, margins, headers/footers). Save temporary helper scripts in `scratch/` when needed.
2. **Tracked changes (`w:ins` / `w:del`), comments (`comments.xml`), and exact XML find-and-replace**:
   - A `.docx` file is a ZIP archive containing `word/document.xml`, `word/comments.xml`, etc.
   - For tracked changes or comments not directly exposed by `python-docx`, unpack or inspect with `zipfile` + `xml.etree.ElementTree` / `lxml`, insert valid OOXML elements (`w:ins`, `w:del`, `w:commentRangeStart`/`End`, `w:commentReference`) with author/date attributes, and repack cleanly.
3. **Validation**: Re-open the generated `.docx` with `python-docx` (or convert to PDF/images with LibreOffice `soffice --headless --convert-to pdf`) to verify zero XML corruption and clean layout.
