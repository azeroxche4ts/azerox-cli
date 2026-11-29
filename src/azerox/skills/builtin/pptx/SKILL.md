---
name: pptx
description: Build and edit PowerPoint (.pptx) slide decks with structured layouts, typography, tables, charts, and speaker notes.
---

# PowerPoint (.pptx) Presentation Skill

Use this skill whenever creating, updating, or extracting content from `.pptx` presentations.

## Guidelines
1. **Library**: Use `python-pptx` (`Presentation`, slide layouts, shapes, text frames, tables, native charts). Set widescreen 16:9 (`Inches(13.333)` × `Inches(7.5)`) unless specified otherwise.
2. **Slide design discipline**:
   - Keep one clear takeaway per slide with concise bullets (max 5–6 points, short lines), generous margins, and consistent palette/fonts.
   - Prevent text overflow: size text boxes cleanly, set `word_wrap = True`, and scale font sizes appropriately.
   - Add presenter context in `slide.notes_slide.notes_text_frame.text`.
3. **Verification**: Validate slide count, non-overlapping bounding boxes, and optionally render to PDF via LibreOffice (`soffice --headless --convert-to pdf`) to inspect layout.
