---
name: file-analyzer
description: Read and analyze uploaded files (.user_uploaded/ or workspace) including PDFs, spreadsheets, Word docs, CSVs, JSON, logs, and images.
---

# Uploaded File & Document Analyzer

Use this skill when inspecting files attached via `/attach` (stored in `.user_uploaded/`) or data/document files in the workspace.

## Guidelines
1. **Identify format first**: Check extension and magic/structure before parsing.
   - Text/code/CSV/JSON/logs: read directly with `read_file` (bounded line ranges for large files) or Python analysis in `scratch/`.
   - PDFs: extract text and tables using `pdfplumber` / `pypdf` (or OCR via `pytesseract` if scanned).
   - Spreadsheets (`.xlsx`): inspect sheet names, row/column dimensions, formulas, and summary statistics with `openpyxl` / `pandas`.
   - Word (`.docx`): extract paragraphs, headings, tables, comments, and tracked changes with `python-docx` / `zipfile`.
   - Images: inspect dimensions/metadata/EXIF/OCR (`PIL`/`pytesseract`) or pass to vision-capable models when supported.
2. **Evidence-backed answers**: Cite exact filenames, sheet/page numbers, row counts, and observed values without guessing unseen contents.
