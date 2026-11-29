---
name: pdf
description: Create, merge, split, fill forms, extract text and tables, and OCR scanned PDF files.
---

# PDF Processing Skill

Use this skill for all PDF creation, manipulation, extraction, form filling, and OCR workflows.

## Tooling & Workflow
1. **Create PDFs**: Use `reportlab` (or `weasyprint` / HTML-to-PDF via `soffice`) with clean margins, pagination, and embedded tables/headers.
2. **Merge, split, rotate & fill forms**: Use `pypdf` (`PdfReader`, `PdfWriter`, `append`, `update_page_form_field_values`).
3. **Extract text & tables**: Prefer `pdfplumber` (or `pypdf`/`pdftotext`) for structured tables and text extraction.
4. **OCR scanned PDFs**: If extracted text is empty/garbled, rasterize pages (`pdftoppm` / `pdf2image`) and run `pytesseract` or `tesseract` / `ocrmypdf`, then verify extracted text quality.
