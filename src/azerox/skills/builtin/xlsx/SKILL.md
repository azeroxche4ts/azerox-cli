---
name: xlsx
description: Create and edit Excel (.xlsx) and CSV spreadsheets, add dynamic Excel formulas, clean messy data, and build charts.
---

# Excel & CSV (.xlsx / .csv) Skill

Use this skill for spreadsheet generation, data cleaning, financial/analytical models, and embedded Excel charts.

## Guidelines
1. **Excel workbooks (`.xlsx`)**:
   - Use `openpyxl` for formatting, column widths, number formats (`$#,##0.00`, `0.0%`), frozen header panes, auto-filters, and native `BarChart` / `LineChart` / `PieChart`.
   - Always write **real Excel formulas** (`=SUM(B2:B10)`, `=AVERAGE(...)`, `=IF(...)`, `=XLOOKUP(...)`) rather than hardcoding calculated totals.
2. **Data cleaning & CSV**:
   - Use `pandas` (or Python `csv`) to normalize headers, trim whitespace, standardize dates/types, deduplicate rows, and handle missing values explicitly.
3. **Verification**: Re-read the saved workbook/CSV in Python to confirm formula syntax, sheet names, row counts, and zero `#REF!` / `#VALUE!` / encoding errors.
