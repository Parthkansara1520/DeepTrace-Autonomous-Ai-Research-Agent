"""
Utilities Package
=================
Contains citation validation and document generation modules:
- verify_citations: Deterministic verification of numeric in-text citations.
- save_markdown_report: Timestamped UTF-8 Markdown report persistence.
- export_report_to_pdf: Clean, styled PDF report generation via fpdf2.
"""

from utils.exporter import (
    verify_citations,
    save_markdown_report,
    export_report_to_pdf,
    sanitize_filename,
    sanitize_pdf_text,
)

__all__ = [
    "verify_citations",
    "save_markdown_report",
    "export_report_to_pdf",
    "sanitize_filename",
    "sanitize_pdf_text",
]
