"""
Citation Verification & Report Exporter Utilities
=================================================
Provides deterministic citation validation against reference catalogs,
robust Markdown report persistence, and publication-grade PDF generation via fpdf2.
"""

from datetime import datetime
import logging
import os
import re
from typing import Any, Dict, List, Optional, Set

# Defensive import for fpdf2
try:
    from fpdf import FPDF
except ImportError:
    FPDF = None  # type: ignore

# Configure module logger
logger = logging.getLogger("utils.exporter")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [Exporter] %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# ==============================================================================
# 1. DETERMINISTIC CITATION VALIDATION
# ==============================================================================

def verify_citations(report_markdown: str, references: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Deterministically extracts and audits numeric inline citations against a reference catalog.

    Detects inline citations matching [1], [2], [1, 3], [1, 2, 5], etc.
    Validates every cited ID against the IDs provided in `references`.

    Args:
        report_markdown: Full Markdown text of the generated research report.
        references: List of reference dictionaries containing 'id' keys.

    Returns:
        A dictionary containing:
        {
            "cited_ids": List[int],          # Sorted list of unique citation IDs found in text
            "invalid_citations": List[int],  # IDs cited in text but missing from references
            "unused_references": List[int],  # References provided but never cited in text
            "is_clean": bool                 # True if all cited IDs exist in references
        }
    """
    if not report_markdown:
        logger.warning("Empty report text supplied to verify_citations.")
        return {
            "cited_ids": [],
            "invalid_citations": [],
            "unused_references": [int(r["id"]) for r in references if "id" in r],
            "is_clean": True,
        }

    # Regex matching numeric citations inside brackets: [1], [1, 2], [1, 3, 5]
    # Ignores standard markdown links like [Text](url) because the bracket contains non-digits
    citation_pattern = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")

    cited_ids_set: Set[int] = set()
    for match in citation_pattern.finditer(report_markdown):
        matched_str = match.group(1)
        # Split comma-separated IDs
        for num_part in matched_str.split(","):
            cleaned_num = num_part.strip()
            if cleaned_num.isdigit():
                cited_ids_set.add(int(cleaned_num))

    # Extract all valid reference IDs from references list
    valid_ref_ids_set: Set[int] = set()
    for ref in references:
        ref_id = ref.get("id")
        if ref_id is not None:
            try:
                valid_ref_ids_set.add(int(ref_id))
            except (ValueError, TypeError):
                logger.debug(f"Non-integer reference ID skipped: {ref_id}")

    cited_ids = sorted(list(cited_ids_set))
    invalid_citations = sorted(list(cited_ids_set - valid_ref_ids_set))
    unused_references = sorted(list(valid_ref_ids_set - cited_ids_set))
    is_clean = len(invalid_citations) == 0

    logger.info(
        f"Citation verification: {len(cited_ids)} cited IDs, "
        f"{len(invalid_citations)} invalid, {len(unused_references)} unused (Clean: {is_clean})."
    )

    return {
        "cited_ids": cited_ids,
        "invalid_citations": invalid_citations,
        "unused_references": unused_references,
        "is_clean": is_clean,
    }


# ==============================================================================
# 2. MARKDOWN REPORT PERSISTENCE
# ==============================================================================

def sanitize_filename(name: str, max_length: int = 50) -> str:
    """Sanitizes a string into a safe, filesystem-friendly filename segment."""
    sanitized = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name.lower())
    sanitized = re.sub(r"_+", "_", sanitized).strip("_")
    return sanitized[:max_length] if sanitized else "research_report"


def save_markdown_report(
    topic: str,
    report_markdown: str,
    references: List[Dict[str, Any]],
    output_dir: str = "outputs",
) -> str:
    """Saves the complete Markdown report to a timestamped file.

    Appends the formatted bibliography if not already present in the Markdown.

    Args:
        topic: Research topic title used for filename generation.
        report_markdown: Main report body in Markdown.
        references: List of reference dictionaries used in citations.
        output_dir: Target folder to store output files.

    Returns:
        The absolute or relative file path of the saved Markdown document.
    """
    os.makedirs(output_dir, exist_ok=True)
    clean_topic = sanitize_filename(topic)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"report_{clean_topic}_{timestamp}.md"
    file_path = os.path.join(output_dir, filename)

    content = report_markdown.strip()

    # Check if references section is already present in the text
    has_ref_section = bool(
        re.search(r"^#{1,3}\s+(References|Bibliography|Sources)", content, re.IGNORECASE | re.MULTILINE)
    )

    if not has_ref_section and references:
        content += "\n\n## References & Bibliography\n\n"
        for ref in references:
            rid = ref.get("id", "N/A")
            title = ref.get("title", "Untitled")
            domain = ref.get("source_domain", "")
            url = ref.get("url", "")
            domain_part = f" - *{domain}*" if domain else ""
            content += f"[{rid}] **{title}**{domain_part}  \n<{url}>\n\n"

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)

    logger.info(f"Markdown report successfully saved: {file_path}")
    return os.path.abspath(file_path)


# ==============================================================================
# 3. CLEAN PDF EXPORTER (FPDF2)
# ==============================================================================

def sanitize_pdf_text(text: str) -> str:
    """Normalizes Unicode characters into Latin-1 compatible representations.

    Prevents FPDF from throwing UnicodeEncodeError on smart quotes, dashes,
    bullets, and extended characters.
    """
    if not text:
        return ""
    # Smart quotes & dashes
    text = text.replace("“", '"').replace("”", '"').replace("„", '"')
    text = text.replace("‘", "'").replace("’", "'").replace("`", "'")
    text = text.replace("—", " - ").replace("–", " - ")
    text = text.replace("…", "...")
    text = text.replace("•", "-")
    text = text.replace("™", "(TM)").replace("©", "(C)").replace("®", "(R)")
    # Strip markdown bold/italic markers for safe multi-cell text rendering
    text = text.replace("**", "").replace("__", "")
    # Safe encoding to latin-1
    return text.encode("latin-1", "replace").decode("latin-1")


# Defensive base class handling when fpdf is not yet installed
_BasePDF = FPDF if FPDF is not None else object


class ResearchPDFDocument(_BasePDF):
    """Custom FPDF subclass providing academic running headers, page numbers, and margins."""

    def __init__(self, topic: str):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.topic = topic
        self.set_auto_page_break(auto=True, margin=15)
        self.set_margins(left=20, top=20, right=20)

    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(120, 120, 120)
            title = sanitize_pdf_text(self.topic)
            if len(title) > 70:
                title = title[:67] + "..."
            self.cell(0, 8, title, border=0, align="L")
            self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(140, 140, 140)
        self.cell(
            0,
            10,
            f"Page {self.page_no()}/{{nb}} | DeepTrace Autonomous AI Research Agent",
            align="C",
        )


def export_report_to_pdf(
    topic: str,
    report_markdown: str,
    references: List[Dict[str, Any]],
    output_dir: str = "outputs",
) -> str:
    """Converts a Markdown research report and references into an academic PDF document.

    Handles headings (#, ##, ###), lists, body text, and bibliography with
    proper line-wrapping and character encoding sanitization.

    Args:
        topic: The research topic title.
        report_markdown: The Markdown body generated by the Writer Agent.
        references: List of reference dictionaries.
        output_dir: Output folder for generated PDF.

    Returns:
        The absolute file path of the generated PDF.
    """
    if FPDF is None:
        raise ImportError(
            "The 'fpdf2' package is required for PDF export. Install via: pip install fpdf2"
        )

    os.makedirs(output_dir, exist_ok=True)
    clean_topic = sanitize_filename(topic)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_filename = f"report_{clean_topic}_{timestamp}.pdf"
    pdf_path = os.path.join(output_dir, pdf_filename)

    pdf = ResearchPDFDocument(topic=topic)
    pdf.alias_nb_pages()
    pdf.add_page()

    # Title Banner
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(24, 43, 73)  # Dark Navy
    clean_title = sanitize_pdf_text(topic)
    pdf.multi_cell(0, 9, clean_title, align="L")
    pdf.ln(2)

    # Subtitle Metadata
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(110, 110, 110)
    meta_line = f"Generated by DeepTrace AI Research Agent | {datetime.now().strftime('%B %d, %Y')}"
    pdf.cell(0, 6, sanitize_pdf_text(meta_line), ln=True)
    pdf.ln(5)

    # Horizontal Divider Rule
    pdf.set_draw_color(220, 226, 235)
    pdf.line(pdf.get_x(), pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(6)

    # Process Markdown Line by Line
    lines = report_markdown.split("\n")
    in_code_block = False

    for line in lines:
        trimmed = line.strip()

        # Handle Code Fences
        if trimmed.startswith("```"):
            in_code_block = not in_code_block
            continue

        if not trimmed:
            pdf.ln(3)
            continue

        clean_line = sanitize_pdf_text(trimmed)

        # H1 Heading (# Heading)
        if trimmed.startswith("# "):
            pdf.ln(4)
            pdf.set_font("Helvetica", "B", 15)
            pdf.set_text_color(26, 54, 93)
            pdf.multi_cell(0, 8, clean_line[2:])
            pdf.ln(2)

        # H2 Heading (## Heading)
        elif trimmed.startswith("## "):
            pdf.ln(4)
            pdf.set_font("Helvetica", "B", 12)
            pdf.set_text_color(43, 108, 176)
            pdf.multi_cell(0, 7, clean_line[3:])
            pdf.ln(2)

        # H3 Heading (### Heading)
        elif trimmed.startswith("### "):
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(45, 55, 72)
            pdf.multi_cell(0, 6, clean_line[4:])
            pdf.ln(1)

        # Bullet List Items (- item or * item)
        elif trimmed.startswith(("- ", "* ")):
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(40, 40, 40)
            bullet_text = "  - " + clean_line[2:]
            pdf.multi_cell(0, 5, bullet_text)
            pdf.ln(1)

        # Monospace/Blockquote/Table Line
        elif in_code_block or trimmed.startswith(("> ", "|")):
            pdf.set_font("Courier", "", 8)
            pdf.set_text_color(80, 80, 80)
            pdf.multi_cell(0, 4.5, clean_line)

        # Standard Body Paragraph
        else:
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(33, 37, 41)
            pdf.multi_cell(0, 5.2, clean_line)
            pdf.ln(1.5)

    # Append References if not already part of the document
    has_ref_heading = bool(
        re.search(r"^#{1,3}\s+(References|Bibliography)", report_markdown, re.IGNORECASE | re.MULTILINE)
    )

    if not has_ref_heading and references:
        pdf.ln(6)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(26, 54, 93)
        pdf.cell(0, 8, "References & Bibliography", ln=True)
        pdf.ln(3)

        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(70, 70, 70)

        for ref in references:
            rid = ref.get("id", "N/A")
            title = sanitize_pdf_text(ref.get("title", "Untitled Source"))
            domain = sanitize_pdf_text(ref.get("source_domain", ""))
            url = ref.get("url", "")
            domain_str = f" ({domain})" if domain else ""
            ref_entry = f"[{rid}] {title}{domain_str}\n     {url}"
            pdf.multi_cell(0, 4.5, ref_entry)
            pdf.ln(2)

    pdf.output(pdf_path)
    logger.info(f"PDF report successfully exported: {pdf_path}")
    return os.path.abspath(pdf_path)


# ==============================================================================
# CLI TEST HARNESS
# ==============================================================================

if __name__ == "__main__":
    sample_topic = "Agentic Workflows in LangGraph and Gemini 2.5"

    sample_report = """# Agentic Workflows in LangGraph and Gemini 2.5

## Executive Summary
Autonomous research agents require cyclic topologies to support reflection, critique, and targeted verification [1].
Recent implementations with Google Gemini 2.5 models demonstrate superior structured reasoning [2].

## Architectural Components
- **StateGraph Orchestrator**: Manages state transitions deterministically [1, 2].
- **Critic Node**: Audits factual grounding and flags missing evidence [3].
- **Refinement Loop**: Prevents hallucinations by gating report writing until consensus is achieved [1, 3].

Invalid citation test: Some claims rely on speculative projections [99].
"""

    sample_references = [
        {"id": 1, "title": "LangGraph: Cyclical Multi-Agent Architectures", "source_domain": "langchain.com", "url": "https://langchain.com/langgraph"},
        {"id": 2, "title": "Gemini 2.5: Multimodal Reasoning Technical Report", "source_domain": "deepmind.google", "url": "https://deepmind.google/gemini"},
        {"id": 3, "title": "Fact-Checking with Autonomous AI Critic Nodes", "source_domain": "arxiv.org", "url": "https://arxiv.org/abs/2405.00000"},
        {"id": 4, "title": "Unused Reference for Testing Audit", "source_domain": "example.com", "url": "https://example.com/test"},
    ]

    print("=" * 80)
    print(" TESTING CITATION VERIFICATION & REPORT EXPORT")
    print("=" * 80)

    # 1. Test Citation Verification
    print("\n[1] Running verify_citations()...")
    audit = verify_citations(sample_report, sample_references)
    print(f"    Cited IDs:           {audit['cited_ids']}")
    print(f"    Invalid Citations:   {audit['invalid_citations']} (Expected [99])")
    print(f"    Unused References:   {audit['unused_references']} (Expected [4])")
    print(f"    Is Clean:            {audit['is_clean']} (Expected False)")

    # 2. Test Markdown Export
    print("\n[2] Running save_markdown_report()...")
    md_file = save_markdown_report(sample_topic, sample_report, sample_references, output_dir="outputs")
    print(f"    Saved Markdown file: {md_file}")

    # 3. Test PDF Export
    print("\n[3] Running export_report_to_pdf()...")
    if FPDF is not None:
        try:
            pdf_file = export_report_to_pdf(sample_topic, sample_report, sample_references, output_dir="outputs")
            print(f"    Saved PDF file:      {pdf_file}")
        except Exception as err:
            print(f"    PDF generation failed: {err}")
    else:
        print("    [!] 'fpdf2' is not installed in current environment; install via: pip install fpdf2")

    print("\n[✓] Phase 5 Exporter module test completed.")
