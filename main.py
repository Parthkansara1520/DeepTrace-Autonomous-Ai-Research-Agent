"""
AI Autonomous Research Agent - CLI Entry Point (100% Local / Zero API Keys)
============================================================================
Command-line interface to execute autonomous multi-agent research runs locally
via Ollama (gemma3:4b default) and DuckDuckGo Search.

Usage:
    python main.py --topic "Your research topic"
    python main.py --topic "Your topic" --model gemma3:4b --max-revisions 1
"""

import argparse
from datetime import datetime
import os
import sys
import time
from typing import Any, Dict

from dotenv import load_dotenv
import requests

# Load configuration
load_dotenv()
from config import settings
from graph import build_research_graph
from state import ResearchState, create_initial_state
from utils.exporter import (
    export_report_to_pdf,
    save_markdown_report,
    verify_citations,
)


def parse_arguments() -> argparse.Namespace:
    """Configures and parses CLI arguments."""
    parser = argparse.ArgumentParser(
        description="DeepTrace: 100% Local Autonomous AI Research Agent CLI (Ollama + DuckDuckGo)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--topic",
        "-t",
        type=str,
        required=True,
        help="Primary research topic or technical inquiry to investigate",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default=settings.ollama_model,
        help="Local Ollama model identifier (e.g. 'gemma3:4b', 'llama3.2:3b', 'mistral')",
    )
    parser.add_argument(
        "--max-revisions",
        "-r",
        type=int,
        default=settings.max_revisions,
        help="Maximum reflection/critic loops permitted before concluding synthesis",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default=settings.output_dir,
        help="Directory where generated Markdown and PDF reports will be saved",
    )
    return parser.parse_args()


def check_ollama_status(base_url: str) -> None:
    """Performs live health check against local Ollama service."""
    try:
        url = f"{base_url.rstrip('/')}/api/tags"
        response = requests.get(url, timeout=2)
        if response.status_code == 200:
            models = [m.get("name", "") for m in response.json().get("models", [])]
            print(f"[✓] Local Ollama server connected at {base_url}")
            if any("gemma3:4b" in m.lower() for m in models):
                print("[✓] Model 'gemma3:4b' is installed and ready.")
            else:
                print("[!] Notice: 'gemma3:4b' not detected in installed Ollama tags.")
                print("    Pull it anytime via: ollama pull gemma3:4b")
            return
    except Exception:
        pass

    print(f"\n[WARNING] Cannot reach local Ollama server at {base_url}.")
    print("          Please ensure Ollama is running: open another terminal and run `ollama serve`.")
    print("          If Ollama is on a custom port, set OLLAMA_BASE_URL=http://localhost:<port>\n")


def run_cli():
    """Main CLI execution routine."""
    args = parse_arguments()
    topic = args.topic.strip()

    # Update runtime settings
    settings.ollama_model = args.model
    settings.max_revisions = args.max_revisions
    os.environ["OLLAMA_MODEL"] = args.model
    os.makedirs(args.output_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print("  DEEPTRACE: 100% LOCAL AUTONOMOUS RESEARCH AGENT (ZERO API KEYS)")
    print(f"  Topic:           {topic}")
    print(f"  Ollama Model:    {args.model}")
    print(f"  Ollama Host:     {settings.ollama_base_url}")
    print(f"  Max Revisions:   {args.max_revisions}")
    print(f"  Output Dir:      {args.output_dir}")
    print("=" * 80)

    # Health check
    check_ollama_status(settings.ollama_base_url)

    # Compile the LangGraph workflow
    try:
        app = build_research_graph()
    except Exception as exc:
        print(f"\n[ERROR] Failed to compile LangGraph workflow: {exc}")
        print("        Verify your virtual environment dependencies: pip install -r requirements.txt")
        sys.exit(1)

    initial_state = create_initial_state(topic)
    accumulated_state: Dict[str, Any] = {}
    start_time = time.time()

    print("\n[*] Initializing local multi-agent research stream...\n")

    try:
        for output in app.stream(initial_state):
            for node_name, state_update in output.items():
                accumulated_state.update(state_update)
                t_stamp = datetime.now().strftime("%H:%M:%S")

                print(f"[{t_stamp}] >>> NODE COMPLETED: [{node_name.upper()}]")

                if node_name == "planner":
                    sub_q = state_update.get("sub_questions", [])
                    queries = state_update.get("search_queries", [])
                    print(f"    Sub-Questions Formulated ({len(sub_q)}):")
                    for idx, q in enumerate(sub_q, 1):
                        print(f"      {idx}. {q}")
                    print(f"    DuckDuckGo Queries ({len(queries)}):")
                    for query in queries:
                        print(f"      • \"{query}\"")

                elif node_name == "researcher":
                    sources = state_update.get("raw_sources", [])
                    domains = list({s.get("source_domain", "") for s in sources if s.get("source_domain")})
                    print(f"    Total Accumulated Sources: {len(sources)}")
                    print(f"    Consulted Domains: {', '.join(domains[:6])}")
                    if sources:
                        latest = sources[-1]
                        print(f"    Latest Source: [{latest.get('id')}] {latest.get('title')[:60]}...")

                elif node_name == "critic":
                    facts = state_update.get("verified_facts", [])
                    gaps = state_update.get("critique_has_major_gaps", False)
                    rev = state_update.get("revision_count", 0)
                    print(f"    Verified Claims Extracted: {len(facts)}")
                    if gaps:
                        print(f"    ⚠️ Evidentiary Gaps! Reflection Loop ({rev}/{args.max_revisions})...")
                        print(f"    Critique Feedback: {state_update.get('critique_feedback', '')[:100]}...")
                    else:
                        print("    ✓ All key sub-questions verified. Ready for synthesis.")

                elif node_name == "writer":
                    report = state_update.get("final_report", "")
                    refs = state_update.get("references", [])
                    print(f"    Synthesis Complete. Document length: {len(report):,} characters across {len(refs)} references.")

                print()

    except KeyboardInterrupt:
        print("\n[!] Execution cancelled by user.")
        sys.exit(0)
    except Exception as run_err:
        print(f"\n[ERROR] Graph execution failed: {run_err}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    elapsed_time = time.time() - start_time
    final_report = accumulated_state.get("final_report", "")
    references = accumulated_state.get("references", [])
    verified_facts = accumulated_state.get("verified_facts", [])

    if not final_report:
        print("[!] Warning: No report content was generated.")
        sys.exit(1)

    # Deterministic Citation Verification
    print("=" * 80)
    print("  DETERMINISTIC CITATION AUDIT")
    print("=" * 80)
    audit = verify_citations(final_report, references)

    print(f"  • Total Cited Source IDs in Text:  {audit['cited_ids']}")
    print(f"  • Invalid (Hallucinated) Citations: {audit['invalid_citations']}")
    print(f"  • Unused Bibliography References:  {audit['unused_references']}")
    if audit["is_clean"]:
        print("  • Citation Integrity Status:        [PASSED] 100% Valid Grounding")
    else:
        print(f"  • Citation Integrity Status:        [WARNING] {len(audit['invalid_citations'])} unreferenced citations")

    # Document Export
    print("\n" + "=" * 80)
    print("  DOCUMENT EXPORT & PERSISTENCE")
    print("=" * 80)

    # 1. Save Markdown
    md_path = save_markdown_report(topic, final_report, references, output_dir=args.output_dir)
    print(f"  [✓] Markdown Report: {md_path}")

    # 2. Save PDF
    pdf_path = None
    try:
        pdf_path = export_report_to_pdf(topic, final_report, references, output_dir=args.output_dir)
        print(f"  [✓] Academic PDF:    {pdf_path}")
    except Exception as pdf_err:
        print(f"  [!] PDF export skipped or failed: {pdf_err}")
        print("      Ensure 'fpdf2' is installed: pip install fpdf2")

    # Final Execution Summary
    word_count = len(final_report.split())
    print("\n" + "=" * 80)
    print(f"  RESEARCH RUN COMPLETE ({elapsed_time:.2f}s)")
    print(f"  Word Count: {word_count:,} words | Verified Facts: {len(verified_facts)} | References: {len(references)}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_cli()
