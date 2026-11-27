"""
DeepTrace: AI Autonomous Research Agent - Streamlit Frontend
============================================================
100% Local, Zero-API-Key multi-agent dashboard powered by LangGraph,
Ollama (gemma3:4b default), DuckDuckGo Search, and deterministic citation verification.
"""

from datetime import datetime
import logging
import os
import re
import sys
import time
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
import requests
import streamlit as st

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

# Configure logger
logger = logging.getLogger("app")


# ==============================================================================
# HELPER: OLLAMA LOCAL HEALTH CHECK
# ==============================================================================

def check_ollama_health(base_url: str = "http://localhost:11434") -> Tuple[bool, List[str]]:
    """Queries local Ollama server tags endpoint to verify connectivity and installed models.

    Args:
        base_url: Ollama server endpoint (e.g. 'http://localhost:11434').

    Returns:
        Tuple of (is_connected: bool, installed_model_names: List[str]).
    """
    try:
        url = f"{base_url.rstrip('/')}/api/tags"
        resp = requests.get(url, timeout=2)
        if resp.status_code == 200:
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            return True, models
    except Exception:
        pass
    return False, []


# ==============================================================================
# PAGE CONFIGURATION & STYLING
# ==============================================================================

st.set_page_config(
    page_title="DeepTrace - Local Autonomous AI Research Agent",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom clean, modern CSS
st.markdown(
    """
    <style>
    .main .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }
    .metric-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        text-align: center;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #1e293b;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .fact-card {
        background-color: #ffffff;
        border-left: 4px solid #3b82f6;
        border-top: 1px solid #f1f5f9;
        border-right: 1px solid #f1f5f9;
        border-bottom: 1px solid #f1f5f9;
        border-radius: 6px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.8rem;
    }
    .badge-source {
        background-color: #eff6ff;
        color: #1d4ed8;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 4px;
        border: 1px solid #bfdbfe;
    }
    .badge-local {
        background-color: #ecfdf5;
        color: #047857;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 6px;
        border: 1px solid #a7f3d0;
        display: inline-block;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# SIDEBAR: OLLAMA HEALTH & RUNTIME CONFIGURATION
# ==============================================================================

with st.sidebar:
    st.title("⚙️ Local System Control")
    st.markdown("100% Private, Zero API Keys required.")

    st.markdown("---")
    st.subheader("🖥️ Ollama Local Server")

    base_url_input = st.text_input(
        "Ollama Server URL:",
        value=settings.ollama_base_url,
        help="Default: http://localhost:11434",
    )
    os.environ["OLLAMA_BASE_URL"] = base_url_input.strip()

    # Health check
    is_online, installed_models = check_ollama_health(base_url_input)

    if is_online:
        st.success(f"🟢 Server Connected (`{base_url_input}`)", icon="✅")
        # Check target model availability
        has_gemma = any("gemma3:4b" in m.lower() for m in installed_models)
        if has_gemma:
            st.success("🟢 Model `gemma3:4b`: Ready", icon="✅")
        else:
            st.warning("🟡 `gemma3:4b` not detected in Ollama tags.", icon="⚠️")
            st.caption("Pull it in terminal: `ollama pull gemma3:4b`")
    else:
        st.error("🔴 Ollama Server Offline", icon="❌")
        st.caption("Start Ollama in your terminal: `ollama serve`")

    st.markdown("---")
    st.subheader("🧠 Local LLM Model")

    # Model selector
    default_model = settings.ollama_model
    if is_online and installed_models:
        model_index = installed_models.index(default_model) if default_model in installed_models else 0
        selected_model = st.selectbox(
            "Select Installed Ollama Model:",
            options=installed_models,
            index=model_index,
            help="Choose from models installed in your local Ollama instance.",
        )
    else:
        selected_model = st.text_input(
            "Ollama Model Name:",
            value=default_model,
            help="Default: gemma3:4b",
        )

    os.environ["OLLAMA_MODEL"] = selected_model
    settings.ollama_model = selected_model

    max_revisions = st.slider(
        "Max Critic Reflection Loops:",
        min_value=0,
        max_value=2,
        value=settings.max_revisions,
        help="Permissible search-critic revision cycles if factual gaps are found (default: 1).",
    )
    settings.max_revisions = max_revisions

    st.markdown("---")
    st.subheader("💡 Example Topics")
    example_topics = [
        "Advancements in Small Language Models (SLMs) and On-Device Edge AI in 2025-2026",
        "Quantum Error Correction: Surface Codes vs LDPC Codes in Fault-Tolerant QC",
        "DeepSeek-R1 Architecture: Pure Reinforcement Learning vs SFT Cold Start Analysis",
        "Solid-State Battery Breakthroughs: Electrolyte Stability and Commercial Feasibility",
    ]

    for ex in example_topics:
        if st.button(f"📌 {ex[:34]}...", key=f"ex_{hash(ex)}", use_container_width=True):
            st.session_state["topic_query"] = ex
            st.rerun()


# ==============================================================================
# MAIN WORKSPACE
# ==============================================================================

st.markdown('<span class="badge-local">🔒 100% Local & Private | Zero API Keys | Ollama + DuckDuckGo Search</span>', unsafe_allow_html=True)
st.title("🔎 DeepTrace: Local Autonomous AI Research Agent")
st.markdown(
    "Conduct exhaustive, cyclic technical investigations locally. Deconstructs topics, searches and "
    "deep-scrapes via **DuckDuckGo + BeautifulSoup**, audits facts via **Ollama (`gemma3:4b`)**, "
    "and synthesizes fully verified academic reports with **deterministic citation audits**."
)

st.markdown("<br>", unsafe_allow_html=True)

# User Query Input
default_topic = st.session_state.get(
    "topic_query",
    "Advancements in Small Language Models (SLMs) and On-Device Edge AI in 2025-2026",
)

topic_input = st.text_area(
    "Enter Research Topic or Technical Inquiry:",
    value=default_topic,
    height=80,
    placeholder="e.g. Architectural trade-offs in modern Mixture-of-Experts (MoE) models...",
)

col_run, col_clear = st.columns([4, 1])
with col_run:
    start_clicked = st.button("🚀 Start Local Research", type="primary", use_container_width=True)
with col_clear:
    if st.button("🧹 Clear Results", use_container_width=True):
        for k in ["research_done", "final_state", "trace_log"]:
            st.session_state.pop(k, None)
        st.rerun()


# ==============================================================================
# LIVE STREAMING EXECUTION TRACE
# ==============================================================================

if start_clicked:
    if not topic_input.strip():
        st.error("Please enter a research topic to proceed.")
        st.stop()

    # Progress Status Container
    with st.status("🤖 Multi-Agent Workflow Running (100% Local)...", expanded=True) as status_box:
        try:
            status_box.write("⚙️ Compiling LangGraph local workflow...")
            graph_app = build_research_graph()

            initial_state = create_initial_state(topic_input.strip())
            trace_events: List[Dict[str, Any]] = []
            accumulated_state: Dict[str, Any] = {}

            status_box.update(label=f"🚀 Local Research in Progress using {selected_model}...", state="running")

            # Stream graph execution
            for step_output in graph_app.stream(initial_state):
                for node_name, node_update in step_output.items():
                    accumulated_state.update(node_update)
                    now_str = datetime.now().strftime("%H:%M:%S")

                    if node_name == "planner":
                        sub_q = node_update.get("sub_questions", [])
                        queries = node_update.get("search_queries", [])
                        status_box.write(f"[{now_str}] 🎯 **Planner Node Completed**")
                        status_box.write(f"• Generated **{len(sub_q)}** sub-questions and **{len(queries)}** DuckDuckGo queries")
                        trace_events.append({
                            "node": "Planner",
                            "time": now_str,
                            "summary": f"{len(sub_q)} sub-questions, {len(queries)} queries generated",
                            "details": {"sub_questions": sub_q, "queries": queries},
                        })

                    elif node_name == "researcher":
                        sources = node_update.get("raw_sources", [])
                        domains = list({s.get("source_domain", "") for s in sources if s.get("source_domain")})
                        status_box.write(f"[{now_str}] 🌐 **Researcher Node Completed**")
                        status_box.write(
                            f"• Accumulated **{len(sources)}** unique sources across domains: `{', '.join(domains[:5])}`"
                        )
                        trace_events.append({
                            "node": "Researcher",
                            "time": now_str,
                            "summary": f"{len(sources)} unique sources harvested",
                            "details": {"sources_count": len(sources), "domains": domains},
                        })

                    elif node_name == "critic":
                        facts = node_update.get("verified_facts", [])
                        has_gaps = node_update.get("critique_has_major_gaps", False)
                        rev_count = node_update.get("revision_count", 0)

                        status_box.write(f"[{now_str}] ⚖️ **Critic Node Completed**")
                        status_box.write(f"• Verified **{len(facts)}** factual claims against raw sources")

                        if has_gaps:
                            status_box.warning(
                                f"⚠️ Evidentiary gaps found. Triggering reflection loop {rev_count}/{settings.max_revisions}..."
                            )
                        else:
                            status_box.write("• Evidence passed audit. Proceeding to Writer synthesis.")

                        trace_events.append({
                            "node": "Critic",
                            "time": now_str,
                            "summary": f"{len(facts)} claims verified (Loop triggered: {has_gaps})",
                            "details": {
                                "facts_count": len(facts),
                                "has_gaps": has_gaps,
                                "feedback": node_update.get("critique_feedback", ""),
                            },
                        })

                    elif node_name == "writer":
                        report = node_update.get("final_report", "")
                        refs = node_update.get("references", [])
                        status_box.write(f"[{now_str}] ✍️ **Writer Node Completed**")
                        status_box.write(
                            f"• Synthesis complete ({len(report):,} characters, {len(refs)} citations)"
                        )
                        trace_events.append({
                            "node": "Writer",
                            "time": now_str,
                            "summary": f"Report drafted ({len(report)} chars, {len(refs)} references)",
                            "details": {},
                        })

            # Post-run export and deterministic citation verification
            status_box.write("🛡️ Performing deterministic citation audit and document export...")
            final_report = accumulated_state.get("final_report", "")
            references = accumulated_state.get("references", [])

            citation_audit = verify_citations(final_report, references)
            md_path = save_markdown_report(topic_input, final_report, references, output_dir="outputs")

            pdf_path = None
            try:
                pdf_path = export_report_to_pdf(topic_input, final_report, references, output_dir="outputs")
            except Exception as pdf_err:
                logger.warning(f"PDF generation skipped or failed: {pdf_err}")

            # Store in session state for UI persistence
            st.session_state["research_done"] = True
            st.session_state["final_state"] = accumulated_state
            st.session_state["citation_audit"] = citation_audit
            st.session_state["md_path"] = md_path
            st.session_state["pdf_path"] = pdf_path
            st.session_state["trace_log"] = trace_events

            status_box.update(label="✅ Local Research Completed Successfully!", state="complete", expanded=False)
            st.rerun()

        except Exception as run_err:
            status_box.update(label="❌ Execution Failed", state="error", expanded=True)
            st.error(f"Error during graph execution: {run_err}")
            logger.exception("Graph execution failure")


# ==============================================================================
# REPORT VIEWER, FACT-CHECK INSPECTOR & DOWNLOADS
# ==============================================================================

if st.session_state.get("research_done"):
    final_state = st.session_state.get("final_state", {})
    citation_audit = st.session_state.get("citation_audit", {})
    md_path = st.session_state.get("md_path")
    pdf_path = st.session_state.get("pdf_path")
    trace_log = st.session_state.get("trace_log", [])

    final_report = final_state.get("final_report", "")
    verified_facts = final_state.get("verified_facts", [])
    raw_sources = final_state.get("raw_sources", [])
    references = final_state.get("references", [])

    st.markdown("---")

    # Metrics Summary Row
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.markdown(
            f"""<div class="metric-box">
                <div class="metric-value">{len(raw_sources)}</div>
                <div class="metric-label">Sources Gathered</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with m_col2:
        st.markdown(
            f"""<div class="metric-box">
                <div class="metric-value">{len(verified_facts)}</div>
                <div class="metric-label">Verified Facts</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with m_col3:
        status_label = "100% Grounded" if citation_audit.get("is_clean") else "Audit Warnings"
        status_color = "#047857" if citation_audit.get("is_clean") else "#b45309"
        st.markdown(
            f"""<div class="metric-box">
                <div class="metric-value" style="color: {status_color}; font-size: 1.25rem;">{status_label}</div>
                <div class="metric-label">Citation Integrity</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with m_col4:
        word_count = len(final_report.split())
        st.markdown(
            f"""<div class="metric-box">
                <div class="metric-value">{word_count:,}</div>
                <div class="metric-label">Report Words</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Document Export Action Bar
    btn_col1, btn_col2, _ = st.columns([1.5, 1.5, 3])
    with btn_col1:
        if md_path and os.path.exists(md_path):
            with open(md_path, "r", encoding="utf-8") as f:
                md_bytes = f.read().encode("utf-8")
            st.download_button(
                label="📥 Download Markdown (.md)",
                data=md_bytes,
                file_name=os.path.basename(md_path),
                mime="text/markdown",
                use_container_width=True,
            )
    with btn_col2:
        if pdf_path and os.path.exists(pdf_path):
            with open(pdf_path, "rb") as f:
                pdf_bytes = f.read()
            st.download_button(
                label="📄 Download PDF (.pdf)",
                data=pdf_bytes,
                file_name=os.path.basename(pdf_path),
                mime="application/pdf",
                use_container_width=True,
            )
        else:
            st.caption("PDF generation available via `fpdf2`.")

    st.markdown("<br>", unsafe_allow_html=True)

    # Inspection Tabs
    tab_report, tab_facts, tab_citations, tab_trace = st.tabs([
        "📄 Research Report",
        "🔍 Fact-Check & Sources",
        "🛡️ Citation Audit",
        "⏱️ Execution Trace",
    ])

    # 1. REPORT
    with tab_report:
        st.markdown("### Published Research Document")
        st.markdown(final_report)

    # 2. FACTS & SOURCES
    with tab_facts:
        st.subheader("Verified Claims Catalog")
        st.caption("Extracted assertions grounded in web sources by local model critique.")

        if verified_facts:
            for idx, fact in enumerate(verified_facts, start=1):
                claim_text = fact.get("claim", "")
                src_id = fact.get("source_id", "N/A")
                conf = fact.get("confidence_score", 1.0)
                conflict = fact.get("conflict_note")
                conf_percent = int(conf * 100)

                st.markdown(
                    f"""<div class="fact-card">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                            <span class="badge-source">Source [{src_id}]</span>
                            <span style="font-size: 0.8rem; color: #64748b; font-weight: 600;">Confidence: {conf_percent}%</span>
                        </div>
                        <div style="font-size: 0.95rem; color: #1e293b; line-height: 1.45;">{claim_text}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
                if conflict:
                    st.warning(f"⚠️ **Conflict/Caveat:** {conflict}")
        else:
            st.info("No discrete verified claims extracted.")

        st.markdown("---")
        st.subheader("Consulted Sources")

        if raw_sources:
            for s in raw_sources:
                sid = s.get("id")
                title = s.get("title", "Untitled")
                domain = s.get("source_domain", "Web")
                url = s.get("url", "#")
                content = s.get("content", "")

                with st.expander(f"[{sid}] {title} — {domain}"):
                    st.markdown(f"**URL:** [{url}]({url})")
                    st.markdown(f"**Domain:** `{domain}`")
                    st.markdown("**Excerpt:**")
                    st.text(content[:600] + ("..." if len(content) > 600 else ""))
        else:
            st.info("No raw sources available.")

    # 3. CITATION AUDIT
    with tab_citations:
        st.subheader("Deterministic Citation Verification")
        st.caption("Cross-examines all numeric citations [N] mathematically against bibliography.")

        is_clean = citation_audit.get("is_clean", True)
        cited_ids = citation_audit.get("cited_ids", [])
        invalid_ids = citation_audit.get("invalid_citations", [])
        unused_ids = citation_audit.get("unused_references", [])

        if is_clean:
            st.success("✅ **Citation Integrity Verified**: All cited IDs correspond to validated sources in the bibliography.")
        else:
            st.error(f"⚠️ **Citation Discrepancies Flagged**: {len(invalid_ids)} cited IDs lack supporting references.")

        audit_col1, audit_col2, audit_col3 = st.columns(3)
        with audit_col1:
            st.metric("Total Cited IDs in Text", len(cited_ids), help=str(cited_ids))
        with audit_col2:
            st.metric("Invalid (Hallucinated) Citations", len(invalid_ids), help=str(invalid_ids))
        with audit_col3:
            st.metric("Unused Bibliography References", len(unused_ids), help=str(unused_ids))

        if invalid_ids:
            st.markdown("#### 🚨 Invalid Citations Detected:")
            st.write(f"The report text cited `{invalid_ids}`, which do not exist in the reference catalog.")

        if unused_ids:
            st.markdown("#### ℹ️ References Harvested but not Explicitly Cited:")
            st.write(f"Source IDs `{unused_ids}` were gathered but not referenced in the final body.")

    # 4. EXECUTION TRACE
    with tab_trace:
        st.subheader("Multi-Agent Reasoning Timeline")
        st.caption("Chronological execution trace recorded across Planner, Researcher, Critic, and Writer.")

        if trace_log:
            for event in trace_log:
                node = event.get("node")
                t_str = event.get("time")
                summary = event.get("summary")
                details = event.get("details", {})

                with st.expander(f"[{t_str}] Node: {node} — {summary}"):
                    if "sub_questions" in details:
                        st.markdown("**Decomposed Sub-questions:**")
                        for q in details["sub_questions"]:
                            st.markdown(f"- {q}")
                    if "queries" in details:
                        st.markdown("**DuckDuckGo Search Queries:**")
                        for query in details["queries"]:
                            st.code(query, language="text")
                    if "feedback" in details and details["feedback"]:
                        st.markdown("**Critic Feedback:**")
                        st.info(details["feedback"])
        else:
            st.info("No trace events recorded for this session.")
