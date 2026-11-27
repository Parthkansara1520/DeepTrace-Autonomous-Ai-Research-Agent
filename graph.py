"""
LangGraph Workflow Orchestration
================================
Assembles the cyclic multi-agent research workflow graph.

Workflow Topology:
  START -> [Planner] -> [Researcher] -> [Critic]
                             ^             |
                             |-- (Loop) ---|  (if gaps exist & revision_count < 2)
                                           |
                                           v  (approved or ceiling reached)
                                       [Writer] -> END
"""

from datetime import datetime
import os
import sys
import time
from typing import Any, Dict

# Defensive import for LangGraph
try:
    from langgraph.graph import END, START, StateGraph
except ImportError:
    StateGraph = None  # type: ignore
    START = "__start__"
    END = "__end__"

from agents.nodes import critic_node, planner_node, researcher_node, writer_node
from config import settings
from state import ResearchState, create_initial_state


def should_continue_research(state: ResearchState) -> str:
    """Conditional router evaluating critic findings.

    Returns:
        'researcher' to trigger a follow-up web research iteration,
        or 'writer' to proceed to final report synthesis.
    """
    has_major_gaps = state.get("critique_has_major_gaps", False)
    revision_count = state.get("revision_count", 0)

    if has_major_gaps and revision_count < settings.max_revisions:
        return "researcher"
    return "writer"


def build_research_graph():
    """Constructs and compiles the cyclic multi-agent StateGraph workflow.

    Returns:
        A compiled LangGraph Pregel executable ready for invocation or streaming.
    """
    if StateGraph is None:
        raise ImportError(
            "The 'langgraph' package is required. Install via: pip install langgraph"
        )

    workflow = StateGraph(ResearchState)

    # 1. Register agent nodes
    workflow.add_node("planner", planner_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("writer", writer_node)

    # 2. Register linear transitions
    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "researcher")
    workflow.add_edge("researcher", "critic")

    # 3. Register conditional loop edge from critic
    workflow.add_conditional_edges(
        "critic",
        should_continue_research,
        {
            "researcher": "researcher",
            "writer": "writer",
        },
    )

    # 4. Conclude after report generation
    workflow.add_edge("writer", END)

    return workflow.compile()


# ==============================================================================
# CLI EXECUTION HARNESS
# ==============================================================================

if __name__ == "__main__":
    # Ensure outputs directory exists
    os.makedirs("outputs", exist_ok=True)

    default_topic = (
        "Advancements in Small Language Models (SLMs) and On-Device Edge AI in 2025-2026"
    )
    topic = sys.argv[1] if len(sys.argv) > 1 else default_topic

    print("=" * 80)
    print(" DEEPTRACE: AUTONOMOUS AI RESEARCH AGENT - LANGGRAPH WORKFLOW")
    print(f" Research Topic: {topic}")
    print("=" * 80)

    try:
        app = build_research_graph()
    except Exception as exc:
        print(f"\n[!] Failed to compile research graph: {exc}")
        print("    Ensure your virtual environment is active and dependencies are installed:")
        print("    pip install -r requirements.txt")
        sys.exit(1)

    initial_state = create_initial_state(topic)
    start_time = time.time()
    final_state = {}

    print("\n[*] Initializing research graph execution stream...\n")

    try:
        for output in app.stream(initial_state):
            for node_name, state_update in output.items():
                timestamp = datetime.now().strftime("%H:%M:%S")
                print(f"\n[{timestamp}] >>> NODE COMPLETED: [{node_name.upper()}]")

                if node_name == "planner":
                    sub_q = state_update.get("sub_questions", [])
                    queries = state_update.get("search_queries", [])
                    print(f"    Sub-questions formulated ({len(sub_q)}):")
                    for q in sub_q:
                        print(f"      • {q}")
                    print(f"    Generated search queries ({len(queries)}):")
                    for query in queries:
                        print(f"      🔍 \"{query}\"")

                elif node_name == "researcher":
                    sources = state_update.get("raw_sources", [])
                    print(f"    Total accumulated sources in state: {len(sources)}")
                    for s in sources[-3:]:
                        print(f"      [{s['id']}] {s['title'][:60]}... ({s['source_domain']})")

                elif node_name == "critic":
                    facts = state_update.get("verified_facts", [])
                    gaps = state_update.get("critique_has_major_gaps", False)
                    rev = state_update.get("revision_count", 0)
                    print(f"    Verified claims extracted: {len(facts)}")
                    print(f"    Major gaps detected: {gaps} (Revision cycle: {rev}/2)")
                    if gaps:
                        print(f"    Feedback: {state_update.get('critique_feedback', '')[:120]}...")

                elif node_name == "writer":
                    report = state_update.get("final_report", "")
                    refs = state_update.get("references", [])
                    print(f"    Final report generated: {len(report)} characters, {len(refs)} references.")

                # Keep track of updated state
                final_state.update(state_update)

        elapsed = time.time() - start_time
        print("\n" + "=" * 80)
        print(f"[✓] WORKFLOW COMPLETED IN {elapsed:.2f} SECONDS")
        print("=" * 80)

        # Save final report to disk
        report_content = final_state.get("final_report", "")
        if report_content:
            safe_filename = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in topic[:40])
            report_path = os.path.join("outputs", f"report_{safe_filename}.md")
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report_content)
            print(f"\n[+] Full research report saved successfully to: {report_path}")

    except KeyboardInterrupt:
        print("\n[!] Execution interrupted by user.")
    except Exception as run_err:
        print(f"\n[!] Execution error: {run_err}")
        import traceback
        traceback.print_exc()
