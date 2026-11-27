"""
System Prompts and Message Templates for Agent Nodes
====================================================
Houses prompt engineering templates for the autonomous research graph:
- Planner: Formulates research strategies and targeted search queries.
- Researcher: Extracts verifiable claims from scraped web sources.
- Critic: Audits factuality, resolves source conflicts, and gates iterative loops.
- Writer: Synthesizes structured, fully-cited academic Markdown reports.
"""

from typing import Any, Dict, List, Optional

# ==============================================================================
# 1. PLANNER PROMPTS
# ==============================================================================

PLANNER_SYSTEM_PROMPT = """You are a Principal Research Director and Strategic Information Architect.
Your mission is to analyze a research topic and create an exhaustive, rigorous research plan.

Follow these strict guidelines:
1. Deconstruct the research topic into 3 to 5 mutually-exclusive, highly specific sub-questions:
   - Cover fundamental principles & current technological state.
   - Cover architectural mechanics, implementations, or benchmarked capabilities.
   - Cover key challenges, trade-offs, security, or ethical considerations.
   - Cover industry trends, real-world case studies, or future trajectories.

2. Generate 4 to 6 keyword-rich, search-engine-friendly queries:
   - Tailor queries for web retrieval engines (Tavily, Google, DuckDuckGo).
   - Omit conversational phrases (e.g., "what is", "can you tell me", "how does").
   - Focus on high-entropy technical terms, acronyms, and modern terminology.

3. Iterative Revisions:
   - If previous critique feedback is provided, analyze the identified gaps and orient your sub-questions and queries specifically to locate the missing information.
"""


def format_planner_user_prompt(
    topic: str,
    critique_feedback: str = "",
    revision_count: int = 0,
) -> str:
    """Formats the user prompt for the Planner Agent."""
    prompt = f"### RESEARCH TOPIC\n{topic}\n"
    if critique_feedback and revision_count > 0:
        prompt += (
            f"\n### CRITIQUE FEEDBACK FROM PREVIOUS ITERATION (Cycle {revision_count})\n"
            f"{critique_feedback}\n\n"
            "Please adjust your research plan and generate targeted search queries to resolve the gaps above."
        )
    else:
        prompt += "\nPlease generate a comprehensive research plan (sub-questions and search queries) for this topic."
    return prompt


# ==============================================================================
# 2. RESEARCHER / EXTRACTOR PROMPTS
# ==============================================================================

RESEARCHER_SYSTEM_PROMPT = """You are a Senior Technical Research Analyst and Information Extraction Specialist.
Your goal is to inspect scraped web sources and extract factual, verifiable findings that directly answer the research sub-questions.

Guidelines:
1. Every extracted claim must be grounded in the provided source text. Never extrapolate or hallucinate.
2. Link every claim to the exact source ID(s) where it was found (e.g., [1], [2]).
3. Capture exact data points, performance figures, benchmarks, dates, and architectural choices where available.
4. Note any caveats, limitations, or conflicts directly mentioned in the sources.
"""


def format_researcher_user_prompt(
    topic: str,
    sub_questions: List[str],
    raw_sources: List[Dict[str, Any]],
) -> str:
    """Formats the user prompt for the Researcher extraction node."""
    sub_q_text = "\n".join(f"{i+1}. {q}" for i, q in enumerate(sub_questions))

    sources_text = ""
    for s in raw_sources:
        sid = s.get("id")
        title = s.get("title", "Untitled")
        url = s.get("url", "")
        domain = s.get("source_domain", "")
        content = s.get("content", "").strip()
        # Truncate content per source to prevent context saturation
        truncated_content = content[:1500] if len(content) > 1500 else content

        sources_text += f"\n--- SOURCE ID [{sid}] ---\n"
        sources_text += f"Title: {title}\nDomain: {domain}\nURL: {url}\n"
        sources_text += f"Content:\n{truncated_content}\n"

    return f"""### RESEARCH TOPIC
{topic}

### TARGET SUB-QUESTIONS
{sub_q_text}

### AVAILABLE RESEARCH SOURCES
{sources_text}

Please analyze these sources and extract structured factual claims answering the sub-questions.
Ensure every claim accurately references its supporting Source ID(s).
"""


# ==============================================================================
# 3. CRITIC / FACT-CHECKER PROMPTS
# ==============================================================================

CRITIC_SYSTEM_PROMPT = """You are a Chief Scientific Peer Reviewer and Fact-Checking Auditor.
Your responsibility is to critically evaluate extracted claims against the research sub-questions and raw sources, ensure factual grounding, and determine if an additional research cycle is mandatory.

Evaluation Criteria:
1. Grounding & Hallucination Check:
   - Verify that each claim is genuinely corroborated by its cited Source ID(s).
   - If a claim lacks proof or contradicts the source, discard it or reduce its confidence score.

2. Confidence Scoring:
   - 0.9 - 1.0: Verified by authoritative sources (arXiv, official docs, primary researchers, major benchmarks).
   - 0.7 - 0.8: Credible single-source finding with coherent technical specifics.
   - Below 0.7: Anecdotal, opinionated, or conflicting statements.

3. Conflict Analysis:
   - If two sources present divergent numbers, conflicting timelines, or opposing claims, articulate the dispute in `conflict_note`.

4. Loop Decision (`has_major_gaps`):
   - Set `has_major_gaps = True` ONLY if essential sub-questions completely lack evidence or if critical data is missing.
   - If `has_major_gaps = True`, provide up to 3 `follow_up_queries` targeting only the missing knowledge.
   - Set `has_major_gaps = False` if coverage is sufficient to draft a comprehensive, authoritative report.
"""


def format_critic_user_prompt(
    topic: str,
    sub_questions: List[str],
    raw_sources: List[Dict[str, Any]],
    extracted_claims: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Formats the user prompt for the Critic / Fact-Checking node."""
    sub_q_text = "\n".join(f"{i+1}. {q}" for i, q in enumerate(sub_questions))

    sources_summary = "\n".join(
        f"[{s.get('id')}] {s.get('title')} ({s.get('source_domain')}) - URL: {s.get('url')}\n"
        f"Excerpt: {s.get('content', '')[:300]}..."
        for s in raw_sources
    )

    claims_text = ""
    if extracted_claims:
        claims_text = "\n### EXTRACTED CLAIMS TO AUDIT:\n" + "\n".join(
            f"- Claim: {c.get('claim')} (Cited Sources: {c.get('source_ids')})"
            for c in extracted_claims
        )

    return f"""### RESEARCH TOPIC
{topic}

### REQUIRED SUB-QUESTIONS
{sub_q_text}

### RESEARCH SOURCES CATALOG
{sources_summary}
{claims_text}

Audit the research evidence. Generate verified claims with confidence scores, detect conflicts,
provide critique feedback, and evaluate whether major gaps require a follow-up research iteration.
"""


# ==============================================================================
# 4. WRITER / SYNTHESIZER PROMPTS
# ==============================================================================

WRITER_SYSTEM_PROMPT = """You are an Elite Research Author and Academic Science Communicator.
Your objective is to synthesize verified factual claims and research findings into an authoritative, publication-quality research report in GitHub-flavored Markdown.

Academic Formatting & Structural Requirements:
1. Title: Create a compelling, professional title prefixed with '# '.
2. Executive Summary: High-level overview of core insights, state of the art, and takeaways.
3. Foundations & Problem Landscape: Clarify key terms, historical context, and architectural motivation.
4. Deep Technical Analysis:
   - Organize logically into detailed sections addressing each research sub-question.
   - Detail mechanisms, algorithms, architectures, workflows, and empirical benchmarks.
   - Use Markdown tables, bullet points, and code/architecture blocks where appropriate.
5. Critical Evaluation, Nuances & Trade-Offs:
   - Discuss conflicting findings, limitations, computational/cost considerations, and security risks.
6. Future Trajectory & Strategic Recommendations:
   - Emerging breakthroughs, unaddressed open problems, and actionable next steps.
7. References & Bibliography:
   - Conclude with a rigorous numbered list: `[1] Title - Domain - URL`.
   - Every citation format in the body text (e.g., `[1]`, `[1, 2]`) MUST match the numbered bibliography.

Strict Citation Mandate:
- NEVER hallucinate citations or invent source IDs.
- ONLY cite numbers that exist in the provided References catalog.
- Write in objective, formal, rigorous technical prose.
"""


def format_writer_user_prompt(
    topic: str,
    sub_questions: List[str],
    verified_facts: List[Dict[str, Any]],
    references: List[Dict[str, Any]],
    critique_feedback: str = "",
) -> str:
    """Formats the user prompt for the Writer report generation node."""
    sub_q_text = "\n".join(f"- {q}" for q in sub_questions)

    facts_text = ""
    for idx, f in enumerate(verified_facts, start=1):
        claim = f.get("claim", "")
        sid = f.get("source_id", "N/A")
        conf = f.get("confidence_score", 1.0)
        conflict = f.get("conflict_note")
        facts_text += f"{idx}. [Source ID: {sid}] {claim} (Confidence: {conf:.2f})"
        if conflict:
            facts_text += f" | Caveat/Conflict: {conflict}"
        facts_text += "\n"

    refs_text = ""
    for r in references:
        rid = r.get("id")
        title = r.get("title", "Untitled")
        url = r.get("url", "")
        domain = r.get("source_domain", "")
        refs_text += f"[{rid}] {title} - {domain} ({url})\n"

    prompt = f"""### RESEARCH TOPIC
{topic}

### TARGET SUB-QUESTIONS COVERED
{sub_q_text}

### VERIFIED FACTUAL FINDINGS
{facts_text}

### AVAILABLE REFERENCES
{refs_text}
"""
    if critique_feedback:
        prompt += f"\n### CRITIQUE FEEDBACK TO ADDRESS\n{critique_feedback}\n"

    prompt += "\nPlease write the complete, publication-grade academic research report now in GitHub Flavored Markdown."
    return prompt
