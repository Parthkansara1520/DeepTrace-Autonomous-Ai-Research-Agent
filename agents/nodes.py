"""
Agent Execution Nodes (100% Local / Zero API Keys)
==================================================
Implements Planner, Researcher, Critic, and Writer graph nodes using
local ChatOllama (gemma3:4b default) and DuckDuckGo Search.
Includes resilient structured-output extraction with automated regex/JSON fallback
to handle local model output quirks without failing.
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel

# Defensive imports for LangChain & Ollama
try:
    from langchain_core.messages import HumanMessage, SystemMessage
except ImportError:
    HumanMessage = None  # type: ignore
    SystemMessage = None  # type: ignore

try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None  # type: ignore

from agents.prompts import (
    CRITIC_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    WRITER_SYSTEM_PROMPT,
    format_critic_user_prompt,
    format_planner_user_prompt,
    format_writer_user_prompt,
)
from agents.schemas import FactCheckResult, ResearchPlan, VerifiedClaim
from config import settings
from state import ResearchState
from tools.search_tool import execute_search, normalize_url

# Configure module logger
logger = logging.getLogger("agents.nodes")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [AgentNodes] %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def get_llm(model_name: Optional[str] = None, temperature: float = 0.2):
    """Instantiates and returns the ChatOllama client connected to the local server.

    Args:
        model_name: Optional model override (defaults to settings.ollama_model, e.g. 'gemma3:4b').
        temperature: Sampling temperature.

    Returns:
        ChatOllama instance.
    """
    if ChatOllama is None:
        raise ImportError(
            "Package 'langchain-ollama' is required. Install via: pip install langchain-ollama"
        )

    target_model = model_name or os.getenv("OLLAMA_MODEL", settings.ollama_model)
    base_url = os.getenv("OLLAMA_BASE_URL", settings.ollama_base_url)

    logger.debug(f"Initializing ChatOllama [model='{target_model}', base_url='{base_url}']")
    return ChatOllama(
        model=target_model,
        base_url=base_url,
        temperature=temperature,
    )


def invoke_structured(
    llm,
    schema_cls: Type[BaseModel],
    system_prompt: str,
    user_prompt: str,
) -> BaseModel:
    """Resilient structured-output caller tailored for local models (e.g. gemma3:4b).

    1. First tries native `llm.with_structured_output(schema_cls)`.
    2. If that fails or produces malformed JSON, falls back to raw invocation +
       regex JSON extraction (`{.*}`) + `schema_cls.model_validate_json()`.
    3. Retries once with strict corrective instruction if needed.
    4. Guarantees pipeline survival by returning a safe default if all parsing fails.
    """
    # 1. Primary: native with_structured_output
    try:
        structured_llm = llm.with_structured_output(schema_cls)
        if SystemMessage is not None and HumanMessage is not None:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        else:
            messages = f"{system_prompt}\n\nUser: {user_prompt}"

        result = structured_llm.invoke(messages)
        if isinstance(result, schema_cls):
            return result
        if isinstance(result, dict):
            return schema_cls.model_validate(result)
    except Exception as primary_err:
        logger.warning(
            f"with_structured_output failed ({type(primary_err).__name__}: {primary_err}). "
            "Engaging resilient raw JSON fallback..."
        )

    # 2. Resilient fallback: Raw invocation with JSON schema injection
    schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)
    augmented_system = (
        f"{system_prompt}\n\n"
        "STRICT JSON OUTPUT MANDATE:\n"
        "You must respond with ONLY a valid, parseable JSON object matching the JSON Schema below.\n"
        "Do NOT include markdown backticks (```json), conversational greeting, or trailing explanations.\n\n"
        f"JSON Schema:\n{schema_json}"
    )

    current_prompt = user_prompt
    for attempt in range(2):
        try:
            logger.info(f"Structured fallback extraction attempt {attempt + 1}/2...")
            if SystemMessage is not None and HumanMessage is not None:
                messages = [
                    SystemMessage(content=augmented_system),
                    HumanMessage(content=current_prompt),
                ]
            else:
                messages = f"{augmented_system}\n\nUser: {current_prompt}"

            raw_response = llm.invoke(messages)
            text = str(raw_response.content).strip()

            # Clean markdown code blocks if present
            if text.startswith("```json"):
                text = text[7:]
            elif text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

            # Extract outermost { ... }
            match = re.search(r"(\{.*\})", text, re.DOTALL)
            candidate = match.group(1).strip() if match else text

            parsed = schema_cls.model_validate_json(candidate)
            logger.info("Resilient fallback successfully parsed structured response.")
            return parsed

        except Exception as attempt_err:
            logger.warning(f"Fallback attempt {attempt + 1} validation failed: {attempt_err}")
            current_prompt = (
                f"{user_prompt}\n\nCRITICAL ERROR: Your previous response was not valid JSON. "
                "Output ONLY a raw JSON object starting with { and ending with }."
            )

    # 3. Emergency default to ensure uninterrupted graph flow
    logger.error(f"All structured parsing attempts exhausted for {schema_cls.__name__}. Constructing safe fallback.")
    if schema_cls == ResearchPlan:
        return ResearchPlan(
            sub_questions=[f"Core principles and technological landscape of {user_prompt[:60]}"],
            search_queries=[user_prompt[:50], f"{user_prompt[:40]} technical architecture"],
        )
    elif schema_cls == FactCheckResult:
        return FactCheckResult(
            verified_facts=[],
            has_major_gaps=False,
            critique_feedback="Audit concluded via fallback mechanism.",
            follow_up_queries=[],
        )

    return schema_cls.model_construct()


# ==============================================================================
# NODE 1: PLANNER NODE
# ==============================================================================

def planner_node(state: ResearchState) -> Dict[str, Any]:
    """Deconstructs the research topic into sub-questions and search queries using Ollama."""
    topic = state.get("topic", "").strip()
    if not topic:
        raise ValueError("Cannot plan research: 'topic' is missing from state.")

    critique_feedback = state.get("critique_feedback", "")
    revision_count = state.get("revision_count", 0)

    logger.info(f"Planner node executing for topic: '{topic}' (Cycle: {revision_count})")

    llm = get_llm(temperature=0.2)
    plan: ResearchPlan = invoke_structured(
        llm=llm,
        schema_cls=ResearchPlan,
        system_prompt=PLANNER_SYSTEM_PROMPT,
        user_prompt=format_planner_user_prompt(
            topic=topic,
            critique_feedback=critique_feedback,
            revision_count=revision_count,
        ),
    )

    logger.info(
        f"Planner formulated {len(plan.sub_questions)} sub-questions and "
        f"{len(plan.search_queries)} search queries."
    )

    return {
        "sub_questions": plan.sub_questions,
        "search_queries": plan.search_queries,
        "revision_count": revision_count,
        "raw_sources": state.get("raw_sources", []),
    }


# ==============================================================================
# NODE 2: RESEARCHER NODE
# ==============================================================================

def researcher_node(state: ResearchState) -> Dict[str, Any]:
    """Executes DuckDuckGo search across queries and merges new unique sources."""
    queries = state.get("search_queries", [])
    existing_sources = state.get("raw_sources", [])

    logger.info(
        f"Researcher node searching across {len(queries)} queries "
        f"(Existing sources: {len(existing_sources)})..."
    )

    # 1. Execute multi-query search with BeautifulSoup deep scraping
    new_results = execute_search(
        queries,
        max_results_per_query=settings.max_results_per_query,
        enrich_content=True,
    )

    # 2. Deduplicate against existing sources using normalized URLs
    seen_urls = {normalize_url(s["url"]) for s in existing_sources if s.get("url")}
    unique_new_sources: List[Dict[str, Any]] = []

    for item in new_results:
        norm_url = normalize_url(item["url"])
        if norm_url not in seen_urls:
            seen_urls.add(norm_url)
            unique_new_sources.append(item)

    # 3. Merge existing and new sources with clean sequential IDs (1, 2, 3...)
    merged_sources: List[Dict[str, Any]] = list(existing_sources) + unique_new_sources
    for idx, source in enumerate(merged_sources, start=1):
        source["id"] = idx

    logger.info(
        f"Researcher node finished. Added {len(unique_new_sources)} new sources "
        f"(Total: {len(merged_sources)})."
    )

    return {"raw_sources": merged_sources}


# ==============================================================================
# NODE 3: CRITIC NODE
# ==============================================================================

def critic_node(state: ResearchState) -> Dict[str, Any]:
    """Audits raw sources against sub-questions, verifies facts, and gates reflection loops."""
    topic = state.get("topic", "")
    sub_questions = state.get("sub_questions", [])
    raw_sources = state.get("raw_sources", [])
    current_revision = state.get("revision_count", 0)

    logger.info(
        f"Critic node auditing {len(raw_sources)} sources against "
        f"{len(sub_questions)} sub-questions (Revision count: {current_revision}/{settings.max_revisions})."
    )

    llm = get_llm(temperature=0.1)
    audit: FactCheckResult = invoke_structured(
        llm=llm,
        schema_cls=FactCheckResult,
        system_prompt=CRITIC_SYSTEM_PROMPT,
        user_prompt=format_critic_user_prompt(
            topic=topic,
            sub_questions=sub_questions,
            raw_sources=raw_sources,
        ),
    )

    # Convert VerifiedClaim Pydantic models to state dicts
    verified_facts = [claim.to_state_fact() for claim in audit.verified_facts]

    # Evaluate loop condition capped by settings.max_revisions (default: 1)
    has_gaps = audit.has_major_gaps
    should_loop = has_gaps and (current_revision < settings.max_revisions)

    new_revision_count = current_revision
    new_search_queries = state.get("search_queries", [])

    if should_loop:
        new_revision_count = current_revision + 1
        if audit.follow_up_queries:
            new_search_queries = audit.follow_up_queries
        logger.warning(
            f"Critic identified major research gaps. Triggering revision loop "
            f"{new_revision_count}/{settings.max_revisions} with {len(new_search_queries)} follow-up queries."
        )
    else:
        if has_gaps and current_revision >= settings.max_revisions:
            logger.info("Major gaps noted, but max revision ceiling reached. Proceeding to Writer.")
        else:
            logger.info("Critic verified research coverage. Proceeding to Writer synthesis.")

    return {
        "verified_facts": verified_facts,
        "critique_feedback": audit.critique_feedback,
        "critique_has_major_gaps": should_loop,
        "revision_count": new_revision_count,
        "search_queries": new_search_queries,
    }


# ==============================================================================
# NODE 4: WRITER NODE
# ==============================================================================

def writer_node(state: ResearchState) -> Dict[str, Any]:
    """Synthesizes verified facts, research questions, and references into a Markdown paper."""
    topic = state.get("topic", "")
    sub_questions = state.get("sub_questions", [])
    verified_facts = state.get("verified_facts", [])
    raw_sources = state.get("raw_sources", [])
    critique_feedback = state.get("critique_feedback", "")

    logger.info(
        f"Writer node synthesizing report for '{topic}' using "
        f"{len(verified_facts)} verified facts and {len(raw_sources)} references..."
    )

    # Build clean bibliography matching [1], [2] source IDs
    references = [
        {
            "id": s["id"],
            "title": s.get("title", "Untitled Source"),
            "url": s.get("url", ""),
            "source_domain": s.get("source_domain", "web"),
        }
        for s in raw_sources
    ]

    llm = get_llm(temperature=0.3)

    if SystemMessage is not None and HumanMessage is not None:
        messages = [
            SystemMessage(content=WRITER_SYSTEM_PROMPT),
            HumanMessage(
                content=format_writer_user_prompt(
                    topic=topic,
                    sub_questions=sub_questions,
                    verified_facts=verified_facts,
                    references=references,
                    critique_feedback=critique_feedback,
                )
            ),
        ]
    else:
        messages = (
            f"{WRITER_SYSTEM_PROMPT}\n\n"
            f"{format_writer_user_prompt(topic, sub_questions, verified_facts, references, critique_feedback)}"
        )

    response = llm.invoke(messages)
    report_content = str(response.content).strip()

    logger.info(f"Writer node completed. Generated report length: {len(report_content):,} characters.")

    return {
        "final_report": report_content,
        "references": references,
    }
