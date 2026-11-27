"""
Agent Nodes Package
===================
Houses agent schemas, prompts, and node implementations:
- schemas: Pydantic v2 structured output contracts (ResearchPlan, VerifiedClaim, FactCheckResult).
- prompts: System prompts and prompt formatting helpers for Planner, Researcher, Critic, and Writer.
- nodes: Graph execution nodes (planner_node, researcher_node, critic_node, writer_node).
"""

from agents.schemas import ResearchPlan, VerifiedClaim, FactCheckResult
from agents.prompts import (
    PLANNER_SYSTEM_PROMPT,
    RESEARCHER_SYSTEM_PROMPT,
    CRITIC_SYSTEM_PROMPT,
    WRITER_SYSTEM_PROMPT,
    format_planner_user_prompt,
    format_researcher_user_prompt,
    format_critic_user_prompt,
    format_writer_user_prompt,
)
from agents.nodes import (
    get_llm,
    planner_node,
    researcher_node,
    critic_node,
    writer_node,
)

__all__ = [
    "ResearchPlan",
    "VerifiedClaim",
    "FactCheckResult",
    "PLANNER_SYSTEM_PROMPT",
    "RESEARCHER_SYSTEM_PROMPT",
    "CRITIC_SYSTEM_PROMPT",
    "WRITER_SYSTEM_PROMPT",
    "format_planner_user_prompt",
    "format_researcher_user_prompt",
    "format_critic_user_prompt",
    "format_writer_user_prompt",
    "get_llm",
    "planner_node",
    "researcher_node",
    "critic_node",
    "writer_node",
]
