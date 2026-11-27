"""
Structured Output Schemas for Multi-Agent Research System
=========================================================
Defines strict Pydantic v2 data models for agent outputs.
These schemas are utilized with LangChain's `.with_structured_output()` to guarantee
type-safe, validated JSON responses from Google Gemini or OpenAI LLMs.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class ResearchPlan(BaseModel):
    """Structured plan produced by the Planner Agent.

    Deconstructs the user's research topic into targeted sub-questions
    and high-entropy web search queries.
    """

    sub_questions: List[str] = Field(
        ...,
        min_length=1,
        description=(
            "3 to 5 precise, mutually-exclusive sub-questions covering different technical, "
            "architectural, ethical, and practical dimensions of the topic."
        ),
    )
    search_queries: List[str] = Field(
        ...,
        min_length=1,
        description=(
            "4 to 6 keyword-rich, search-engine-friendly queries tailored for information retrieval "
            "(avoiding conversational language, filler words, or punctuation)."
        ),
    )


class VerifiedClaim(BaseModel):
    """A discrete factual assertion extracted and validated against raw sources."""

    claim: str = Field(
        ...,
        description="A specific, self-contained factual statement, discovery, or synthesis.",
    )
    source_ids: List[int] = Field(
        default_factory=list,
        description="List of integer IDs from raw_sources that directly corroborate this claim.",
    )
    confidence_score: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0 reflecting source credibility and corroboration.",
    )
    conflict_note: str = Field(
        default="",
        description=(
            "Empty string if no disagreement exists; otherwise documents cross-source contradictions, "
            "methodological limits, or dissenting viewpoints."
        ),
    )

    def to_state_fact(self) -> dict:
        """Converts to a dictionary matching ResearchState['verified_facts']."""
        primary_id = self.source_ids[0] if self.source_ids else "N/A"
        return {
            "claim": self.claim,
            "source_id": primary_id,
            "confidence_score": self.confidence_score,
            "conflict_note": self.conflict_note if self.conflict_note else None,
        }


class FactCheckResult(BaseModel):
    """Comprehensive critique and fact-checking audit produced by the Critic Agent.

    Evaluates research completeness against planner sub-questions and decides
    whether an iterative research loop is necessary.
    """

    verified_facts: List[VerifiedClaim] = Field(
        default_factory=list,
        description="List of verified, citation-backed claims synthesized from research sources.",
    )
    has_major_gaps: bool = Field(
        default=False,
        description=(
            "True ONLY if foundational sub-questions lack credible evidentiary backing or "
            "contain severe irreconcilable conflicts requiring another search iteration."
        ),
    )
    critique_feedback: str = Field(
        default="",
        description=(
            "Constructive critique analyzing factual gaps, weak assertions, bias, or "
            "guidance for the Writer Agent or the next research revision cycle."
        ),
    )
    follow_up_queries: List[str] = Field(
        default_factory=list,
        description=(
            "Up to 3 refined, laser-focused search queries to execute in a follow-up loop "
            "if has_major_gaps is True."
        ),
    )
