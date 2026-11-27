"""
Global Configuration & Settings
===============================
Holds centralized configuration for the 100% local, zero-API-key autonomous
research agent architecture (Ollama + DuckDuckGo Search).
"""

from dataclasses import dataclass
import os


@dataclass
class Settings:
    """Central configuration for local autonomous research agent."""

    # Ollama Local Service Configuration
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "gemma3:4b")

    # Search & Scraping Parameters
    max_results_per_query: int = int(os.getenv("MAX_RESULTS_PER_QUERY", "3"))
    max_chars_per_source: int = int(os.getenv("MAX_CHARS_PER_SOURCE", "2000"))

    # Graph Hyperparameters
    max_revisions: int = int(os.getenv("MAX_REVISIONS", "1"))
    output_dir: str = os.getenv("OUTPUT_DIR", "outputs")


# Global singleton settings instance
settings = Settings()
