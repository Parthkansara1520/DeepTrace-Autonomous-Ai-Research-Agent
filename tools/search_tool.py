"""
Local DuckDuckGo Search Tool (Zero API Keys)
============================================
Executes multi-query web research using DuckDuckGo Search (DDGS).
Requires zero API keys, applies polite delays to respect rate limits,
deduplicates URLs, extracts publisher domains, and enriches sources with
full page content capped at settings.max_chars_per_source (2000 chars) for fast local LLMs.
"""

import logging
import os
import time
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

# Defensive imports for DuckDuckGo search
try:
    from duckduckgo_search import DDGS
except ImportError:
    try:
        from ddgs import DDGS  # type: ignore
    except ImportError:
        DDGS = None  # type: ignore

from config import settings
from tools.scraper import scrape_full_content, scrape_sources

# Configure module logger
logger = logging.getLogger("tools.search_tool")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [SearchTool] %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def extract_domain(url: str) -> str:
    """Extracts a clean, normalized domain name from a URL."""
    try:
        parsed = urlparse(url.strip())
        netloc = parsed.netloc.lower()
        if ":" in netloc:
            netloc = netloc.split(":")[0]
        if netloc.startswith("www."):
            netloc = netloc[4:]
        return netloc if netloc else "unknown"
    except Exception:
        return "unknown"


def normalize_url(url: str) -> str:
    """Normalizes a URL for robust deduplication."""
    try:
        parsed = urlparse(url.strip())
        scheme = parsed.scheme.lower()
        netloc = parsed.netloc.lower()
        path = parsed.path.rstrip("/")
        normalized = f"{scheme}://{netloc}{path}"
        if parsed.query:
            normalized += f"?{parsed.query}"
        return normalized
    except Exception:
        return url.strip().rstrip("/").lower()


def _search_ddg_query(query: str, max_results: int) -> List[Dict[str, Any]]:
    """Executes a single DuckDuckGo text search query with error handling."""
    if DDGS is None:
        raise ImportError(
            "The 'duckduckgo-search' package is required. Install via: pip install duckduckgo-search"
        )

    results = []
    try:
        with DDGS() as ddgs:
            raw_results = list(ddgs.text(query, max_results=max_results))
            for item in raw_results:
                url = (item.get("href") or item.get("url") or "").strip()
                if not url:
                    continue
                results.append({
                    "title": (item.get("title") or "Untitled").strip(),
                    "url": url,
                    "content": (item.get("body") or item.get("snippet") or "").strip(),
                })
    except Exception as exc:
        logger.warning(f"DuckDuckGo search warning for query '{query}': {exc}")

    return results


def execute_search(
    queries: List[str],
    max_results_per_query: Optional[int] = None,
    enrich_content: bool = True,
) -> List[dict]:
    """Executes multi-query web research via DuckDuckGo with zero API keys.

    - Applies small polite delays (0.5s) between requests.
    - Deduplicates results by normalized URL.
    - Extracts domain names.
    - Assigns sequential integer IDs (1, 2, 3...).
    - Enriches raw snippets with full page text via BeautifulSoup (capped at max_chars_per_source).

    Args:
        queries: List of search queries from the Planner.
        max_results_per_query: Max results per query (defaults to settings.max_results_per_query).
        enrich_content: If True, concurrently scrapes page bodies.

    Returns:
        List of structured source dictionaries matching ResearchState['raw_sources']:
        [
            {
                "id": 1,
                "title": "Title",
                "url": "https://example.com/page",
                "content": "Deep content capped at 2000 chars...",
                "source_domain": "example.com"
            },
            ...
        ]
    """
    if not queries:
        logger.warning("No search queries provided to execute_search.")
        return []

    limit = max_results_per_query if max_results_per_query is not None else settings.max_results_per_query
    seen_urls: Set[str] = set()
    aggregated_items: List[Dict[str, Any]] = []

    for idx, query in enumerate(queries):
        query_str = query.strip()
        if not query_str:
            continue

        logger.info(f"DuckDuckGo Search [{idx+1}/{len(queries)}]: '{query_str}' (limit={limit})")
        results = _search_ddg_query(query_str, max_results=limit)

        added = 0
        for item in results:
            raw_url = item["url"]
            norm_url = normalize_url(raw_url)

            if norm_url not in seen_urls:
                seen_urls.add(norm_url)
                aggregated_items.append({
                    "title": item["title"],
                    "url": raw_url,
                    "content": item["content"],
                    "source_domain": extract_domain(raw_url),
                })
                added += 1

        logger.debug(f"Query '{query_str}' yielded {len(results)} items ({added} unique new).")

        # Polite delay to respect DuckDuckGo rate limits
        if idx < len(queries) - 1:
            time.sleep(0.5)

    # Concurrently enrich raw sources with deep page content
    if enrich_content and aggregated_items:
        logger.info(
            f"Enriching {len(aggregated_items)} sources with full page content "
            f"(capped at {settings.max_chars_per_source} chars)..."
        )
        try:
            aggregated_items = scrape_sources(
                aggregated_items,
                max_chars=settings.max_chars_per_source,
                max_workers=4,
            )
        except Exception as scrap_err:
            logger.warning(f"Content scraping warning: {scrap_err}. Keeping search snippets.")

    # Assign sequential integer IDs (1, 2, 3...)
    formatted_sources: List[dict] = []
    for num, item in enumerate(aggregated_items, start=1):
        formatted_sources.append({
            "id": num,
            "title": item["title"],
            "url": item["url"],
            "content": item["content"],
            "source_domain": item["source_domain"],
        })

    logger.info(f"Search complete: {len(formatted_sources)} unique sources compiled across {len(queries)} queries.")
    return formatted_sources


if __name__ == "__main__":
    test_queries = ["Gemma 3 Google DeepMind architecture", "LangGraph cyclic state graph"]
    print(f"[*] Testing local search for: {test_queries}")
    sources = execute_search(test_queries, max_results_per_query=2, enrich_content=False)
    for s in sources:
        print(f"[{s['id']}] {s['title']} ({s['source_domain']}) -> {s['url']}")
