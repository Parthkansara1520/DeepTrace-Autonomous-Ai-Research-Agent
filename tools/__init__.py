"""
Research Tools Package (100% Local / Zero API Keys)
====================================================
Exposes DuckDuckGo search and BeautifulSoup web scraping utilities:
- execute_search: Multi-query DuckDuckGo search with polite delay and content enrichment.
- scrape_full_content: Extracts and sanitizes clean body text from a webpage URL.
- scrape_sources: Concurrent scraper enriching sources with text capped for local models.
"""

from tools.scraper import clean_text, scrape_full_content, scrape_sources
from tools.search_tool import execute_search, extract_domain, normalize_url

__all__ = [
    "execute_search",
    "extract_domain",
    "normalize_url",
    "scrape_full_content",
    "scrape_sources",
    "clean_text",
]
