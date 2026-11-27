"""
Web Scraping Tool Wrapper (Backward Compatible)
==============================================
Re-exports clean scraping utilities from tools.scraper.
"""

from tools.scraper import clean_text, scrape_full_content, scrape_sources

# Alias for backward compatibility
scrape_url = scrape_full_content

__all__ = [
    "clean_text",
    "scrape_full_content",
    "scrape_url",
    "scrape_sources",
]
