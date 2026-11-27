"""
Web Content Scraper Module
==========================
Extracts clean, readable body text from URLs using Requests and BeautifulSoup.
Strips boilerplate (navbars, scripts, styling, ads, footers) and caps output length
at settings.max_chars_per_source (default 2000 chars) to keep local gemma3:4b inference fast.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

# Defensive imports
try:
    import requests
except ImportError:
    requests = None  # type: ignore

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None  # type: ignore

from config import settings

# Configure module logger
logger = logging.getLogger("tools.scraper")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [Scraper] %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# Realistic User-Agent header
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "close",
}

# Tags to strip
STRIP_TAGS = [
    "script",
    "style",
    "noscript",
    "header",
    "footer",
    "nav",
    "aside",
    "form",
    "svg",
    "iframe",
    "figure",
    "button",
    "input",
    "select",
    "textarea",
]


def clean_text(text: str) -> str:
    """Cleans whitespace, collapses duplicate newlines, and strips non-printable characters."""
    if not text:
        return ""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def scrape_full_content(
    url: str,
    max_chars: Optional[int] = None,
    timeout: int = 8,
) -> Optional[str]:
    """Fetches and extracts clean body text from a webpage URL.

    Capped at settings.max_chars_per_source (2000 chars) to prevent context explosion on local LLMs.

    Args:
        url: The web URL to scrape.
        max_chars: Optional character limit override (defaults to settings.max_chars_per_source).
        timeout: Network timeout in seconds.

    Returns:
        Extracted, cleaned text string, or None if scraping failed.
    """
    if requests is None or BeautifulSoup is None:
        logger.debug("Missing requests or beautifulsoup4 dependency.")
        return None

    if not url or not url.startswith(("http://", "https://")):
        return None

    char_limit = max_chars if max_chars is not None else settings.max_chars_per_source

    try:
        session = requests.Session()
        session.headers.update(DEFAULT_HEADERS)
        response = session.get(url, timeout=timeout, allow_redirects=True)

        if response.status_code != 200:
            logger.debug(f"HTTP {response.status_code} fetching: {url}")
            return None

        content_type = response.headers.get("Content-Type", "").lower()
        if "text/html" not in content_type and "text/plain" not in content_type:
            return None

        soup = BeautifulSoup(response.text, "html.parser")

        # Strip noisy elements
        for tag in soup(STRIP_TAGS):
            tag.decompose()

        # Prioritize main article containers
        target = (
            soup.find("article")
            or soup.find("main")
            or soup.find(attrs={"role": "main"})
            or soup.body
        )

        if not target:
            return None

        raw_text = target.get_text(separator="\n")
        cleaned = clean_text(raw_text)

        # Truncate to character limit
        if len(cleaned) > char_limit:
            cleaned = cleaned[:char_limit].rsplit(" ", 1)[0] + " ...[truncated]"

        if len(cleaned) < 80:
            return None

        return cleaned

    except Exception as exc:
        logger.debug(f"Scraping error for {url}: {exc}")
        return None


def scrape_sources(
    sources: List[Dict[str, Any]],
    max_chars: Optional[int] = None,
    max_workers: int = 4,
    timeout: int = 8,
) -> List[Dict[str, Any]]:
    """Concurrently scrapes full body text for a list of raw source dictionaries.

    If scraping succeeds, enriches source['content'] with the deeper page body.
    If scraping fails (403, timeout, paywall), retains original snippet safely.
    """
    if not sources:
        return []

    char_limit = max_chars if max_chars is not None else settings.max_chars_per_source
    enriched_sources: List[Dict[str, Any]] = [dict(s) for s in sources]
    url_to_index = {s["url"]: idx for idx, s in enumerate(enriched_sources)}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_url = {
            executor.submit(scrape_full_content, s["url"], max_chars=char_limit, timeout=timeout): s["url"]
            for s in sources
            if s.get("url")
        }

        success_count = 0
        for future in as_completed(future_to_url):
            url = future_to_url[future]
            idx = url_to_index[url]
            try:
                scraped_text = future.result()
                if scraped_text and len(scraped_text) > 100:
                    enriched_sources[idx]["content"] = scraped_text
                    success_count += 1
            except Exception:
                pass

    logger.info(
        f"Scraper: {success_count}/{len(sources)} sources enriched with full text (capped at {char_limit} chars)."
    )
    return enriched_sources
