"""
tools.py — Web research tools for the Multi-Agent Research System.

Credit-saving design:
    * Every Tavily search and page scrape is cached (24h), so repeated or
      near-identical queries cost nothing.
    * A per-run budget caps how many searches / scrapes the agent can make.
      When the budget is spent the tool tells the agent to write its answer.
    * Results are trimmed (4 results, ~500 chars each; scraped pages ~3 000
      chars) so far fewer tokens are re-sent to the LLM on every agent step.
    * Tavily "basic" depth is used (1 credit per search).
"""

import os
import re
import time
import threading
from typing import Dict, Optional, Tuple

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from tavily import TavilyClient
from langchain_core.tools import tool

load_dotenv()

# ── Tunables ─────────────────────────────────────────────────────────────────
SEARCH_MAX_RESULTS = 4        # was 5
SNIPPET_CHARS = 500           # per search result
SCRAPE_CHARS = 3000           # was 6000
CACHE_TTL_SECONDS = 24 * 3600
CACHE_MAX_ENTRIES = 128

# ── Cache + per-run budget (module level, lock-protected) ────────────────────
_lock = threading.Lock()
_cache: Dict[str, Tuple[float, str]] = {}
_budget = {"search": 0, "scrape": 0, "max_search": 2, "max_scrape": 2}


def reset_budget(max_search: int = 2, max_scrape: int = 2) -> None:
    """Start a fresh budget for one pipeline run."""
    with _lock:
        _budget.update(search=0, scrape=0, max_search=max_search, max_scrape=max_scrape)


def budget_used() -> Dict[str, int]:
    with _lock:
        return {"searches": _budget["search"], "scrapes": _budget["scrape"]}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _cache_get(key: str) -> Optional[str]:
    with _lock:
        item = _cache.get(key)
        if item and time.time() - item[0] < CACHE_TTL_SECONDS:
            return item[1]
        _cache.pop(key, None)
    return None


def _cache_put(key: str, value: str) -> None:
    with _lock:
        if len(_cache) >= CACHE_MAX_ENTRIES:
            oldest = min(_cache, key=lambda k: _cache[k][0])
            _cache.pop(oldest, None)
        _cache[key] = (time.time(), value)


def _spend(kind: str) -> bool:
    """Reserve one unit of budget. Returns False if the budget is exhausted."""
    with _lock:
        if _budget[kind] >= _budget[f"max_{kind}"]:
            return False
        _budget[kind] += 1
        return True


def _get_tavily_client(api_key: Optional[str] = None) -> Optional[TavilyClient]:
    key = api_key or os.getenv("TAVILY_API_KEY", "")
    if not key or not key.strip():
        return None
    return TavilyClient(api_key=key.strip())


# ── Core (non-agent) helpers ─────────────────────────────────────────────────

def search_web(query: str) -> str:
    """Cached, budgeted Tavily search. Costs at most 1 credit, 0 on a cache hit."""
    key = "s:" + _norm(query)
    cached = _cache_get(key)
    if cached is not None:
        return cached

    if not _spend("search"):
        return ("Search budget reached. Do not search again; "
                "write your final answer from the material already gathered.")

    client = _get_tavily_client()
    if client is None:
        return ("Error: TAVILY_API_KEY is not configured. "
                "Add it to your .env file or the UI sidebar.")
    try:
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=SEARCH_MAX_RESULTS,
            include_answer=False,
            include_raw_content=False,
        )
        results = response.get("results", [])
        if not results:
            return f"No search results found for query: '{query}'"

        blocks = []
        for item in results:
            content = (item.get("content") or "No content available.").strip()
            blocks.append(
                f"Title: {item.get('title', 'No Title')}\n"
                f"URL: {item.get('url', 'No URL')}\n"
                f"Content: {content[:SNIPPET_CHARS]}\n---"
            )
        text = "\n".join(blocks)
        _cache_put(key, text)
        return text
    except Exception as exc:
        return f"Tavily search error for '{query}': {exc}"


def fetch_page(url: str) -> str:
    """Cached, budgeted page scrape (free of Tavily credits)."""
    if not url or not url.strip().startswith(("http://", "https://")):
        return f"Invalid URL: '{url}'. Must start with http:// or https://"

    url = url.strip()
    key = "u:" + url
    cached = _cache_get(key)
    if cached is not None:
        return cached

    if not _spend("scrape"):
        return ("Scrape budget reached. Do not scrape again; "
                "write your final answer from the material already gathered.")

    headers = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/124.0.0.0 Safari/537.36"),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript",
                         "svg", "form", "aside", "meta", "link"]):
            tag.decompose()
        clean = re.sub(r"\s+", " ", soup.get_text(separator=" ", strip=True)).strip()
        if not clean:
            return f"No readable body text found at: {url}"
        text = clean[:SCRAPE_CHARS]
        _cache_put(key, text)
        return text
    except requests.exceptions.Timeout:
        return f"Timeout: could not scrape {url} within 15 seconds."
    except requests.exceptions.HTTPError as exc:
        return f"HTTP error scraping {url}: {exc}"
    except requests.exceptions.RequestException as exc:
        return f"Network error scraping {url}: {exc}"
    except Exception as exc:
        return f"Unexpected error scraping {url}: {exc}"


def first_url(search_text: str) -> Optional[str]:
    match = re.search(r"^URL:\s*(https?://\S+)", search_text, flags=re.MULTILINE)
    return match.group(1) if match else None


# ── Agent tools (thin wrappers) ──────────────────────────────────────────────

@tool
def tavily_search(query: str) -> str:
    """
    Search the web with Tavily. Returns up to 4 results (title, URL, short snippet).
    You have a strict budget of 2 searches per task, so make each query count:
    one broad, well-phrased query is better than several narrow ones.
    """
    return search_web(query)


@tool
def scrape_url(url: str) -> str:
    """
    Scrape one webpage and return ~3 000 characters of cleaned text.
    You have a strict budget of 2 scrapes per task. Only scrape a URL when the
    search snippets are not enough.
    """
    return fetch_page(url)


research_tools = [tavily_search, scrape_url]
