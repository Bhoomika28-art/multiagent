"""
tools.py — Web research tools for the Multi-Agent Research System.

Tools:
    - tavily_search: Searches the web via Tavily API and returns structured results.
    - scrape_url:    Fetches and cleans readable text from a given URL.
"""

import os
import re
import requests
from typing import Optional
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from tavily import TavilyClient
from langchain_core.tools import tool

# Load environment variables from .env file if present
load_dotenv()


def _get_tavily_client(api_key: Optional[str] = None) -> Optional[TavilyClient]:
    """
    Return an initialized TavilyClient, or None if no API key is available.
    Checks the explicit api_key argument first, then TAVILY_API_KEY env var.
    """
    key = api_key or os.getenv("TAVILY_API_KEY", "")
    if not key or not key.strip():
        return None
    return TavilyClient(api_key=key.strip())


@tool
def tavily_search(query: str) -> str:
    """
    Search the web for research information using Tavily.
    Returns up to 5 relevant results, each with a title, URL, and content snippet.
    Use this tool first when researching any topic.
    """
    client = _get_tavily_client()
    if client is None:
        return (
            "Error: TAVILY_API_KEY is not configured. "
            "Please add your Tavily API key to the .env file or the UI sidebar."
        )

    try:
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=5,
        )

        raw_results = response.get("results", [])
        if not raw_results:
            return f"No search results found for query: '{query}'"

        formatted = []
        for item in raw_results:
            title   = item.get("title", "No Title")
            url     = item.get("url", "No URL")
            content = item.get("content", "No content available.")
            formatted.append(f"Title: {title}\nURL: {url}\nContent: {content}\n---")

        return "\n".join(formatted)

    except Exception as exc:
        return f"Tavily search error for '{query}': {exc}"


@tool
def scrape_url(url: str) -> str:
    """
    Scrape a webpage and extract its readable text content.
    Use this tool to retrieve in-depth information from a specific URL found during research.
    Returns up to ~6 000 characters of cleaned body text.
    """
    if not url or not url.strip().startswith(("http://", "https://")):
        return f"Invalid URL: '{url}'. Must start with http:// or https://"

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        response = requests.get(url.strip(), headers=headers, timeout=15)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove non-content elements
        for tag in soup(
            ["script", "style", "nav", "footer", "header",
             "noscript", "svg", "form", "aside", "meta", "link"]
        ):
            tag.decompose()

        raw_text = soup.get_text(separator=" ", strip=True)
        clean_text = re.sub(r"\s+", " ", raw_text).strip()

        if not clean_text:
            return f"No readable body text found at: {url}"

        return clean_text[:6000]

    except requests.exceptions.Timeout:
        return f"Timeout: could not scrape {url} within 15 seconds."
    except requests.exceptions.HTTPError as exc:
        return f"HTTP error scraping {url}: {exc}"
    except requests.exceptions.RequestException as exc:
        return f"Network error scraping {url}: {exc}"
    except Exception as exc:
        return f"Unexpected error scraping {url}: {exc}"


# ── Public export ────────────────────────────────────────────────────────────
research_tools = [tavily_search, scrape_url]
