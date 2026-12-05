"""
agents.py — Agent and chain definitions for the Multi-Agent Research System.

Provider split (keeps Groq usage low):
    Research agent  -> Groq   (needs reliable tool calling)
    Writer          -> Gemini (free tier), Groq fallback
    Critic          -> Gemini (free tier), Groq fallback
    Revision        -> Gemini (free tier), Groq fallback
"""

import os
import re
import time
from typing import Any, List, Optional, Tuple

import requests
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import BaseMessage
from langchain.agents import create_agent

import tools as research_toolkit
from tools import research_tools

load_dotenv()

# ── Constants ────────────────────────────────────────────────────────────────

DEFAULT_MODEL = "openai/gpt-oss-120b"

# Verified against ai.google.dev/gemini-api/docs/deprecations and the pricing page:
# gemini-3.5-flash-lite has a free tier, no announced shutdown date, and is the
# model Google recommends for new projects.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

# Models that are shut down, routed away, or scheduled to retire. If one of these
# is set in GEMINI_MODEL we ignore it and use the default instead.
RETIRED_GEMINI_MODELS = {
    "gemini-2.0-flash", "gemini-2.0-flash-001", "gemini-2.0-flash-lite",
    "gemini-2.0-flash-lite-001",                      # shut down Jun 1, 2026
    "gemini-2.5-flash", "gemini-2.5-pro",             # routed away Dec 1, 2026
    "gemini-3-pro-preview",                           # shut down Mar 9, 2026
    "gemini-3.1-flash-lite-preview",                  # shut down May 25, 2026
    "gemini-3.1-flash-lite",                          # shutdown May 7, 2027
}

# Records which provider handled each step of the latest run (read by the UI).
provider_log: List[str] = []


def reset_provider_log() -> None:
    provider_log.clear()


def scrub(text: str) -> str:
    """Remove any configured API key from text before it is displayed/logged."""
    for name in ("GROQ_API_KEY", "TAVILY_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        secret = os.getenv(name, "")
        if secret and len(secret) > 6:
            text = text.replace(secret, "••••••••")
    return text


# ── 1. LLM Factories ─────────────────────────────────────────────────────────

def get_llm(
    model: Optional[str] = None,
    temperature: float = 1e-8,
    max_tokens: int = 4096,
    api_key: Optional[str] = None,
) -> ChatGroq:
    """Build a validated ChatGroq instance."""
    key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
    if not key:
        raise ValueError(
            "GROQ_API_KEY is not set. "
            "Add it to your .env file or enter it in the UI sidebar."
        )
    selected_model = (model or os.getenv("GROQ_MODEL", "") or DEFAULT_MODEL).strip()
    return ChatGroq(model=selected_model, temperature=temperature,
                    max_tokens=max_tokens, api_key=key)


def _gemini_key(explicit: Optional[str] = None) -> str:
    return (explicit or os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")).strip()


def get_gemini_model_name() -> str:
    """Return the configured Gemini model, refusing known-retired ones."""
    name = (os.getenv("GEMINI_MODEL", "") or DEFAULT_GEMINI_MODEL).strip()
    if name in RETIRED_GEMINI_MODELS:
        return DEFAULT_GEMINI_MODEL
    return name


def get_gemini_llm(api_key: Optional[str] = None, max_output_tokens: int = 8192):
    """
    Build a ChatGoogleGenerativeAI instance for the free-tier Gemini model.

    temperature is deliberately left unset: Google has deprecated sampling
    parameters on 3.5 Flash-Lite and later and says future versions will reject them.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    key = _gemini_key(api_key)
    if not key:
        raise ValueError("GEMINI_API_KEY is not set.")
    return ChatGoogleGenerativeAI(
        model=get_gemini_model_name(),
        google_api_key=key,
        temperature=None,
        max_output_tokens=max_output_tokens,
        max_retries=2,
        timeout=120,
    )


# ── 1b. Gemini model verification ────────────────────────────────────────────

_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"


def verify_gemini_model(api_key: Optional[str] = None, model: Optional[str] = None,
                        test_call: bool = True) -> Tuple[bool, str]:
    """
    Check that the Gemini model exists for this key and can generate text.

    1. GET /models/{model}  -> model exists, supports generateContent (no quota used)
    2. POST :generateContent with a tiny prompt (uses 1 of your daily free requests)

    The key is sent in a header, never in the URL, so it can't leak via errors.
    """
    key = _gemini_key(api_key)
    name = model or get_gemini_model_name()
    if not key:
        return False, "No Gemini API key set."
    if name in RETIRED_GEMINI_MODELS:
        return False, f"{name} is retired or scheduled for retirement. Use {DEFAULT_GEMINI_MODEL}."

    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
    try:
        meta = requests.get(f"{_GEMINI_BASE}/models/{name}", headers=headers, timeout=20)
        if meta.status_code == 404:
            return False, f"{name} was not found. It may have been retired; check Google's deprecations page."
        if meta.status_code in (400, 401, 403):
            return False, "Google rejected the API key. Check that it is a valid Gemini API key."
        if meta.status_code != 200:
            return False, f"Model lookup failed (HTTP {meta.status_code})."
        methods = meta.json().get("supportedGenerationMethods", [])
        if "generateContent" not in methods:
            return False, f"{name} does not support text generation."

        if not test_call:
            return True, f"{name} exists and supports generateContent."

        resp = requests.post(
            f"{_GEMINI_BASE}/models/{name}:generateContent",
            headers=headers,
            json={"contents": [{"parts": [{"text": "Reply with the single word OK."}]}],
                  "generationConfig": {"maxOutputTokens": 64}},
            timeout=30,
        )
        if resp.status_code == 429:
            return False, "Model exists, but your free-tier quota is used up right now (HTTP 429)."
        if resp.status_code != 200:
            return False, f"Test call failed (HTTP {resp.status_code})."
        return True, f"{name} is working on the free tier."
    except requests.exceptions.RequestException as exc:
        return False, scrub(f"Network error: {exc}")


# ── 2. Response Extractor ────────────────────────────────────────────────────

def _extract_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    if isinstance(response, BaseMessage):
        return _coerce_content(response.content)
    if isinstance(response, dict):
        messages = response.get("messages")
        if messages and isinstance(messages, list):
            last = messages[-1]
            if isinstance(last, BaseMessage):
                return _coerce_content(last.content)
            if isinstance(last, str):
                return last
    if isinstance(response, list) and response:
        last = response[-1]
        if isinstance(last, BaseMessage):
            return _coerce_content(last.content)
        if isinstance(last, str):
            return last
    if hasattr(response, "content"):
        return _coerce_content(response.content)
    return str(response)


def _coerce_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            parts.append(block.get("text", "") if isinstance(block, dict) else str(block))
        return "\n".join(p for p in parts if p)
    return str(content)


# ── 3. Research Agent (Groq, budgeted) ───────────────────────────────────────

_RESEARCH_PROMPT = """\
You are an efficient research agent with web search and URL scraping tools.

STRICT BUDGET: at most 2 searches and 2 scrapes in total. Plan before you call tools:
1. Make ONE broad, well-phrased search first. Use a second search only if a key angle is missing.
2. Scrape a URL only if the search snippets are not enough. Never scrape the same site twice.
3. Never repeat a query. If a tool says the budget is reached, stop and write your answer.

Deliver your findings structured as:
  • Executive Summary
  • Key Findings & Core Concepts
  • Empirical Data & Statistics
  • Key Debates, Perspectives, or Trade-offs
  • Verified Source URLs

Ground every claim in retrieved sources. Never speculate or fabricate data.\
"""

# Each tool call uses ~2 graph steps (model + tools), plus the final answer.
_RECURSION_LIMIT = 14


def _build_research_agent(llm: Optional[ChatGroq] = None, api_key: Optional[str] = None):
    active_llm = llm if llm is not None else get_llm(api_key=api_key, max_tokens=1500)
    return create_agent(model=active_llm, tools=research_tools, system_prompt=_RESEARCH_PROMPT)


def _light_research(topic: str) -> str:
    """No-agent research: 1 cached search + 1 scrape, no LLM tokens at all."""
    research_toolkit.reset_budget(max_search=1, max_scrape=1)
    results = research_toolkit.search_web(topic)
    parts = [f"## Search results for: {topic}\n{results}"]
    url = research_toolkit.first_url(results)
    if url:
        parts.append(f"## Page excerpt from {url}\n{research_toolkit.fetch_page(url)}")
    return "\n\n".join(parts)


def run_research_agent(
    topic: str,
    llm: Optional[ChatGroq] = None,
    api_key: Optional[str] = None,
    mode: str = "economy",
) -> str:
    """
    Gather research material.

    mode="economy": Groq ReAct agent limited to 2 searches / 2 scrapes.
    mode="light":   no agent; 1 search + 1 scrape, raw material goes straight to
                    the writer (zero Groq tokens in this phase).
    """
    if mode == "light":
        provider_log.append("research: Tavily only (no LLM)")
        return _light_research(topic)

    research_toolkit.reset_budget(max_search=2, max_scrape=2)
    agent = _build_research_agent(llm=llm, api_key=api_key)
    try:
        response = agent.invoke(
            {"messages": [{"role": "user", "content": f"Research this topic: {topic}"}]},
            config={"recursion_limit": _RECURSION_LIMIT},
        )
        provider_log.append("research: Groq agent")
        return _extract_text(response)
    except Exception as exc:
        # Agent looped or hit a limit. Everything it fetched is cached, so
        # rebuilding the material from the cache costs no extra credits.
        if "recursion" in type(exc).__name__.lower() or "recursion" in str(exc).lower():
            provider_log.append("research: agent hit step limit, used cached results")
            return _light_research(topic)
        raise


# ── 4. Shared runner: Gemini first, Groq fallback ────────────────────────────

# When we fall back to Groq's small free-tier TPM budget, send less text.
_GROQ_CLIP = {"research_data": 7000, "report": 9000, "feedback": 3000}


def _clip_for_groq(inputs: dict) -> dict:
    out = dict(inputs)
    for key, limit in _GROQ_CLIP.items():
        if isinstance(out.get(key), str) and len(out[key]) > limit:
            out[key] = out[key][:limit] + "\n\n[...trimmed to fit Groq's token limit...]"
    return out


def _retry_wait_seconds(message: str) -> Optional[float]:
    """Read 'Please try again in 6.855s' / '850ms' from a Groq 429 message."""
    m = re.search(r"try again in\s+([\d.]+)\s*(ms|s|m)\b", message)
    if not m:
        return None
    value, unit = float(m.group(1)), m.group(2)
    return value / 1000 if unit == "ms" else value * 60 if unit == "m" else value


def _invoke_groq_with_retry(chain, inputs: dict, tries: int = 4) -> str:
    """Invoke a Groq chain, waiting out per-minute rate limits instead of crashing."""
    for attempt in range(tries):
        try:
            return chain.invoke(inputs)
        except Exception as exc:
            text = str(exc)
            limited = "429" in text or "rate_limit" in text.lower()
            if not limited or attempt == tries - 1:
                raise
            wait = _retry_wait_seconds(text)
            time.sleep(min((wait if wait is not None else 10) + 1.5, 30))
    raise RuntimeError("unreachable")


def _run_text_chain(role: str, prompt: ChatPromptTemplate, inputs: dict, *,
                    llm: Optional[Any], api_key: Optional[str],
                    gemini_api_key: Optional[str],
                    groq_temperature: float, groq_max_tokens: int) -> str:
    if llm is not None:  # caller supplied a model explicitly
        return (prompt | llm | StrOutputParser()).invoke(inputs)

    reason = ""
    if _gemini_key(gemini_api_key):
        try:
            gem = get_gemini_llm(api_key=gemini_api_key)
            out = (prompt | gem | StrOutputParser()).invoke(inputs)
            if out and out.strip():
                provider_log.append(f"{role}: Gemini ({get_gemini_model_name()})")
                return out
            reason = "empty response"
        except Exception as exc:
            # Say WHY, with keys scrubbed, so a silent fallback never hides a problem
            reason = scrub(f"{type(exc).__name__}: {str(exc)}")[:160]
        provider_log.append(f"{role}: Gemini FAILED ({reason}), used Groq")
    else:
        provider_log.append(f"{role}: Gemini key not set, used Groq")

    groq = get_llm(api_key=api_key, temperature=groq_temperature, max_tokens=groq_max_tokens)
    chain = prompt | groq | StrOutputParser()
    return _invoke_groq_with_retry(chain, _clip_for_groq(inputs))


# ── 5. Writer Chain ──────────────────────────────────────────────────────────

_WRITER_SYSTEM = """\
You are an elite academic and technical research writer.

Synthesise the provided research material into a comprehensive, authoritative report.
Follow this exact 8-section structure (use markdown headers):

# [Engaging, Descriptive Title]

## 1. Executive Summary
High-level overview of the topic, its importance, and core findings.

## 2. Introduction & Background
Context, foundational concepts, and historical development.

## 3. Key Findings & Empirical Data
Concrete facts, figures, milestones, and statistics from the research.

## 4. In-Depth Analysis
Causes, mechanisms, implications, and comparative perspectives.

## 5. Challenges, Limitations & Criticisms
Bottlenecks, ethical concerns, open questions, and contrary viewpoints.

## 6. Future Outlook & Implications
Upcoming trends, developments, and strategic takeaways.

## 7. Conclusion
Concise, impactful summary of the decisive takeaways.

## 8. References & Sources
All source URLs and citations from the research material.

Writing rules:
- Base every statement strictly on the provided research material.
- Never fabricate facts, statistics, or URLs.
- Maintain an objective, professional, analytical tone.
- Use markdown formatting (headers, bullets, bold) to aid readability.\
"""

_writer_prompt = ChatPromptTemplate.from_messages([
    ("system", _WRITER_SYSTEM),
    ("human",
     "Research Topic:\n{topic}\n\nResearch Material:\n{research_data}\n\n"
     "Write the full research report following the required 8-section structure."),
])


def run_writer_chain(topic: str, research_data: str, llm: Optional[Any] = None,
                     api_key: Optional[str] = None,
                     gemini_api_key: Optional[str] = None) -> str:
    """Draft the report (Gemini free tier, Groq fallback)."""
    return _run_text_chain(
        "writer", _writer_prompt, {"topic": topic, "research_data": research_data},
        llm=llm, api_key=api_key, gemini_api_key=gemini_api_key,
        groq_temperature=0.2, groq_max_tokens=3000)


# ── 6. Critic Chain ──────────────────────────────────────────────────────────

_CRITIC_SYSTEM = """\
You are a rigorous academic peer reviewer and technical editor.

Critically evaluate the research report against these criteria:
1. Factual accuracy — are all claims grounded in the research material?
2. Analytical depth — is the analysis substantive and insightful?
3. Structural completeness — does it cover all 8 required sections?
4. Empirical evidence — are concrete data, statistics, and examples present?
5. Proper attribution — are source URLs included in the References section?
6. Clarity and readability — is the language professional and clear?

Format your review exactly as follows:

### Strengths
(What the report does well)

### Weaknesses & Gaps
(Missing content, shallow analysis, unsupported claims, missing citations)

### Recommendations
(Specific, actionable improvements the writer should make)

### Final Verdict
End with one of these lines on its own (required):
VERDICT: APPROVED
VERDICT: NEEDS REVISION

Be strict — only approve a report that is thorough, well-cited, and analytically sound.\
"""

_critic_prompt = ChatPromptTemplate.from_messages([
    ("system", _CRITIC_SYSTEM),
    ("human",
     "Research Topic:\n{topic}\n\nResearch Report:\n{report}\n\n"
     "Critically review the report and provide your evaluation and final verdict."),
])


def run_critic_chain(topic: str, report: str, llm: Optional[Any] = None,
                     api_key: Optional[str] = None,
                     gemini_api_key: Optional[str] = None) -> str:
    """Peer-review the report (Gemini free tier, Groq fallback)."""
    return _run_text_chain(
        "critic", _critic_prompt, {"topic": topic, "report": report},
        llm=llm, api_key=api_key, gemini_api_key=gemini_api_key,
        groq_temperature=1e-8, groq_max_tokens=1024)


# ── 7. Revision Chain ────────────────────────────────────────────────────────

_REVISION_SYSTEM = """\
You are a master research writer refining a paper after rigorous peer review.

Your task: revise the report by directly addressing every weakness, gap, and recommendation
the reviewer identified.

Instructions:
- Preserve the approved 8-section markdown structure.
- Strengthen weak arguments and add missing empirical evidence.
- Clarify ambiguous passages and remove unsupported claims.
- Ensure all source URLs from the original research material appear in the References section.
- Maintain a polished, authoritative academic tone throughout.\
"""

_revision_prompt = ChatPromptTemplate.from_messages([
    ("system", _REVISION_SYSTEM),
    ("human",
     "Research Topic:\n{topic}\n\n"
     "Original Report:\n{report}\n\n"
     "Reviewer Feedback:\n{feedback}\n\n"
     "Original Research Material:\n{research_data}\n\n"
     "Produce the fully revised and improved research report."),
])


def run_revision_chain(topic: str, report: str, feedback: str, research_data: str,
                       llm: Optional[Any] = None, api_key: Optional[str] = None,
                       gemini_api_key: Optional[str] = None) -> str:
    """Revise the report from critic feedback (Gemini free tier, Groq fallback)."""
    return _run_text_chain(
        "revision", _revision_prompt,
        {"topic": topic, "report": report, "feedback": feedback, "research_data": research_data},
        llm=llm, api_key=api_key, gemini_api_key=gemini_api_key,
        groq_temperature=0.2, groq_max_tokens=3000)
