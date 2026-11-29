"""
agents.py — Agent and chain definitions for the Multi-Agent Research System.

Provides:
    get_llm()              — Validated ChatGroq factory.
    run_research_agent()   — LangGraph ReAct agent that searches & scrapes the web.
    run_writer_chain()     — LangChain chain that drafts an 8-section research report.
    run_critic_chain()     — LangChain chain that peer-reviews the report.
    run_revision_chain()   — LangChain chain that revises the report from critic feedback.
"""

import os
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import BaseMessage
from langchain.agents import create_agent

from tools import research_tools

load_dotenv()

# ── Constants ────────────────────────────────────────────────────────────────

DEFAULT_MODEL = "llama-3.3-70b-versatile"


# ── 1. LLM Factory ───────────────────────────────────────────────────────────

def get_llm(
    model: Optional[str] = None,
    temperature: float = 1e-8,          # Groq requires > 0; 1e-8 ≈ deterministic
    max_tokens: int = 4096,
    api_key: Optional[str] = None,
) -> ChatGroq:
    """
    Build and return a validated ChatGroq instance.

    Args:
        model:       Groq model identifier (defaults to GROQ_MODEL env var or llama-3.3-70b-versatile).
        temperature: Sampling temperature. Use 1e-8 for near-deterministic output.
        max_tokens:  Maximum tokens the model may generate.
        api_key:     Explicit Groq API key (falls back to GROQ_API_KEY env var).

    Raises:
        ValueError: If no Groq API key can be found.
    """
    key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
    if not key:
        raise ValueError(
            "GROQ_API_KEY is not set. "
            "Add it to your .env file or enter it in the UI sidebar."
        )

    selected_model = (
        (model or os.getenv("GROQ_MODEL", "") or DEFAULT_MODEL).strip()
    )

    return ChatGroq(
        model=selected_model,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=key,              # 'api_key' is the public alias for groq_api_key
    )


# ── 2. Response Extractor ────────────────────────────────────────────────────

def _extract_text(response: Any) -> str:
    """
    Safely pull a plain string out of any agent/chain response shape.

    Handles:
      - str                              → returned directly
      - BaseMessage                      → .content
      - dict with 'messages' key         → last message .content
      - list of BaseMessage / str        → last item .content / str
      - anything else                    → str(response)
    """
    # Plain string
    if isinstance(response, str):
        return response

    # LangChain BaseMessage
    if isinstance(response, BaseMessage):
        return _coerce_content(response.content)

    # LangGraph agent dict: {"messages": [...]}
    if isinstance(response, dict):
        messages = response.get("messages")
        if messages and isinstance(messages, list) and len(messages) > 0:
            last = messages[-1]
            if isinstance(last, BaseMessage):
                return _coerce_content(last.content)
            if isinstance(last, str):
                return last

    # Bare list of messages
    if isinstance(response, list) and response:
        last = response[-1]
        if isinstance(last, BaseMessage):
            return _coerce_content(last.content)
        if isinstance(last, str):
            return last

    # Object with a .content attribute (generic fallback)
    if hasattr(response, "content"):
        return _coerce_content(response.content)

    return str(response)


def _coerce_content(content: Any) -> str:
    """Convert a message content value (str or list of blocks) to plain str."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", str(block)))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


# ── 3. Research Agent ─────────────────────────────────────────────────────────

_RESEARCH_PROMPT = """\
You are an expert investigative research agent with access to web search and URL scraping tools.

Your responsibilities:
1. Use `tavily_search` to find accurate, up-to-date information about the topic.
2. Use `scrape_url` on the most relevant result URLs to extract detailed content.
3. Extract and preserve: key facts, statistics, historical context, diverse perspectives, \
current trends, and all source URLs.

Deliver your findings structured as:
  • Executive Summary
  • Key Findings & Core Concepts
  • Empirical Data & Statistics
  • Key Debates, Perspectives, or Trade-offs
  • Verified Source URLs

Ground every claim in retrieved sources. Never speculate or fabricate data.\
"""


def _build_research_agent(llm: Optional[ChatGroq] = None, api_key: Optional[str] = None):
    """Compile and return a fresh LangGraph ReAct research agent."""
    active_llm = llm if llm is not None else get_llm(api_key=api_key)
    return create_agent(
        model=active_llm,
        tools=research_tools,
        system_prompt=_RESEARCH_PROMPT,
    )


def run_research_agent(
    topic: str,
    llm: Optional[ChatGroq] = None,
    api_key: Optional[str] = None,
) -> str:
    """
    Run the research agent and return a structured summary string.

    Args:
        topic:   The subject to research.
        llm:     Pre-built ChatGroq instance (optional).
        api_key: Groq API key override (optional).

    Returns:
        Structured research text as a plain string.
    """
    agent = _build_research_agent(llm=llm, api_key=api_key)
    response = agent.invoke({
        "messages": [
            {"role": "user", "content": f"Research this topic thoroughly: {topic}"}
        ]
    })
    return _extract_text(response)


# ── 4. Writer Chain ───────────────────────────────────────────────────────────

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


def run_writer_chain(
    topic: str,
    research_data: str,
    llm: Optional[ChatGroq] = None,
    api_key: Optional[str] = None,
) -> str:
    """
    Draft a structured research report from raw research material.

    Args:
        topic:         The research subject.
        research_data: Raw text gathered by the research agent.
        llm:           Pre-built ChatGroq instance (optional).
        api_key:       Groq API key override (optional).

    Returns:
        Markdown-formatted research report as a plain string.
    """
    active_llm = llm if llm is not None else get_llm(
        api_key=api_key, temperature=0.2, max_tokens=4096
    )
    chain = _writer_prompt | active_llm | StrOutputParser()
    return chain.invoke({"topic": topic, "research_data": research_data})


# ── 5. Critic Chain ───────────────────────────────────────────────────────────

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


def run_critic_chain(
    topic: str,
    report: str,
    llm: Optional[ChatGroq] = None,
    api_key: Optional[str] = None,
) -> str:
    """
    Peer-review a research report and return structured feedback with a verdict.

    Args:
        topic:   The research subject.
        report:  The markdown report to evaluate.
        llm:     Pre-built ChatGroq instance (optional).
        api_key: Groq API key override (optional).

    Returns:
        Critic feedback string ending with VERDICT: APPROVED or VERDICT: NEEDS REVISION.
    """
    active_llm = llm if llm is not None else get_llm(
        api_key=api_key, temperature=1e-8, max_tokens=2048
    )
    chain = _critic_prompt | active_llm | StrOutputParser()
    return chain.invoke({"topic": topic, "report": report})


# ── 6. Revision Chain ─────────────────────────────────────────────────────────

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


def run_revision_chain(
    topic: str,
    report: str,
    feedback: str,
    research_data: str,
    llm: Optional[ChatGroq] = None,
    api_key: Optional[str] = None,
) -> str:
    """
    Revise a research report based on critic feedback.

    Args:
        topic:         The research subject.
        report:        The original draft report.
        feedback:      The critic's evaluation text.
        research_data: Original raw research for reference.
        llm:           Pre-built ChatGroq instance (optional).
        api_key:       Groq API key override (optional).

    Returns:
        The revised, improved report as a markdown string.
    """
    active_llm = llm if llm is not None else get_llm(
        api_key=api_key, temperature=0.2, max_tokens=4096
    )
    chain = _revision_prompt | active_llm | StrOutputParser()
    return chain.invoke({
        "topic":         topic,
        "report":        report,
        "feedback":      feedback,
        "research_data": research_data,
    })
