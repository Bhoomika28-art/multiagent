"""
pipeline.py — Orchestrates the full Multi-Agent Research pipeline.

Phases:
    1. Research  — LangGraph ReAct agent gathers web intelligence.
    2. Writing   — Writer chain produces an 8-section report.
    3. Review    — Critic chain peer-reviews the report.
    4. Revision  — (Optional) Writer revises the report if critic requests it.
"""

import os
from typing import Any, Callable, Dict, Optional

from dotenv import load_dotenv

from agents import (
    get_llm,
    run_research_agent,
    run_writer_chain,
    run_critic_chain,
    run_revision_chain,
)

load_dotenv()


def run_pipeline(
    topic: str,
    max_revisions: int = 1,
    groq_api_key: Optional[str] = None,
    tavily_api_key: Optional[str] = None,
    model: Optional[str] = None,
    on_step_callback: Optional[Callable[[str, int, str], None]] = None,
) -> Dict[str, Any]:
    """
    Execute the full Multi-Agent Research pipeline.

    Args:
        topic:            The research subject (must be non-empty).
        max_revisions:    How many revision passes to allow when critic issues NEEDS REVISION.
        groq_api_key:     Optional Groq API key override (falls back to GROQ_API_KEY env var).
        tavily_api_key:   Optional Tavily API key override (falls back to TAVILY_API_KEY env var).
        model:            Optional Groq model name override (falls back to GROQ_MODEL env var).
        on_step_callback: Optional callback(stage_name: str, step_index: int, message: str)
                          called at the start of each phase for progress reporting.

    Returns:
        dict with keys: topic, research_data, report, feedback, revisions.

    Raises:
        ValueError: If topic is empty or GROQ_API_KEY is not configured.
    """
    clean_topic = topic.strip()
    if not clean_topic:
        raise ValueError("Research topic cannot be empty.")

    # ── Apply key / model overrides ──────────────────────────────────────────
    if groq_api_key:
        os.environ["GROQ_API_KEY"] = groq_api_key.strip()
    if tavily_api_key:
        os.environ["TAVILY_API_KEY"] = tavily_api_key.strip()
    if model:
        os.environ["GROQ_MODEL"] = model.strip()

    # Pre-flight key check (raises ValueError with helpful message)
    get_llm(api_key=groq_api_key)

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _notify(stage: str, step: int, message: str) -> None:
        if on_step_callback:
            try:
                on_step_callback(stage, step, message)
            except Exception:
                pass  # Never let a callback crash the pipeline

    def _hr(title: str = "") -> None:
        bar = "=" * 65
        print(f"\n{bar}")
        if title:
            print(title)
            print(bar)

    _hr("🔬 MULTI-AGENT RESEARCH SYSTEM")
    print(f"Topic: {clean_topic}")

    # ── Phase 1: Research ─────────────────────────────────────────────────────
    _notify("Research", 0, "Research Agent is gathering web intelligence…")
    print("\n[Phase 1] 🔍  Research Agent: searching & scraping…")

    research_data: str = run_research_agent(clean_topic, api_key=groq_api_key)
    print("✓  Research complete.")

    # ── Phase 2: Writing ──────────────────────────────────────────────────────
    _notify("Writing", 1, "Writer Agent is drafting the research report…")
    print("\n[Phase 2] ✍️   Writer Agent: composing structured report…")

    report: str = run_writer_chain(clean_topic, research_data, api_key=groq_api_key)
    print("✓  Initial report drafted.")

    # ── Phase 3: Critic Review ────────────────────────────────────────────────
    _notify("Review", 2, "Critic Agent is reviewing the report…")
    print("\n[Phase 3] 🧐  Critic Agent: peer-reviewing…")

    feedback: str = run_critic_chain(clean_topic, report, api_key=groq_api_key)
    print("✓  Review complete.")

    # ── Phase 4: Optional Revision Loop ───────────────────────────────────────
    revisions_done = 0
    while revisions_done < max_revisions and "NEEDS REVISION" in feedback.upper():
        revisions_done += 1
        _notify(
            "Revision", 3,
            f"Writer revising (pass #{revisions_done})…"
        )
        print(f"\n[Phase 4] 🔄  Revision pass #{revisions_done}…")

        report = run_revision_chain(
            clean_topic,
            report,
            feedback,
            research_data,
            api_key=groq_api_key,
        )
        print(f"✓  Revision #{revisions_done} complete. Re-evaluating…")

        feedback = run_critic_chain(clean_topic, report, api_key=groq_api_key)

    _notify("Completed", 4, "Pipeline finished successfully.")

    # ── Print summary ─────────────────────────────────────────────────────────
    _hr("📄  FINAL RESEARCH REPORT")
    print(report)

    _hr("🧐  CRITIC FEEDBACK")
    print(feedback)

    return {
        "topic":         clean_topic,
        "research_data": research_data,
        "report":        report,
        "feedback":      feedback,
        "revisions":     revisions_done,
    }
