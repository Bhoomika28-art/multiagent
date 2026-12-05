"""
pipeline.py — Orchestrates the full Multi-Agent Research pipeline (CLI path).

Phases:
    1. Research  — Groq ReAct agent (budgeted) or light Tavily-only mode.
    2. Writing   — Gemini free tier (Groq fallback) produces an 8-section report.
    3. Review    — Gemini critic peer-reviews the report.
    4. Revision  — (Optional) Gemini revises the report if the critic asks.
"""

import os
from typing import Any, Callable, Dict, Optional

from dotenv import load_dotenv

import agents as agents_mod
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
    gemini_api_key: Optional[str] = None,
    model: Optional[str] = None,
    research_mode: str = "economy",
    on_step_callback: Optional[Callable[[str, int, str], None]] = None,
) -> Dict[str, Any]:
    """Execute the full pipeline. Returns topic, research_data, report, feedback, revisions."""
    clean_topic = topic.strip()
    if not clean_topic:
        raise ValueError("Research topic cannot be empty.")

    if groq_api_key:
        os.environ["GROQ_API_KEY"] = groq_api_key.strip()
    if tavily_api_key:
        os.environ["TAVILY_API_KEY"] = tavily_api_key.strip()
    if gemini_api_key:
        os.environ["GEMINI_API_KEY"] = gemini_api_key.strip()
    if model:
        os.environ["GROQ_MODEL"] = model.strip()

    # Groq is still needed for research and as the fallback
    get_llm(api_key=groq_api_key)
    agents_mod.reset_provider_log()

    def _notify(stage: str, step: int, message: str) -> None:
        if on_step_callback:
            try:
                on_step_callback(stage, step, message)
            except Exception:
                pass

    def _hr(title: str = "") -> None:
        bar = "=" * 65
        print(f"\n{bar}")
        if title:
            print(title)
            print(bar)

    _hr("🔬 MULTI-AGENT RESEARCH SYSTEM")
    print(f"Topic: {clean_topic}")

    _notify("Research", 0, "Research Agent is gathering web intelligence…")
    print("\n[Phase 1] 🔍  Research…")
    research_data = run_research_agent(clean_topic, api_key=groq_api_key, mode=research_mode)
    print("✓  Research complete.")

    _notify("Writing", 1, "Writer Agent is drafting the research report…")
    print("\n[Phase 2] ✍️   Writer…")
    report = run_writer_chain(clean_topic, research_data,
                              api_key=groq_api_key, gemini_api_key=gemini_api_key)
    print("✓  Initial report drafted.")

    _notify("Review", 2, "Critic Agent is reviewing the report…")
    print("\n[Phase 3] 🧐  Critic…")
    feedback = run_critic_chain(clean_topic, report,
                                api_key=groq_api_key, gemini_api_key=gemini_api_key)
    print("✓  Review complete.")

    revisions_done = 0
    while revisions_done < max_revisions and "NEEDS REVISION" in feedback.upper():
        revisions_done += 1
        _notify("Revision", 3, f"Writer revising (pass #{revisions_done})…")
        print(f"\n[Phase 4] 🔄  Revision pass #{revisions_done}…")
        report = run_revision_chain(clean_topic, report, feedback, research_data,
                                    api_key=groq_api_key, gemini_api_key=gemini_api_key)
        print(f"✓  Revision #{revisions_done} complete. Re-evaluating…")
        feedback = run_critic_chain(clean_topic, report,
                                    api_key=groq_api_key, gemini_api_key=gemini_api_key)

    _notify("Completed", 4, "Pipeline finished successfully.")

    _hr("📄  FINAL RESEARCH REPORT")
    print(report)
    _hr("🧐  CRITIC FEEDBACK")
    print(feedback)
    _hr("⚙️  MODELS USED")
    print("\n".join(agents_mod.provider_log))

    return {
        "topic": clean_topic,
        "research_data": research_data,
        "report": report,
        "feedback": feedback,
        "revisions": revisions_done,
        "providers": list(agents_mod.provider_log),
    }
