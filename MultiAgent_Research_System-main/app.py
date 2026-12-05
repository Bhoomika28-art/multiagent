import os
import streamlit as st
from dotenv import load_dotenv

import agents as agents_mod
from agents import (
    run_research_agent,
    run_writer_chain,
    run_critic_chain,
    run_revision_chain,
    verify_gemini_model,
    get_gemini_model_name,
)

load_dotenv()

# --------------------------------
# Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Multi-Agent Research System",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------
# Palette
#   Lavender (web)    #E2E1FC  – page base
#   Mauve             #D6BEFA  – soft surfaces
#   Lavender (floral) #CB94F7  – highlights
#   Amethyst          #A76EEE  – primary accent
#   Ink (text)        #2B1B55  – derived, for contrast
# --------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Sora:wght@500;600;700;800&display=swap');

:root {
    --lav: #E2E1FC;
    --mauve: #D6BEFA;
    --floral: #CB94F7;
    --amethyst: #A76EEE;
    --ink: #2B1B55;
    --ink-soft: #5E4B96;
    --deep: #7242D6;
    --glass: rgba(255, 255, 255, 0.55);
    --glass-edge: rgba(255, 255, 255, 0.85);
}

html, body, [class*="css"], .stMarkdown, p, li, label, span {
    font-family: 'DM Sans', sans-serif;
}
h1, h2, h3, h4 { font-family: 'Sora', sans-serif !important; color: var(--ink) !important; letter-spacing: -0.02em; }
p, li, label, .stMarkdown, .stCaption, [data-testid="stCaptionContainer"] { color: var(--ink); }
[data-testid="stCaptionContainer"] { color: var(--ink-soft) !important; }

/* ---------- Background: soft light with floating 3D glass shapes ---------- */
.stApp {
    background:
        radial-gradient(900px 600px at 85% -10%, rgba(203,148,247,.55), transparent 60%),
        radial-gradient(700px 500px at -5% 30%, rgba(214,190,250,.75), transparent 60%),
        radial-gradient(800px 600px at 60% 110%, rgba(167,110,238,.30), transparent 60%),
        var(--lav);
    background-attachment: fixed;
}
.stApp::before, .stApp::after {
    content: "";
    position: fixed;
    z-index: 0;
    pointer-events: none;
    border-radius: 38% 62% 55% 45% / 45% 40% 60% 55%;
    background: radial-gradient(circle at 30% 25%, rgba(255,255,255,.9), rgba(203,148,247,.55) 45%, rgba(167,110,238,.35) 100%);
    box-shadow: inset -12px -16px 36px rgba(114,66,214,.25), 0 30px 60px rgba(167,110,238,.25);
    filter: blur(.4px);
}
.stApp::before { width: 230px; height: 230px; right: 4%; bottom: 8%; animation: drift 14s ease-in-out infinite; opacity: .75; }
.stApp::after  { width: 120px; height: 120px; left: 22%; bottom: 14%; animation: drift 11s ease-in-out infinite reverse; opacity: .6; }
@keyframes drift {
    0%, 100% { transform: translate3d(0, 0, 0) rotate(0deg); }
    50%      { transform: translate3d(0, -26px, 0) rotate(12deg); }
}
.block-container { position: relative; z-index: 1; padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1200px; }

/* Keep the sidebar toggle usable, hide the rest of the chrome */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(214,190,250,.92) 0%, rgba(226,225,252,.95) 100%);
    border-right: 1px solid var(--glass-edge);
    box-shadow: 8px 0 40px rgba(167,110,238,.18);
}
.sidebar-header { font-family: 'Sora', sans-serif; font-size: 1.1rem; font-weight: 700; color: var(--ink); margin-bottom: .75rem; }

/* ---------- Hero with real 3D scene ---------- */
.hero {
    display: flex; align-items: center; justify-content: space-between; gap: 1.5rem;
    padding: 1.6rem 2rem; margin-bottom: 1.6rem;
    background: linear-gradient(135deg, rgba(255,255,255,.7), rgba(214,190,250,.55));
    border: 1px solid var(--glass-edge);
    border-radius: 28px;
    box-shadow: 0 1px 0 #fff inset, 0 24px 60px rgba(167,110,238,.28), 0 6px 0 rgba(167,110,238,.18);
    backdrop-filter: blur(14px);
}
.hero h1 { font-size: 2.7rem; line-height: 1.05; margin: 0 0 .6rem 0; font-weight: 800; }
.hero p { color: var(--ink-soft); font-size: 1.02rem; margin: 0; max-width: 46ch; }
.hero-text { flex: 1 1 auto; }

.scene { position: relative; width: 250px; height: 220px; flex: 0 0 250px; perspective: 800px; }
.cube {
    position: absolute; top: 50px; left: 70px; width: 110px; height: 110px;
    transform-style: preserve-3d; animation: spin 20s linear infinite;
}
.face {
    position: absolute; width: 110px; height: 110px; display: flex; align-items: center; justify-content: center;
    font-size: 2.3rem; border-radius: 20px;
    background: linear-gradient(145deg, rgba(255,255,255,.85), rgba(203,148,247,.6));
    border: 1px solid rgba(255,255,255,.9);
    box-shadow: inset 0 0 26px rgba(167,110,238,.4);
}
.f1 { transform: rotateY(0deg)   translateZ(55px); }
.f2 { transform: rotateY(90deg)  translateZ(55px); }
.f3 { transform: rotateY(180deg) translateZ(55px); }
.f4 { transform: rotateY(-90deg) translateZ(55px); }
.f5 { transform: rotateX(90deg)  translateZ(55px); background: linear-gradient(145deg, #fff, var(--mauve)); }
.f6 { transform: rotateX(-90deg) translateZ(55px); background: linear-gradient(145deg, var(--floral), var(--amethyst)); }
@keyframes spin {
    from { transform: rotateX(-24deg) rotateY(0deg); }
    to   { transform: rotateX(-24deg) rotateY(360deg); }
}
.cube-shadow {
    position: absolute; left: 55px; bottom: 6px; width: 140px; height: 26px; border-radius: 50%;
    background: radial-gradient(ellipse at center, rgba(114,66,214,.35), transparent 70%);
    animation: pulse 5s ease-in-out infinite;
}
@keyframes pulse { 0%,100% { transform: scale(1); opacity: .9; } 50% { transform: scale(.82); opacity: .6; } }
.orb {
    position: absolute; border-radius: 50%;
    background: radial-gradient(circle at 30% 28%, #fff 0%, var(--floral) 42%, var(--amethyst) 100%);
    box-shadow: inset -6px -8px 14px rgba(114,66,214,.45), 0 14px 24px rgba(167,110,238,.4);
}
.o1 { width: 46px; height: 46px; top: 6px;  left: 14px;  animation: bob 6s ease-in-out infinite; }
.o2 { width: 28px; height: 28px; top: 34px; right: 10px; animation: bob 7s ease-in-out infinite reverse; }
.o3 { width: 36px; height: 36px; bottom: 30px; right: 26px; animation: bob 8s ease-in-out infinite; }
@keyframes bob { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-14px); } }

/* ---------- Agent step cards (tilting 3D slabs) ---------- */
.steps { perspective: 1000px; }
.agent-card {
    display: flex; align-items: center; gap: .9rem;
    padding: .8rem 1.1rem; margin-bottom: .7rem;
    background: var(--glass); border: 1px solid var(--glass-edge); border-radius: 18px;
    box-shadow: 0 1px 0 #fff inset, 0 10px 24px rgba(167,110,238,.18), 0 4px 0 rgba(167,110,238,.15);
    transform-style: preserve-3d;
    transition: transform .25s ease, box-shadow .25s ease;
}
.agent-card:hover {
    transform: rotateX(4deg) rotateY(-5deg) translateZ(8px);
    box-shadow: 0 1px 0 #fff inset, 0 22px 36px rgba(167,110,238,.30), 0 6px 0 rgba(167,110,238,.2);
}
.agent-card.active { background: linear-gradient(135deg, rgba(255,255,255,.9), rgba(203,148,247,.55)); border-color: var(--amethyst); }
.agent-card.done { background: rgba(255,255,255,.4); }
.agent-icon {
    flex: 0 0 auto; width: 2.5rem; height: 2.5rem; display: flex; align-items: center; justify-content: center;
    font-size: 1.2rem; border-radius: 14px; color: var(--ink);
    background: linear-gradient(160deg, #fff, var(--mauve));
    box-shadow: 0 4px 0 rgba(167,110,238,.45), 0 10px 14px rgba(167,110,238,.25);
    transform: translateZ(18px);
}
.agent-card.active .agent-icon { background: linear-gradient(160deg, var(--floral), var(--amethyst)); animation: bob 1.8s ease-in-out infinite; }
.agent-card.done .agent-icon { background: linear-gradient(160deg, #9b6bea, var(--deep)); color: #fff; font-weight: 700; }
.agent-label { font-size: .95rem; font-weight: 700; color: var(--ink); }
.agent-label.muted { color: #8D7FBC; }
.agent-desc { color: var(--ink-soft); font-size: .82rem; margin-left: .5rem; }

/* ---------- Verdict + status pills ---------- */
.verdict-approved, .verdict-revision {
    display: inline-block; border-radius: 999px; padding: .4rem 1rem; margin-bottom: 1rem;
    font-size: .85rem; font-weight: 700; letter-spacing: .02em;
    box-shadow: 0 4px 0 rgba(0,0,0,.08), 0 10px 20px rgba(167,110,238,.22);
}
.verdict-approved { background: linear-gradient(160deg, #9b6bea, var(--deep)); color: #fff; }
.verdict-revision { background: linear-gradient(160deg, #fff, var(--mauve)); color: var(--ink); border: 1px solid var(--amethyst); }
.status-pill { display: inline-block; padding: .15rem .6rem; border-radius: 999px; font-size: .72rem; font-weight: 700; margin-left: .4rem; }
.status-ready   { background: var(--deep); color: #fff; }
.status-missing { background: #fff; color: var(--ink); border: 1px solid var(--amethyst); }

/* ---------- Inputs ---------- */
div[data-baseweb="input"], div[data-baseweb="select"] > div, div[data-baseweb="base-input"] {
    background: rgba(255,255,255,.75) !important; border-radius: 14px !important;
    border: 1px solid var(--glass-edge) !important;
    box-shadow: 0 1px 0 #fff inset, 0 6px 14px rgba(167,110,238,.14);
}
div[data-baseweb="input"]:focus-within { border-color: var(--amethyst) !important; box-shadow: 0 0 0 3px rgba(167,110,238,.3); }
input, textarea { color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important; }
input::placeholder { color: #8D7FBC !important; -webkit-text-fill-color: #8D7FBC !important; }
div[data-baseweb="select"] * { color: var(--ink) !important; }
ul[role="listbox"], div[data-baseweb="popover"] > div { background: #F3EFFE !important; }
li[role="option"] { color: var(--ink) !important; }
li[role="option"]:hover, li[aria-selected="true"] { background: var(--mauve) !important; }
[data-testid="stCheckbox"] label span { color: var(--ink) !important; }

/* ---------- 3D press buttons ---------- */
.stButton > button, .stDownloadButton > button {
    border-radius: 16px; font-weight: 700; color: var(--ink);
    background: linear-gradient(180deg, #fff, var(--mauve));
    border: 1px solid var(--glass-edge);
    box-shadow: 0 5px 0 rgba(167,110,238,.5), 0 14px 22px rgba(167,110,238,.25);
    transition: transform .12s ease, box-shadow .12s ease;
}
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(180deg, var(--floral), var(--amethyst)); color: #1E0F45;
    box-shadow: 0 6px 0 var(--deep), 0 16px 26px rgba(114,66,214,.35);
}
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-2px); color: var(--ink); border-color: var(--amethyst); }
.stButton > button:active, .stDownloadButton > button:active { transform: translateY(4px); box-shadow: 0 1px 0 var(--deep), 0 4px 8px rgba(114,66,214,.3); }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible { outline: 3px solid var(--deep); outline-offset: 2px; }

/* ---------- Tabs & result panels ---------- */
button[data-baseweb="tab"] { color: var(--ink-soft); font-weight: 600; }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--ink); }
div[data-baseweb="tab-highlight"] { background: var(--amethyst) !important; height: 3px; border-radius: 3px; }
div[data-baseweb="tab-panel"] {
    background: var(--glass); border: 1px solid var(--glass-edge); border-radius: 22px;
    padding: 1.4rem 1.6rem; margin-top: .8rem;
    box-shadow: 0 1px 0 #fff inset, 0 20px 44px rgba(167,110,238,.2), 0 5px 0 rgba(167,110,238,.14);
    backdrop-filter: blur(12px);
}
pre, code { background: rgba(214,190,250,.45) !important; color: var(--ink) !important; border-radius: 12px; }
[data-testid="stAlert"] { border-radius: 16px; }

.footer {
    margin-top: 3rem; padding-top: 1.2rem; border-top: 1px solid rgba(167,110,238,.3);
    color: var(--ink-soft); font-size: .8rem; text-align: center;
}

@media (max-width: 800px) {
    .scene { display: none; }
    .hero h1 { font-size: 2rem; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation: none !important; transition: none !important; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------
# Helpers
# --------------------------------

def scrub_secrets(text: str) -> str:
    """Remove any configured API key from text before it is shown on screen."""
    for secret in (os.getenv("GROQ_API_KEY", ""), os.getenv("TAVILY_API_KEY", ""),
                   os.getenv("GEMINI_API_KEY", ""), os.getenv("GOOGLE_API_KEY", "")):
        if secret and len(secret) > 6:
            text = text.replace(secret, "••••••••")
    return text


# --------------------------------
# Session State Initialization
# --------------------------------

if "research_results" not in st.session_state:
    st.session_state["research_results"] = None
if "current_stage" not in st.session_state:
    st.session_state["current_stage"] = None


# --------------------------------
# Sidebar Configuration
# --------------------------------

with st.sidebar:
    st.markdown('<div class="sidebar-header">⚙️ System Configuration</div>', unsafe_allow_html=True)

    # Keys from .env are used silently. They are never placed into an input,
    # so they can't be read from the page or the browser's dev tools.
    env_groq_key = os.getenv("GROQ_API_KEY", "").strip()
    env_tavily_key = os.getenv("TAVILY_API_KEY", "").strip()

    groq_status = (
        '<span class="status-pill status-ready">Configured</span>'
        if env_groq_key else '<span class="status-pill status-missing">Missing</span>'
    )
    st.markdown(f"**Groq API Key** {groq_status}", unsafe_allow_html=True)
    groq_api_key_input = st.text_input(
        "Groq Key Input",
        value="",
        type="password",
        placeholder="Loaded from .env — type to override" if env_groq_key else "gsk_...",
        label_visibility="collapsed",
        autocomplete="off",
    )

    tavily_status = (
        '<span class="status-pill status-ready">Configured</span>'
        if env_tavily_key else '<span class="status-pill status-missing">Missing</span>'
    )
    st.markdown(f"**Tavily API Key** {tavily_status}", unsafe_allow_html=True)
    tavily_api_key_input = st.text_input(
        "Tavily Key Input",
        value="",
        type="password",
        placeholder="Loaded from .env — type to override" if env_tavily_key else "tvly-...",
        label_visibility="collapsed",
        autocomplete="off",
    )

    env_gemini_key = (os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")).strip()
    gemini_status = (
        '<span class="status-pill status-ready">Configured</span>'
        if env_gemini_key else '<span class="status-pill status-missing">Optional</span>'
    )
    st.markdown(f"**Gemini API Key** {gemini_status}", unsafe_allow_html=True)
    gemini_api_key_input = st.text_input(
        "Gemini Key Input",
        value="",
        type="password",
        placeholder="Loaded from .env — type to override" if env_gemini_key else "AIza...",
        label_visibility="collapsed",
        autocomplete="off",
    )

    # A typed key wins; otherwise fall back to the .env key
    active_groq_key = groq_api_key_input.strip() or env_groq_key
    active_tavily_key = tavily_api_key_input.strip() or env_tavily_key
    active_gemini_key = gemini_api_key_input.strip() or env_gemini_key

    if active_groq_key:
        os.environ["GROQ_API_KEY"] = active_groq_key
    if active_tavily_key:
        os.environ["TAVILY_API_KEY"] = active_tavily_key
    if active_gemini_key:
        os.environ["GEMINI_API_KEY"] = active_gemini_key

    st.markdown("---")
    st.markdown("**LLM Model Selection**")
    available_models = [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
    ]
    current_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    default_idx = available_models.index(current_model) if current_model in available_models else 0
    selected_model = st.selectbox(
        "Groq Model",
        options=available_models,
        index=default_idx,
        label_visibility="collapsed",
    )
    os.environ["GROQ_MODEL"] = selected_model

    st.markdown("---")
    st.markdown("**Gemini (writer, critic, revision)**")
    st.caption(f"Free-tier model: `{get_gemini_model_name()}`. Groq is used only for research and as a fallback.")
    if st.button("Verify Gemini model", width="stretch", disabled=not active_gemini_key):
        with st.spinner("Checking Gemini..."):
            ok, msg = verify_gemini_model(active_gemini_key)
        (st.success if ok else st.error)(msg)

    st.markdown("---")
    st.markdown("**Research mode**")
    research_mode_label = st.radio(
        "Research mode",
        options=["Economy (agent, 2 searches max)", "Light (1 search, no agent)"],
        index=0,
        label_visibility="collapsed",
        help="Light mode uses 1 Tavily credit and no Groq tokens for research; "
             "the raw results go straight to the writer.",
    )
    research_mode = "light" if research_mode_label.startswith("Light") else "economy"

    st.markdown("---")
    enable_revision = st.checkbox(
        "Enable Critic Revision Loop",
        value=True,
        help="If the Critic notes deficiencies, automatically triggers a writer revision pass.",
    )

    if st.session_state["research_results"] is not None:
        st.markdown("---")
        if st.button("🗑️ Clear Results", width="stretch"):
            st.session_state["research_results"] = None
            st.session_state["current_stage"] = None
            st.rerun()


# --------------------------------
# Hero Header (with rotating 3D cube)
# --------------------------------

HERO_HTML = (
    '<div class="hero">'
    '<div class="hero-text">'
    '<h1>Multi-Agent Research System</h1>'
    '<p>Four AI agents work in sequence: they research the web, draft a report, '
    'review it, and revise it.</p>'
    '</div>'
    '<div class="scene" aria-hidden="true">'
    '<div class="cube">'
    '<div class="face f1">🔍</div><div class="face f2">✍️</div>'
    '<div class="face f3">🧐</div><div class="face f4">🔄</div>'
    '<div class="face f5"></div><div class="face f6"></div>'
    '</div>'
    '<div class="cube-shadow"></div>'
    '<span class="orb o1"></span><span class="orb o2"></span><span class="orb o3"></span>'
    '</div>'
    '</div>'
)
st.markdown(HERO_HTML, unsafe_allow_html=True)


# --------------------------------
# Input Bar
# --------------------------------

col1, col2 = st.columns([5, 1], vertical_alignment="bottom")

with col1:
    topic = st.text_input(
        "Research topic",
        placeholder="e.g., Quantum computing advances in cryptography and post-quantum standards",
        label_visibility="collapsed",
    )

with col2:
    start_research = st.button("Run pipeline", type="primary", width="stretch")

st.markdown("<div style='margin-bottom:1.25rem'></div>", unsafe_allow_html=True)


# --------------------------------
# Step Indicators Renderer
# --------------------------------

def render_steps(placeholder, active_step: int, done_steps: set):
    steps = [
        ("🔍", "Research Agent", "Gathers live web sources"),
        ("✍️", "Writer Agent", "Drafts the 8-section report"),
        ("🧐", "Critic Agent", "Peer-reviews the draft"),
        ("🔄", "Revision Agent", "Fixes the reviewer's points"),
    ]

    parts = ['<div class="steps">']
    for i, (icon, name, desc) in enumerate(steps):
        if i == 3 and not enable_revision and i not in done_steps and i != active_step:
            continue

        if i in done_steps:
            cls, display_icon, label_cls = "done", "✓", "agent-label"
        elif i == active_step:
            cls, display_icon, label_cls = "active", icon, "agent-label"
        else:
            cls, display_icon, label_cls = "", icon, "agent-label muted"

        parts.append(
            f'<div class="agent-card {cls}">'
            f'<span class="agent-icon">{display_icon}</span>'
            f'<div><span class="{label_cls}">{name}</span>'
            f'<span class="agent-desc">{desc}</span></div>'
            f'</div>'
        )
    parts.append('</div>')
    placeholder.markdown("".join(parts), unsafe_allow_html=True)


# --------------------------------
# Pipeline Execution
# --------------------------------

if start_research:
    clean_topic = topic.strip()
    if not clean_topic:
        st.warning("Enter a research topic to continue.")
    elif not active_groq_key:
        st.error("A Groq API key is required. Add it in the sidebar or in your .env file.")
    else:
        step_placeholder = st.empty()
        done_steps = set()

        try:
            agents_mod.reset_provider_log()
            render_steps(step_placeholder, active_step=0, done_steps=done_steps)
            with st.spinner("Research Agent is finding and reading sources..."):
                research_data = run_research_agent(
                    clean_topic, api_key=active_groq_key, mode=research_mode
                )
            done_steps.add(0)

            render_steps(step_placeholder, active_step=1, done_steps=done_steps)
            with st.spinner("Writer Agent is drafting the report..."):
                report = run_writer_chain(
                    clean_topic, research_data,
                    api_key=active_groq_key, gemini_api_key=active_gemini_key,
                )
            done_steps.add(1)

            render_steps(step_placeholder, active_step=2, done_steps=done_steps)
            with st.spinner("Critic Agent is reviewing the draft..."):
                feedback = run_critic_chain(
                    clean_topic, report,
                    api_key=active_groq_key, gemini_api_key=active_gemini_key,
                )
            done_steps.add(2)

            revisions_performed = 0
            if enable_revision and "NEEDS REVISION" in feedback.upper():
                render_steps(step_placeholder, active_step=3, done_steps=done_steps)
                with st.spinner("Writer Agent is revising based on the review..."):
                    report = run_revision_chain(
                        clean_topic, report, feedback, research_data,
                        api_key=active_groq_key, gemini_api_key=active_gemini_key,
                    )
                    revisions_performed += 1
                done_steps.add(3)

                feedback = run_critic_chain(
                    clean_topic, report,
                    api_key=active_groq_key, gemini_api_key=active_gemini_key,
                )

            render_steps(step_placeholder, active_step=-1, done_steps=done_steps)

            st.session_state["research_results"] = {
                "topic": clean_topic,
                "research_data": research_data,
                "report": report,
                "feedback": feedback,
                "revisions": revisions_performed,
                "providers": list(agents_mod.provider_log),
            }

            st.success("Pipeline complete. Your report is ready below.")

        except Exception as e:
            # Scrub so a key can never leak through an error message
            st.error(f"Execution error: {scrub_secrets(str(e))}")
            st.info("Check that your Groq key is valid and has quota, and that a Tavily key is set for web search.")


# --------------------------------
# Results Display
# --------------------------------

results = st.session_state.get("research_results")

if results:
    st.markdown("<div style='margin-top:1.5rem'></div>", unsafe_allow_html=True)

    tab_report, tab_feedback, tab_data = st.tabs([
        "📄  Final Report",
        "🧐  Peer Review & Verdict",
        "🔍  Research Data & Sources",
    ])

    with tab_report:
        col_meta, col_dl = st.columns([4, 1])
        with col_meta:
            word_count = len(results["report"].split())
            st.caption(f"Topic: **{results['topic']}** | ~{word_count} words | Revisions: {results.get('revisions', 0)}")
            if results.get("providers"):
                st.caption("Models used: " + " · ".join(results["providers"]))
            skipped = [p for p in results.get("providers", []) if "Gemini" in p and ("FAILED" in p or "not set" in p)]
            if skipped:
                st.warning("Gemini was not used for some steps, so Groq handled them:\n\n" + "\n".join(f"- {p}" for p in skipped))
        with col_dl:
            st.download_button(
                label="📥 Download Markdown",
                data=results["report"],
                file_name=f"{results['topic'][:30].replace(' ', '_').lower()}_report.md",
                mime="text/markdown",
                width="stretch",
            )

        st.markdown(results["report"])

    with tab_feedback:
        feedback_text = results["feedback"]
        upper = feedback_text.upper()
        # Check the revision verdict first so "NOT APPROVED" style text can't flip it
        if "NEEDS REVISION" in upper:
            st.markdown('<span class="verdict-revision">⚠ Verdict: needs revision</span>', unsafe_allow_html=True)
        elif "APPROVED" in upper:
            st.markdown('<span class="verdict-approved">✓ Verdict: approved</span>', unsafe_allow_html=True)

        st.markdown(feedback_text)

    with tab_data:
        st.caption("Research notes, source citations, and page digests:")
        st.markdown(f"```text\n{results['research_data']}\n```")


# --------------------------------
# Footer
# --------------------------------

st.markdown(
    '<div class="footer">Built with LangChain · LangGraph · Groq · Tavily Search · Streamlit</div>',
    unsafe_allow_html=True,
)
