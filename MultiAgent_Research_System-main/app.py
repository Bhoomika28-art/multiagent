import os
import streamlit as st
from dotenv import load_dotenv

from agents import (
    run_research_agent,
    run_writer_chain,
    run_critic_chain,
    run_revision_chain
)

# Load existing environment variables
load_dotenv()

# --------------------------------
# Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Multi-Agent Research System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------
# Custom CSS
# --------------------------------

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=DM+Serif+Display&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Dark background */
    .stApp {
        background-color: #0f1117;
    }

    /* Header */
    .hero {
        padding: 1.5rem 0 1.2rem 0;
        border-bottom: 1px solid #1e2130;
        margin-bottom: 1.5rem;
    }
    .hero h1 {
        font-family: 'DM Serif Display', serif;
        font-size: 2.5rem;
        color: #e8eaf0;
        letter-spacing: -0.5px;
        margin-bottom: 0.3rem;
    }
    .hero p {
        color: #8b92a5;
        font-size: 1rem;
        margin: 0;
    }

    /* Agent step cards */
    .agent-card {
        background: #161b2e;
        border: 1px solid #1e2745;
        border-radius: 10px;
        padding: 0.85rem 1.15rem;
        margin-bottom: 0.6rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
        transition: all 0.2s ease-in-out;
    }
    .agent-card.active {
        border-color: #3b5bdb;
        background: #111a35;
        box-shadow: 0 0 12px rgba(59, 91, 219, 0.25);
    }
    .agent-card.done {
        border-color: #1a3a2a;
        background: #0f1f18;
    }
    .agent-icon {
        font-size: 1.25rem;
        width: 1.8rem;
        text-align: center;
    }
    .agent-label {
        font-size: 0.9rem;
        font-weight: 500;
        color: #c5cae0;
    }
    .agent-label.muted {
        color: #4b526d;
    }

    /* Verdict badge */
    .verdict-approved {
        display: inline-block;
        background: #0f2d1f;
        color: #4ade80;
        border: 1px solid #166534;
        border-radius: 6px;
        padding: 0.35rem 0.9rem;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 1rem;
        letter-spacing: 0.3px;
    }
    .verdict-revision {
        display: inline-block;
        background: #2d1f00;
        color: #fbbf24;
        border: 1px solid #92400e;
        border-radius: 6px;
        padding: 0.35rem 0.9rem;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 1rem;
        letter-spacing: 0.3px;
    }

    /* Output block */
    .output-block {
        background: #161b2e;
        border: 1px solid #1e2745;
        border-radius: 10px;
        padding: 1.25rem;
        line-height: 1.7;
        color: #c5cae0;
        font-size: 0.92rem;
        white-space: pre-wrap;
        word-wrap: break-word;
    }

    /* Status badge pill */
    .status-pill {
        display: inline-block;
        padding: 0.2rem 0.55rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-left: 0.4rem;
    }
    .status-ready {
        background: #0f2d1f;
        color: #4ade80;
        border: 1px solid #166534;
    }
    .status-missing {
        background: #361717;
        color: #f87171;
        border: 1px solid #7f1d1d;
    }

    /* Sidebar headers */
    .sidebar-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #e8eaf0;
        margin-bottom: 0.75rem;
    }

    /* Hide default streamlit elements */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
</style>
""", unsafe_allow_html=True)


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

    # Groq Key
    env_groq_key = os.getenv("GROQ_API_KEY", "")
    groq_status = '<span class="status-pill status-ready">Configured</span>' if env_groq_key else '<span class="status-pill status-missing">Missing</span>'
    st.markdown(f"**Groq API Key** {groq_status}", unsafe_allow_html=True)
    groq_api_key_input = st.text_input(
        "Groq Key Input",
        value=env_groq_key,
        type="password",
        placeholder="gsk_...",
        label_visibility="collapsed"
    )

    # Tavily Key
    env_tavily_key = os.getenv("TAVILY_API_KEY", "")
    tavily_status = '<span class="status-pill status-ready">Configured</span>' if env_tavily_key else '<span class="status-pill status-missing">Missing</span>'
    st.markdown(f"**Tavily API Key** {tavily_status}", unsafe_allow_html=True)
    tavily_api_key_input = st.text_input(
        "Tavily Key Input",
        value=env_tavily_key,
        type="password",
        placeholder="tvly-...",
        label_visibility="collapsed"
    )

    # Effective keys
    active_groq_key = groq_api_key_input.strip() if groq_api_key_input else env_groq_key
    active_tavily_key = tavily_api_key_input.strip() if tavily_api_key_input else env_tavily_key

    # Save keys into os.environ for tools and agents
    if active_groq_key:
        os.environ["GROQ_API_KEY"] = active_groq_key
    if active_tavily_key:
        os.environ["TAVILY_API_KEY"] = active_tavily_key

    st.markdown("---")
    st.markdown("**LLM Model Selection**")
    available_models = [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "deepseek-r1-distill-llama-70b",
        "mixtral-8x7b-32768"
    ]
    current_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    default_idx = available_models.index(current_model) if current_model in available_models else 0
    selected_model = st.selectbox(
        "Groq Model",
        options=available_models,
        index=default_idx,
        label_visibility="collapsed"
    )
    os.environ["GROQ_MODEL"] = selected_model

    st.markdown("---")
    enable_revision = st.checkbox(
        "Enable Critic Revision Loop",
        value=True,
        help="If the Critic notes deficiencies, automatically triggers a writer revision pass."
    )

    if st.session_state["research_results"] is not None:
        st.markdown("---")
        if st.button("🗑️ Clear Results", use_container_width=True):
            st.session_state["research_results"] = None
            st.session_state["current_stage"] = None
            st.rerun()


# --------------------------------
# Hero Header
# --------------------------------

st.markdown("""
<div class="hero">
    <h1>Multi-Agent Research System</h1>
    <p>Autonomous AI agents collaborating in sequence: Web Research, Report Drafting, and Peer Review.</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------
# Input Bar
# --------------------------------

col1, col2 = st.columns([5, 1], vertical_alignment="bottom")

with col1:
    topic = st.text_input(
        "Research topic",
        placeholder="e.g., Quantum Computing advances in Cryptography and post-quantum standards",
        label_visibility="collapsed"
    )

with col2:
    start_research = st.button(
        "Run Pipeline →",
        type="primary",
        use_container_width=True
    )

st.markdown("<div style='margin-bottom:1.25rem'></div>", unsafe_allow_html=True)


# --------------------------------
# Step Indicators Renderer
# --------------------------------

def render_steps(placeholder, active_step: int, done_steps: set):
    steps = [
        ("🔍", "Research Agent", "Gathering live web intelligence & scraping sources"),
        ("✍️", "Writer Agent", "Structuring and drafting comprehensive 8-section report"),
        ("🧐", "Critic Agent", "Performing rigorous academic peer review"),
        ("🔄", "Revision Agent", "Polishing report to address reviewer feedback"),
    ]

    html = ""
    for i, (icon, name, desc) in enumerate(steps):
        # Skip revision step if not enabled or not reached
        if i == 3 and not enable_revision and i not in done_steps and i != active_step:
            continue

        if i in done_steps:
            cls = "done"
            display_icon = "✓"
            label_cls = "agent-label"
        elif i == active_step:
            cls = "active"
            display_icon = icon
            label_cls = "agent-label"
        else:
            cls = ""
            display_icon = icon
            label_cls = "agent-label muted"

        html += f"""
        <div class="agent-card {cls}">
            <span class="agent-icon">{display_icon}</span>
            <div>
                <span class="{label_cls}">{name}</span>
                <span style="color:#6b7280; font-size:0.8rem; margin-left:0.5rem;">— {desc}</span>
            </div>
        </div>"""

    placeholder.markdown(html, unsafe_allow_html=True)


# --------------------------------
# Pipeline Execution
# --------------------------------

if start_research:
    clean_topic = topic.strip()
    if not clean_topic:
        st.warning("⚠️ Please enter a research topic to proceed.")
    elif not active_groq_key:
        st.error("⚠️ Groq API key is required. Please enter it in the sidebar or add it to your .env file.")
    else:
        step_placeholder = st.empty()
        done_steps = set()

        try:
            # Step 1: Research Agent
            render_steps(step_placeholder, active_step=0, done_steps=done_steps)
            with st.spinner("Research Agent is discovering and scraping relevant sources..."):
                research_data = run_research_agent(clean_topic, api_key=active_groq_key)
            done_steps.add(0)

            # Step 2: Writer Chain
            render_steps(step_placeholder, active_step=1, done_steps=done_steps)
            with st.spinner("Writer Agent is composing the structured research paper..."):
                report = run_writer_chain(clean_topic, research_data, api_key=active_groq_key)
            done_steps.add(1)

            # Step 3: Critic Chain
            render_steps(step_placeholder, active_step=2, done_steps=done_steps)
            with st.spinner("Critic Agent is conducting strict peer evaluation..."):
                feedback = run_critic_chain(clean_topic, report, api_key=active_groq_key)
            done_steps.add(2)

            # Step 4: Optional Revision Loop
            revisions_performed = 0
            if enable_revision and "NEEDS REVISION" in feedback.upper():
                render_steps(step_placeholder, active_step=3, done_steps=done_steps)
                with st.spinner("Writer Agent is revising the report based on reviewer comments..."):
                    report = run_revision_chain(
                        clean_topic,
                        report,
                        feedback,
                        research_data,
                        api_key=active_groq_key
                    )
                    revisions_performed += 1
                done_steps.add(3)

                # Re-evaluate
                feedback = run_critic_chain(clean_topic, report, api_key=active_groq_key)

            # Mark all complete
            render_steps(step_placeholder, active_step=-1, done_steps=done_steps)

            # Save state so outputs persist across reruns/downloads!
            st.session_state["research_results"] = {
                "topic": clean_topic,
                "research_data": research_data,
                "report": report,
                "feedback": feedback,
                "revisions": revisions_performed
            }

            st.success("🎉 Research Pipeline completed successfully!")

        except Exception as e:
            st.error(f"Execution Error: {str(e)}")
            st.info("Ensure your Groq API key is valid and has active quota, and Tavily key is configured for web search.")


# --------------------------------
# Results Display (Persistent from Session State)
# --------------------------------

results = st.session_state.get("research_results")

if results:
    st.markdown("<div style='margin-top:1.5rem'></div>", unsafe_allow_html=True)

    tab_report, tab_feedback, tab_data = st.tabs([
        "📄  Final Report",
        "🧐  Peer Review & Verdict",
        "🔍  Research Data & Sources"
    ])

    with tab_report:
        # Action bar
        col_meta, col_dl = st.columns([4, 1])
        with col_meta:
            word_count = len(results["report"].split())
            st.caption(f"Topic: **{results['topic']}** | Word Count: ~{word_count} words | Revisions: {results.get('revisions', 0)}")
        with col_dl:
            st.download_button(
                label="📥 Download Markdown",
                data=results["report"],
                file_name=f"{results['topic'][:30].replace(' ', '_').lower()}_report.md",
                mime="text/markdown",
                use_container_width=True
            )

        st.markdown(results["report"])

    with tab_feedback:
        feedback_text = results["feedback"]
        if "APPROVED" in feedback_text.upper():
            st.markdown(
                '<span class="verdict-approved">✓ VERDICT: APPROVED</span>',
                unsafe_allow_html=True
            )
        elif "NEEDS REVISION" in feedback_text.upper():
            st.markdown(
                '<span class="verdict-revision">⚠ VERDICT: NEEDS REVISION</span>',
                unsafe_allow_html=True
            )

        st.markdown(feedback_text)

    with tab_data:
        st.caption("Extracted research notes, source citations, and webpage digests:")
        st.markdown(f"```text\n{results['research_data']}\n```")


# --------------------------------
# Footer
# --------------------------------

st.markdown("""
<div style="margin-top:3.5rem; padding-top:1.2rem; border-top:1px solid #1e2130;
     color:#4b526d; font-size:0.8rem; text-align:center;">
    Built with LangChain · LangGraph · Groq (Llama 3.3) · Tavily Search · Streamlit
</div>
""", unsafe_allow_html=True)
