# 🔬 Multi-Agent Research System

An autonomous, collaborative multi-agent research pipeline powered by **LangChain**, **LangGraph**, **Groq (Llama 3.3)**, **Tavily Search**, and **Streamlit**.

The system coordinates specialized AI agents that research, draft, peer-review, and revise comprehensive academic and technical research reports.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    User([User Topic Input]) --> ResearchAgent[🔍 Research Agent\nLangGraph + Tavily Search + Web Scraper]
    ResearchAgent --> RawData[Empirical Research Data & Sources]
    RawData --> WriterChain[✍️ Writer Agent\nStructured 8-Section Academic Paper]
    WriterChain --> DraftReport[Initial Research Report]
    DraftReport --> CriticChain[🧐 Critic Agent\nPeer Review & Evaluation]
    CriticChain --> Verdict{Verdict}
    Verdict -- "NEEDS REVISION" --> RevisionAgent[🔄 Revision Agent\nAddresses Critic Feedback]
    RevisionAgent --> DraftReport
    Verdict -- "APPROVED" --> FinalReport[📄 Final Polished Research Report]
```

### The Agent Team:
1. **🔍 Research Agent**: Uses Tavily Search API and resilient HTML web scrapers to gather facts, empirical statistics, diverse viewpoints, and source citations.
2. **✍️ Writer Agent**: Synthesizes the raw intelligence into a structured 8-section report:
   - Executive Summary
   - Introduction & Background
   - Key Findings & Empirical Data
   - In-Depth Analysis
   - Challenges, Limitations & Criticisms
   - Future Outlook & Implications
   - Conclusion
   - References & Source URLs
3. **🧐 Critic Agent**: Acts as an unyielding academic peer reviewer, checking factual grounding, depth, logical cohesion, and formatting. Outputs actionable critique and a verdict (`APPROVED` or `NEEDS REVISION`).
4. **🔄 Revision Agent**: When critique requires improvements, the writer executes a targeted revision pass directly addressing the gaps before finalization.

---

## 🚀 Quick Start

### 1. Prerequisites & Environment Setup

Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys

Create a `.env` file in the project folder (or copy from `.env.example`):
```bash
cp .env.example .env
```

Add your API keys:
- **Groq API Key**: Get a free API key at [console.groq.com](https://console.groq.com/keys)
- **Tavily API Key**: Get a free search API key at [app.tavily.com](https://app.tavily.com)

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
TAVILY_API_KEY=tvly-your_tavily_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

*(Note: API keys can also be configured dynamically right in the Streamlit UI sidebar!)*

---

## 🖥️ Usage

### Web Interface (Streamlit)
Launch the interactive web application:
```bash
streamlit run MultiAgent_Research_System-main/app.py
```
Or from within the `MultiAgent_Research_System-main` directory:
```bash
streamlit run app.py
```

Features:
- Real-time agent progress cards
- Live model selector (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `deepseek-r1-distill-llama-70b`, etc.)
- Sidebar API key status & inputs
- Tabbed view: Final Report, Peer Review & Verdict, Raw Research Data
- One-click Markdown export (`.md`)
- Session persistence (results stay visible across tab switching & downloads)

### Command-Line Interface (CLI)
Run directly in your terminal:
```bash
python MultiAgent_Research_System-main/main.py
```
Or:
```bash
python main.py
```

---

## 📁 Repository Structure

```
multiagent/
├── MultiAgent_Research_System-main/
│   ├── agents.py           # Agent definitions (Research, Writer, Critic, Revision)
│   ├── app.py              # Streamlit Web UI application
│   ├── main.py             # CLI application entrypoint
│   ├── pipeline.py         # Orchestration pipeline and revision loop
│   ├── tools.py            # Tavily Search and Web Scraping tools
│   ├── requirements.txt    # Project dependencies
│   ├── .env.example        # Environment variable template
│   └── .gitignore          # Git exclusion rules
├── requirements.txt        # Root requirements
├── .env.example            # Root environment template
└── README.md               # Project documentation
```
