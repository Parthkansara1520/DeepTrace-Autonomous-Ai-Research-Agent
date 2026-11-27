# DeepTrace: 100% Local AI Autonomous Research Agent

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![Local LLM: Ollama](https://img.shields.io/badge/Local%20LLM-Ollama%20(gemma3%3A4b)-purple.svg)](https://ollama.com/)
[![Search: DuckDuckGo](https://img.shields.io/badge/Search-DuckDuckGo%20(Free)-green.svg)](https://duckduckgo.com/)
[![Orchestration: LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![UI: Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)
[![Zero API Keys](https://img.shields.io/badge/API%20Keys-Zero%20Required-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An industrial-grade, **100% local and private** autonomous multi-agent research system that investigates complex technical inquiries, searches and deep-scrapes the live web with **DuckDuckGo**, extracts and audits factual claims with **local Ollama (`gemma3:4b`)**, resolves evidentiary gaps, and produces publication-quality research reports in **Markdown** and **PDF** with **deterministic citation audits**—**requiring ZERO cloud API keys**.

---

## 🔒 100% Local & Free Architecture

- **Zero Cloud API Keys**: No Google Gemini, OpenAI, or Tavily keys required. Completely free and private.
- **Local LLM Inference**: Runs entirely on your local machine using **Ollama** with the efficient, high-performance **`gemma3:4b`** model (or any local model such as `llama3.2:3b`, `mistral`, `qwen2.5:7b`).
- **Resilient Structured Output**: Features an automated dual-pass structured output extractor (`with_structured_output` + regex JSON parsing + validation retries) so local model formatting quirks never crash the pipeline.
- **Free Web Research**: Uses **DuckDuckGo Search (`ddgs`)** with polite request pacing, URL normalization, domain extraction, and concurrent **BeautifulSoup4** body scraping (capped at `2000` chars per source to ensure rapid local inference).
- **Deterministic Citation Verification**: Mathematically validates every in-text citation (`[1]`, `[2]`, `[1, 3]`) against harvested bibliographies to eliminate hallucinations.
- **Dual Export & Interactive Dashboard**: Generates timestamped Markdown (`.md`) reports and academic PDFs (`fpdf2` with Latin-1 encoding protection), plus a full **Streamlit web application** with live execution streaming.

---

## 🏗️ System Architecture & Workflow

DeepTrace orchestrates four specialized agent nodes in a cyclic **LangGraph `StateGraph`**:

```mermaid
flowchart TD
    START([START]) --> Planner[Planner Node\nOllama: gemma3:4b\nStructured: ResearchPlan]
    Planner --> Researcher[Researcher Node\nDuckDuckGo Search + BS4 Scraper\nURL Dedup & Sequential IDs]
    Researcher --> Critic[Critic Node\nOllama: gemma3:4b\nStructured: FactCheckResult]
    
    Critic -->|has_major_gaps == True & revision_count < 1| Researcher
    Critic -->|has_major_gaps == False OR revision_count >= 1| Writer[Writer Node\nOllama: gemma3:4b\nAcademic Markdown Synthesis]
    
    Writer --> END([END\nOutputs Markdown & PDF Reports])
```

### Agent Roles & Specifications

| Agent | Core Tool / Model | Input State | Output / State Update |
| :--- | :--- | :--- | :--- |
| **Planner** | `ChatOllama` (`gemma3:4b`) | `topic`, `critique_feedback` | `sub_questions`, `search_queries`, `revision_count = 0` |
| **Researcher** | `DDGS` + `BeautifulSoup4` | `search_queries`, `raw_sources` | Merged unique `raw_sources` with sequential IDs (`1, 2, 3...`) and deep page text |
| **Critic** | `ChatOllama` (`gemma3:4b`) | `sub_questions`, `raw_sources` | `verified_facts`, `critique_feedback`, `critique_has_major_gaps`, `follow_up_queries` |
| **Writer** | `ChatOllama` (`gemma3:4b`) | `topic`, `verified_facts`, `raw_sources` | `final_report` (Markdown) and structured `references` |

---

## 📁 Project Folder Structure

```text
D:\AI_Research_Agent\
│
├── agents/                       # Multi-agent schemas, prompts, and execution nodes
│   ├── __init__.py               # Package exports
│   ├── schemas.py                # Strict Pydantic v2 output models (ResearchPlan, FactCheckResult)
│   ├── prompts.py                # System prompts & dynamic formatting helpers
│   └── nodes.py                  # LangGraph node functions with resilient JSON extraction
│
├── tools/                        # Search & scraping tools
│   ├── __init__.py               # Package exports
│   ├── search_tool.py            # DuckDuckGo Search (DDGS) with polite delays & URL dedup
│   ├── scraper.py                # BeautifulSoup deep page scraper (capped at 2000 chars)
│   └── scrape_tool.py            # Backward-compatible scraping wrapper
│
├── utils/                        # Verification & document exporters
│   ├── __init__.py               # Package exports
│   └── exporter.py               # verify_citations(), save_markdown_report(), export_report_to_pdf()
│
├── outputs/                      # Generated research reports (.md and .pdf)
│   └── .gitkeep
│
├── app.py                        # Streamlit web application with live Ollama health check
├── main.py                       # Command-line interface (CLI) entry point
├── config.py                     # Centralized settings dataclass (Ollama URL, model, limits)
├── graph.py                      # LangGraph StateGraph topology & conditional router
├── state.py                      # TypedDict research state schema (ResearchState)
├── requirements.txt              # Pinned, tested dependencies for Python 3.10
├── .env.example                  # Environment configuration template
└── README.md                     # Documentation
```

---

## 🚀 Quickstart & Setup Guide (Windows)

### 1. Install & Prepare Ollama
1. Download and install Ollama from [ollama.com](https://ollama.com/download).
2. Open your terminal and pull the `gemma3:4b` model:
   ```cmd
   ollama pull gemma3:4b
   ```
3. Verify Ollama is running:
   ```cmd
   ollama list
   ```

---

### 2. Setup Python Virtual Environment
Navigate to your project directory in Windows Command Prompt (`cmd`):

```cmd
:: 1. Navigate to project root
cd /d "D:\AI_Research_Agent"

:: 2. Create Python 3.10 virtual environment
python -m venv .venv

:: 3. Activate the virtual environment
.venv\Scripts\activate.bat

:: 4. Upgrade pip and install all local dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

### 3. Configure Local Settings (Optional)
A `.env` file is completely optional since default settings run locally out of the box. If you wish to customize port or model:
```cmd
copy .env.example .env
```
Default configuration inside `config.py`:
- `OLLAMA_BASE_URL`: `http://localhost:11434`
- `OLLAMA_MODEL`: `gemma3:4b`
- `MAX_RESULTS_PER_QUERY`: `3`
- `MAX_CHARS_PER_SOURCE`: `2000`
- `MAX_REVISIONS`: `1`

---

## 💻 Running the Application

### Option A: Streamlit Interactive Web App (Recommended)
Launch the modern web dashboard featuring live Ollama health monitoring, agent streaming, fact-check inspector, and PDF downloads:

```cmd
streamlit run app.py
```
Open your browser at **`http://localhost:8501`**.

---

### Option B: Command-Line Interface (`main.py`)
Run autonomous research runs directly in your terminal:

```cmd
:: Basic research run with local gemma3:4b
python main.py --topic "Advancements in Small Language Models (SLMs) and On-Device Edge AI in 2025-2026"

:: Custom local model or revision limit
python main.py --topic "Quantum Error Correction: Surface vs LDPC Codes" --model gemma3:4b --max-revisions 1

:: Specify custom output directory
python main.py --topic "DeepSeek-R1 Architecture: Pure RL vs SFT" --output-dir "outputs"
```

#### CLI Options:
| Argument | Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--topic` | `-t` | `str` | *Required* | Research subject or technical question |
| `--model` | `-m` | `str` | `gemma3:4b` | Local Ollama model identifier |
| `--max-revisions` | `-r` | `int` | `1` | Max reflection loops allowed upon gap detection |
| `--output-dir` | `-o` | `str` | `outputs` | Target folder to store generated `.md` and `.pdf` files |

---

## 🛡️ Deterministic Citation Verification

Unlike standard LLMs that generate unverifiable footnotes, DeepTrace applies programmatic post-generation verification:

1. **Regex Extraction**: Extracts all bracketed citations (`[1]`, `[2]`, `[1, 3]`).
2. **Catalog Audit**: Maps extracted IDs against the `references` list accumulated during research.
3. **Discrepancy Reporting**:
   - **Invalid (Hallucinated) Citations**: Cited in text but never harvested.
   - **Unused Citations**: Gathered by the researcher but omitted in synthesis.
   - **Integrity Status**: Emits a `[PASSED]` status only when zero invalid citations exist.

---

## 🔧 Troubleshooting & Engineering Notes

- **Ollama Connection**: If you see `Ollama Server Offline`, ensure Ollama is running in background or start it manually by typing `ollama serve` in a separate command window.
- **Model Switching**: Any model supported by your Ollama installation can be used (e.g. `llama3.2:3b`, `qwen2.5:7b`, `mistral`). Simply type the model name in the Streamlit sidebar or pass `--model <name>`.
- **DuckDuckGo Rate Limits**: DuckDuckGo search requests include polite 0.5-second pauses between queries and graceful exception handling.
- **Fast Local Execution**: Webpage text is automatically truncated to `2000` characters per source (`settings.max_chars_per_source`) to prevent context window saturation and maintain high inference speeds on local hardware.

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for details.
