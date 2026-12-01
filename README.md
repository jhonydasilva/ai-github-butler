# AI GitHub Butler

One question. Real evidence. A concise answer with commit-pinned citations.

**Stack:** Python 3.11, Streamlit, LangChain LCEL, ChromaDB, `text-embedding-3-small`, OpenAI Chat.

## Run locally

In Windows PowerShell, from this directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Without an API key, the app runs a labeled local preview with curated real excerpts. No LLM calls are made. To enable RAG, copy `.env.example` to `.env`, set `OPENAI_API_KEY`, and restart. The index is created automatically, or run `.\.venv\Scripts\python.exe ingest.py` first.

Open `http://localhost:8501/?q=stack&lang=en` to test a preselected question.

## Data and architecture

`knowledge/` contains two actual public README snapshots from `jhonydasilva`, pinned to commits. Private projects are excluded.

Each export begins with `<!-- source: {"repo":"OWNER/REPO","file":"README.md","ref":"FULL_40_CHAR_COMMIT_SHA"} -->` on its own line, followed by the complete original content without changes. Repeat for other files in the same repository. Only include public, approved, non-sensitive content.

The index uses 500-token chunks with 50-token overlap and local Chroma persistence. LCEL retrieves up to six chunks, requests structured extractive output and verifies each quote against the retrieved content. A maximum of four excerpts is shown, each with a real line-level citation. Exact quotation validation does not guarantee semantic relevance or the truth of the underlying documentation. Unsupported queries may be declined. Excerpts remain in their original language.

## Deployment

Hugging Face deprecated its native Streamlit SDK. Use the official Streamlit template (Docker SDK) if a hosting-only Docker configuration is acceptable. Preserve the template's Dockerfile and YAML metadata; no Dockerfile is included in this MVP. Set Python 3.11 in the hosting template and configure `OPENAI_API_KEY` in Space Settings > Variables and secrets. Streamlit must bind to `0.0.0.0:7860` (or the template's declared port).

Official guide: https://huggingface.co/docs/hub/spaces-sdks-streamlit

For strictly Docker-free deployment, use Streamlit Community Cloud: https://share.streamlit.io/ . Select the repository, branch, `app.py`, Python 3.11, and configure the API secret. Replace the README demo domain with the deployed app domain. Never commit `.env` or API credentials.

## Evaluation

Target: 30 recruiter questions, 93% accuracy, 1.2s median latency. These are **unmeasured targets**, not results. Manually score 30 representative questions for relevance and evidence, and record actual latencies, separating cold starts and cached requests. Change both profile READMEs and app footer only after measuring.

## Scope

No FastAPI, external database, CI, replay harness or project Dockerfile. Public unrestricted deployment consumes the owner's API credits; monitor usage and set project limits/alerts. Cache reduces repeated preset calls, but is not a hard rate limit. For additional guidance see `MANUAL-DE-INSTRUCOES.md` in the distribution root.
