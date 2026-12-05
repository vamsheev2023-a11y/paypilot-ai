# PayPilot AI – Intelligent SAP HCM US Payroll Assistant

PayPilot AI is an enterprise-style Agentic AI application built with **LangGraph** and **Streamlit** for SAP HCM US Payroll consultants, functional analysts, and payroll administrators.

## Key Capabilities

- **Multi-Agent LangGraph Workflow**: Supervisor intent classification routing across 5 specialized agents (`Payroll Knowledge`, `Payroll Investigation` subgraph, `Tax Analysis`, `Wage Type Analysis`, and `Payroll Report`), followed by Evidence Validation, Response Generation, and conditional Human-in-the-Loop approval.
- **RAG Knowledge Base (ChromaDB + PyMuPDF)**: Upload SAP US Payroll PDFs with section/page-aware chunking, HuggingFace sentence-transformer embeddings, source filtering, and page-level citations.
- **Payroll Analytics (Synthetic Demo Data)**: 24-employee synthetic US payroll dataset with gross-to-net checks, variance analysis, outlier detection, retroactive accounting flags, interactive Plotly charts, and downloadable CSV & PDF reports.
- **Human-in-the-Loop (HITL)**: Uses LangGraph `interrupt()` and `Command(resume=...)` with thread-based checkpointing so sensitive recommendations require explicit human **Approve** / **Reject** sign-off.
- **Safe Demo Mode Fallback**: Works immediately even without an API key using local RAG and synthetic payroll analytics.

## Local Setup (Windows PowerShell)

```powershell
# 1. Navigate to the project folder
cd paypilot_ai

# 2. Create a virtual environment
python -m venv .venv

# 3. Activate the virtual environment on Windows PowerShell
.\.venv\Scripts\Activate.ps1

# 4. Install dependencies
pip install -r requirements.txt

# 5. (Optional) Configure local secrets
Copy-Item .env.example .env
# Edit .env and add your DEEPSEEK_API_KEY (or GROQ_API_KEY / OPENAI_API_KEY)

# 6. Run the Streamlit application locally
streamlit run app.py
```

*(If you use `uv`, you can run `uv sync` and `uv run streamlit run app.py`.)*

## Running Tests

```powershell
pytest -v
```

## GitHub & Streamlit Community Cloud Deployment

1. Initialize Git and push to GitHub (`.env` and `.streamlit/secrets.toml` are already in `.gitignore`):
   ```powershell
   git init
   git add .
   git commit -m "Initial commit: PayPilot AI SAP US Payroll Agent"
   git branch -M main
   git remote add origin https://github.com/<your-username>/paypilot-ai.git
   git push -u origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io), click **New app**, select your repository, branch `main`, and main file path `app.py`.
3. Open **App Settings → Secrets** and paste your secrets in TOML format (see `.streamlit/secrets.toml.example`):
   ```toml
   LLM_PROVIDER = "deepseek"
   DEEPSEEK_API_KEY = "your_deepseek_api_key"
   DEEPSEEK_BASE_URL = "https://api.deepseek.com"
   MODEL_NAME = "deepseek-chat"
   ```
4. Deploy and test the live URL!
