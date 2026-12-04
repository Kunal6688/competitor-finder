# Competitor Finder

Enter a company website. A LangGraph pipeline uses Gemini to profile the company,
search for competitors per service line, read their websites, score fit and write a
comparison report.

## Run it (Windows)

1. Install Python 3.10+ from python.org (tick "Add python.exe to PATH").
2. Double-click `run.bat`.
   - First run creates `.venv`, installs packages and opens `.env` in Notepad.
     Paste your Gemini API key, save, close Notepad.
3. The app opens in your browser at http://localhost:8501.

Manual alternative (PowerShell, in this folder):

```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then edit .env and add your key
streamlit run app.py
```

## Pipeline

| Node | What it does | Gemini feature |
|---|---|---|
| profile | Reads the target site: services, products, customers, location, claims | URL context + JSON schema |
| footprint | Finds third-party mentions of the target | Google Search grounding |
| discover | One buyer-style search per service line, deduped by domain | Google Search grounding |
| shortlist | Cuts candidates to the enrichment limit | Fast model |
| enrich | Reads each competitor's own site | URL context |
| score | 0-10 fit score + tier with a rubric | Smart model |
| report | Markdown comparison | Smart model |

Each run is saved to `outputs/<domain>_<time>/` (`report.md` and `data.json`).

## Files

- `app.py` - Streamlit UI
- `graph.py` - LangGraph nodes and edges
- `gemini_client.py` - Gemini calls, retries, token counting, source extraction
- `schemas.py` - Pydantic schemas for every structured step
- `config.py` / `.env` - key, model names, cost limits

## Cost control

Sidebar sliders (or `.env`) set how many service lines are searched and how many
competitor sites are read. The Usage tab shows tokens and search calls for each run.
Google Search grounding on Gemini 3 includes a monthly free allowance, then is billed
per query; URL context is billed as input tokens.

## If something fails

- **Model not found**: click "Check which models my key can use" and paste a listed name.
- **429 / quota**: the client retries with backoff; lower the sliders or wait.
- **A competitor site can't be read**: it is kept with `read_ok = false`; the run continues.
