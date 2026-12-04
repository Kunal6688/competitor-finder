"""Basic Streamlit UI for the competitor-research graph.  Run: streamlit run app.py"""
import csv
import io
import json
from datetime import datetime

import streamlit as st

import config
from gemini_client import Gemini
from graph import STEP_LABELS, build_graph, domain_of

st.set_page_config(page_title="Competitor Finder", layout="wide")
st.title("Competitor Finder")
st.caption("Enter a company website. Gemini searches the web, reads competitor sites and writes a comparison.")

# ---- sidebar settings ----------------------------------------------------
with st.sidebar:
    st.header("Settings")
    if config.GEMINI_API_KEY:
        st.success("Gemini API key loaded from .env")
    else:
        st.error("No GEMINI_API_KEY in .env")
    fast_model = st.text_input("Fast model (search, reading)", config.FAST_MODEL)
    smart_model = st.text_input("Smart model (scoring, report)", config.SMART_MODEL)
    if st.button("Check which models my key can use") and config.GEMINI_API_KEY:
        try:
            st.write(Gemini(config.GEMINI_API_KEY, fast_model, smart_model).list_models())
        except Exception as exc:
            st.error(f"Could not list models: {exc}")
    st.divider()
    config.MAX_SERVICE_QUERIES = st.slider("Service lines to search", 1, 8, config.MAX_SERVICE_QUERIES)
    config.MAX_CANDIDATES_TO_ENRICH = st.slider("Competitor sites to read", 3, 20, config.MAX_CANDIDATES_TO_ENRICH)
    config.MIN_FIT_SCORE = st.slider("Minimum fit score to include", 0, 10, config.MIN_FIT_SCORE)

# ---- run -----------------------------------------------------------------
url = st.text_input("Company website", placeholder="https://doomple.com")
run = st.button("Find competitors", type="primary", disabled=not (url and config.GEMINI_API_KEY))

if run:
    gem = Gemini(config.GEMINI_API_KEY, fast_model, smart_model)
    graph = build_graph(gem)
    state = {"url": url.strip(), "sources": [], "log": []}
    try:
        with st.status("Running...", expanded=True) as status:
            for update in graph.stream(state, stream_mode="updates"):
                for node, out in update.items():
                    for key, val in (out or {}).items():
                        if key in ("sources", "log"):
                            state[key] = state.get(key, []) + val
                        else:
                            state[key] = val
                    st.write(f"✓ {STEP_LABELS.get(node, node)} — {(out or {}).get('log', [''])[-1]}")
            status.update(label="Done", state="complete")
    except Exception as exc:
        st.error(f"The run stopped: {exc}")
        st.info("Check the model names in the sidebar and that your key has credit. Steps finished so far are shown below.")
    state["usage"] = gem.usage.as_dict()

    # save everything to outputs/<domain>_<time>/
    folder = config.OUTPUT_DIR / f"{domain_of(url) or 'run'}_{datetime.now():%Y%m%d_%H%M%S}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.md").write_text(state.get("report_md", ""), encoding="utf-8")
    (folder / "data.json").write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    st.session_state["result"] = state
    st.session_state["folder"] = str(folder)

# ---- show results ----------------------------------------------------------
result = st.session_state.get("result")
if result:
    st.caption(f"Saved to {st.session_state['folder']}")
    tabs = st.tabs(["Report", "Fit scores", "All candidates", "Target profile", "Sources", "Usage"])
    with tabs[0]:
        st.markdown(result.get("report_md") or "_No report — the run stopped early._")
        st.download_button("Download report (.md)", result.get("report_md", ""), "competitor_report.md")
    with tabs[1]:
        scores = result.get("scores", [])
        st.dataframe(scores, width="stretch")
        if scores:
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=list(scores[0].keys()))
            w.writeheader()
            w.writerows(scores)
            st.download_button("Download scores (.csv)", buf.getvalue(), "fit_scores.csv")
    with tabs[2]:
        st.dataframe(result.get("candidates", []), width="stretch")
        st.subheader("Competitor facts")
        st.dataframe(result.get("enriched", []), width="stretch")
    with tabs[3]:
        st.json(result.get("profile", {}))
        st.json(result.get("footprint", {}))
    with tabs[4]:
        for s in result.get("sources", []):
            st.markdown(f"- [{s['title']}]({s['url']}) · _{s.get('step','')}_")
    with tabs[5]:
        st.json(result.get("usage", {}))
        st.caption("Thinking tokens are counted as output. Multiply by your models' prices for the run cost.")
