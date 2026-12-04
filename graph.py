"""The competitor-research pipeline as a LangGraph graph.

profile -> footprint -> discover -> shortlist -> enrich -> score -> report
"""
import json
import operator
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, List, TypedDict
from urllib.parse import urlparse

from langgraph.graph import END, START, StateGraph

import config
from gemini_client import Gemini
from schemas import (CandidateList, CompanyProfile, CompetitorFacts, FitScoreList, Footprint)


class State(TypedDict, total=False):
    url: str
    profile: dict
    footprint: dict
    candidates: List[dict]
    shortlist: List[dict]
    enriched: List[dict]
    scores: List[dict]
    report_md: str
    sources: Annotated[List[dict], operator.add]
    log: Annotated[List[str], operator.add]


def domain_of(url: str) -> str:
    if not url:
        return ""
    if "://" not in url:
        url = "https://" + url
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def _tag(sources: List[dict], step: str) -> List[dict]:
    return [{**s, "step": step} for s in sources]


def build_graph(gem: Gemini):
    pool = ThreadPoolExecutor(max_workers=config.PARALLEL_WORKERS)

    # 1. Profile the target from its own website ---------------------------
    def profile(state: State):
        url = state["url"]
        text, src = gem.read_urls(
            f"Read the website {url} (and its services/about pages if linked from the homepage). "
            "Describe the company: name, what services it sells, any named products or platforms, "
            "who its customers are, where it is based, any numbers it claims (projects, clients, team size, "
            "countries), and what it says makes it different. Report only what the site says."
        )
        if not text.strip():
            text, src = gem.search(f"What does the company with website {url} do? Services, location, customers.")
        prof = gem.to_json(
            f"Website: {url}\n\nNotes about the company:\n{text}\n\n"
            "Fill the schema. Keep services as 3-8 short, distinct labels a buyer would search for.",
            CompanyProfile,
        )
        prof.website = prof.website or url
        return {"profile": prof.model_dump(), "sources": _tag(src, "profile"),
                "log": [f"Profiled {prof.name}: {len(prof.services)} service lines, based in {prof.location}"]}

    # 2. How visible is the target outside its own site? --------------------
    def footprint(state: State):
        p = state["profile"]
        text, src = gem.search(
            f"Search the web for the company '{p['name']}' (website {domain_of(p['website'])}). "
            "List pages OTHER than its own website that mention it: directories (Clutch, GoodFirms, "
            "DesignRush), LinkedIn, news, reviews, government registries. If there are almost none, say so plainly."
        )
        fp = gem.to_json(f"Findings:\n{text}\n\nSummarise into the schema.", Footprint)
        return {"footprint": fp.model_dump(), "sources": _tag(src, "footprint"),
                "log": [f"Footprint: {len(fp.third_party_mentions)} third-party mentions found"]}

    # 3-4. One buyer-style search per service line --------------------------
    def discover(state: State):
        p = state["profile"]
        customers = ", ".join(p.get("target_customers") or ["businesses"])
        angles = list(p["services"][: config.MAX_SERVICE_QUERIES])
        if p.get("products"):
            angles.append("ready-made products: " + ", ".join(p["products"][:3]))

        def one(angle: str):
            text, src = gem.search(
                f"A buyer in {p['location']} is looking for: {angle}. They are: {customers}. "
                f"List 8-10 real companies (not {p['name']}) that sell this, preferring firms in or near "
                f"{p['location']}, including ones listed on Clutch, GoodFirms or DesignRush. "
                "For each give the company name, its own homepage URL, and one line on what it does."
            )
            found = gem.to_json(
                f"Search results for '{angle}':\n{text}\n\nExtract every company into the schema. "
                f"Set found_via to '{angle}'. Use the company's own homepage as website, not a directory page.",
                CandidateList,
            )
            return [c.model_dump() for c in found.candidates], _tag(src, f"discover: {angle}")

        target = domain_of(p["website"])
        merged, sources = {}, []
        for cands, src in pool.map(one, angles):
            sources += src
            for c in cands:
                key = domain_of(c["website"]) or c["name"].strip().lower()
                if not key or key == target or p["name"].lower() in c["name"].lower():
                    continue
                if key in merged:
                    if c["found_via"] not in merged[key]["found_via"]:
                        merged[key]["found_via"] += "; " + c["found_via"]
                else:
                    merged[key] = c
        cands = list(merged.values())
        return {"candidates": cands, "sources": sources,
                "log": [f"Discovered {len(cands)} unique candidates from {len(angles)} searches"]}

    # 5a. Cheap first cut before spending on enrichment ---------------------
    def shortlist(state: State):
        cands, limit = state["candidates"], config.MAX_CANDIDATES_TO_ENRICH
        if len(cands) <= limit:
            return {"shortlist": cands, "log": [f"Shortlist: kept all {len(cands)}"]}
        picked = gem.to_json(
            f"Target company:\n{json.dumps(state['profile'], indent=1)}\n\nCandidates:\n{json.dumps(cands, indent=1)}\n\n"
            f"Return the {limit} candidates most likely to compete for the same buyers (same services, "
            "similar customer type and size, same region first). Copy their fields exactly.",
            CandidateList,
        )
        keep = [c.model_dump() for c in picked.candidates][:limit]
        return {"shortlist": keep, "log": [f"Shortlist: {len(keep)} of {len(cands)} kept for enrichment"]}

    # 7. Read each competitor's own site ------------------------------------
    def enrich(state: State):
        def one(c: dict):
            try:
                if c.get("website"):
                    text, src = gem.read_urls(
                        f"Read {c['website']} (homepage and about/team page if linked). Report: services, "
                        "office location, year founded, team size or headcount hints, named clients, "
                        "pricing or minimum project size, awards/ratings/case-study numbers. Only what the site says."
                    )
                else:
                    text, src = gem.search(f"Company profile of '{c['name']}': services, location, founded, size, clients.")
                facts = gem.to_json(
                    f"Company: {c['name']} ({c.get('website','')})\nNotes:\n{text}\n\nFill the schema. "
                    "Set read_ok to false if the notes say the site could not be read.",
                    CompetitorFacts,
                )
                facts.name, facts.website = c["name"], c.get("website", "") or facts.website
                return facts.model_dump(), _tag(src, f"enrich: {c['name']}")
            except Exception as exc:  # one bad site must not stop the run
                return CompetitorFacts(name=c["name"], website=c.get("website", ""), read_ok=False,
                                       proof_points=[f"Read failed: {exc}"[:200]]).model_dump(), []

        enriched, sources = [], []
        for facts, src in pool.map(one, state["shortlist"]):
            enriched.append(facts)
            sources += src
        ok = sum(1 for e in enriched if e["read_ok"])
        return {"enriched": enriched, "sources": sources, "log": [f"Enriched {ok}/{len(enriched)} competitor sites"]}

    # 5b. Score fit with the stronger model ---------------------------------
    def score(state: State):
        result = gem.to_json(
            "You are judging which firms a buyer of the TARGET would realistically consider instead.\n\n"
            f"TARGET:\n{json.dumps(state['profile'], indent=1)}\n\n"
            f"CANDIDATES:\n{json.dumps(state['enriched'], indent=1)}\n\n"
            "Score every candidate 0-10. Rubric: service overlap (0-4), same customer type and size (0-3), "
            "same region (0-2), similar positioning or price tier (0-1). Tier: 'Direct' (same city, same "
            "full-service menu), 'AI-pitch' (competes mainly on AI agents), 'Big-brand' (much larger firm, "
            "same promise), 'Product' (competes with the target's ready-made products), 'Not a fit'. "
            "Reason: one sentence citing the evidence.",
            FitScoreList,
            smart=True,
        )
        scores = sorted([s.model_dump() for s in result.scores], key=lambda s: -s["score"])
        kept = sum(1 for s in scores if s["score"] >= config.MIN_FIT_SCORE)
        return {"scores": scores, "log": [f"Scored {len(scores)} candidates; {kept} at or above {config.MIN_FIT_SCORE}"]}

    # 6. Write the comparison report ----------------------------------------
    def report(state: State):
        keep = {s["name"] for s in state["scores"] if s["score"] >= config.MIN_FIT_SCORE}
        facts = [e for e in state["enriched"] if e["name"] in keep]
        md = gem.write(
            "Write a competitor analysis in Markdown for a busy founder. Use ONLY the data below; never invent "
            "numbers. Label website numbers as self-reported.\n\n"
            "Sections:\n1. '## Target' - 3 lines on what the target sells and to whom.\n"
            "2. '## Competitors by tier' - one table per tier with columns: Company, Website, Fit (0-10), "
            "Why they compete, Size/age signal, Proof points.\n"
            "3. '## Side-by-side' - a table comparing the target with the top 5 on services, location, size "
            "signal, proof points, visibility.\n"
            "4. '## Where the target stands' - 3-5 bullets: gaps and advantages.\n"
            "5. '## Caveats' - what the data could not confirm.\n\n"
            f"TARGET:\n{json.dumps(state['profile'], indent=1)}\n\n"
            f"TARGET VISIBILITY:\n{json.dumps(state['footprint'], indent=1)}\n\n"
            f"FIT SCORES:\n{json.dumps([s for s in state['scores'] if s['name'] in keep], indent=1)}\n\n"
            f"COMPETITOR FACTS:\n{json.dumps(facts, indent=1)}",
            smart=True,
        )
        return {"report_md": md, "log": ["Report written"]}

    g = StateGraph(State)
    for name, fn in [("profile", profile), ("footprint", footprint), ("discover", discover),
                     ("shortlist", shortlist), ("enrich", enrich), ("score", score), ("report", report)]:
        g.add_node(name, fn)
    g.add_edge(START, "profile")
    g.add_edge("profile", "footprint")
    g.add_edge("footprint", "discover")
    g.add_edge("discover", "shortlist")
    g.add_edge("shortlist", "enrich")
    g.add_edge("enrich", "score")
    g.add_edge("score", "report")
    g.add_edge("report", END)
    return g.compile()


STEP_LABELS = {
    "profile": "1. Profiling the target website",
    "footprint": "2. Checking outside footprint",
    "discover": "3-4. Searching each service line",
    "shortlist": "5a. Shortlisting candidates",
    "enrich": "7. Reading competitor websites",
    "score": "5b. Scoring fit",
    "report": "6. Writing the comparison",
}
