"""Offline end-to-end test: fake Gemini client, real graph + real UI."""
import re, sys, types as pytypes
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from google.genai import types
import schemas

N = {"i": 0}

def fake_obj(schema, prompt):
    N["i"] += 1
    if schema is schemas.CompanyProfile:
        return schemas.CompanyProfile(name="Doomple Technologies", website="https://doomple.com", one_line_summary="x",
            services=["custom software", "agentic AI", "DevOps"], products=["LMS"], target_customers=["SMEs"],
            location="Gurgaon, India")
    if schema is schemas.Footprint:
        return schemas.Footprint(third_party_mentions=[], assessment="thin")
    if schema is schemas.CandidateList:
        angle = re.search(r"found_via to '([^']+)'", prompt)
        if angle:  # discover
            a = angle.group(1)
            return schemas.CandidateList(candidates=[
                schemas.Candidate(name="Promatics", website="https://www.promatics.com", short_description="d", found_via=a),
                schemas.Candidate(name=f"Firm {a[:5]}", website=f"https://{a[:5].replace(' ','')}.com", short_description="d", found_via=a),
                schemas.Candidate(name="Doomple", website="https://doomple.com", short_description="self", found_via=a)])
        names = re.findall(r'"name": "([^"]+)"', prompt.split("Candidates:")[1])[:3]  # shortlist
        return schemas.CandidateList(candidates=[schemas.Candidate(name=n, website=f"https://{n[:4]}.com", short_description="d") for n in names])
    if schema is schemas.CompetitorFacts:
        return schemas.CompetitorFacts(name="?", website="", services=["web"], location="Gurgaon")
    if schema is schemas.FitScoreList:
        names = re.findall(r'"name": "([^"]+)"', prompt.split("CANDIDATES:")[1])
        return schemas.FitScoreList(scores=[schemas.FitScore(name=n, score=8 - i, tier="Direct", reason="r") for i, n in enumerate(names)])
    raise AssertionError(schema)

class FakeModels:
    def generate_content(self, model, contents, config):
        assert isinstance(config, types.GenerateContentConfig)
        cand = types.Candidate(grounding_metadata=types.GroundingMetadata(grounding_chunks=[
            types.GroundingChunk(web=types.GroundingChunkWeb(uri=f"https://src{N['i']}.example", title="src"))]))
        if config.response_schema:
            obj = fake_obj(config.response_schema, contents)
            r = types.GenerateContentResponse(candidates=[cand],
                usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=100, candidates_token_count=10))
            r.parsed = obj
            return r
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text="## Report\nok")]),
                grounding_metadata=cand.grounding_metadata)],
            usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=50, candidates_token_count=5))
    def list(self):
        return []

class FakeClient:
    def __init__(self, api_key): self.models = FakeModels()

import google.genai as genai
genai.Client = FakeClient
import gemini_client
gemini_client.genai.Client = FakeClient

import config
config.MAX_CANDIDATES_TO_ENRICH = 3
from graph import build_graph
gem = gemini_client.Gemini("k", "f", "s")
out = build_graph(gem).invoke({"url": "https://doomple.com"})
print("LOG:", *out["log"], sep="\n  ")
print("candidates:", [c["name"] for c in out["candidates"]])
print("shortlist:", [c["name"] for c in out["shortlist"]])
print("scores:", [(s["name"], s["score"]) for s in out["scores"]])
print("sources:", len(out["sources"]), "usage:", gem.usage.as_dict())
assert "Doomple" not in [c["name"] for c in out["candidates"]]
assert out["report_md"].startswith("## Report")
print("GRAPH OK")
