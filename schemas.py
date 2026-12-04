"""Structured shapes every Gemini step must return."""
from typing import List, Optional

from pydantic import BaseModel, Field


class CompanyProfile(BaseModel):
    name: str
    website: str
    one_line_summary: str
    services: List[str] = Field(description="Distinct service lines, short labels")
    products: List[str] = Field(default_factory=list, description="Named ready-made products or platforms")
    target_customers: List[str] = Field(default_factory=list)
    location: str = Field(description="City and country of the main office, or 'Unknown'")
    scale_claims: List[str] = Field(default_factory=list, description="Self-reported numbers: projects, clients, team size")
    differentiators: List[str] = Field(default_factory=list)


class Footprint(BaseModel):
    third_party_mentions: List[str] = Field(default_factory=list, description="Where the company is mentioned outside its own site")
    assessment: str = Field(description="One or two sentences on how visible the company is")


class Candidate(BaseModel):
    name: str
    website: str = Field(description="Homepage URL, or empty string if not known")
    short_description: str
    found_via: str = Field(default="", description="Which service line or query surfaced it")


class CandidateList(BaseModel):
    candidates: List[Candidate]


class CompetitorFacts(BaseModel):
    name: str
    website: str
    services: List[str] = Field(default_factory=list)
    location: str = "Unknown"
    founded: Optional[str] = None
    team_size_signal: Optional[str] = Field(default=None, description="Headcount or size hint if stated")
    notable_clients: List[str] = Field(default_factory=list)
    pricing_signal: Optional[str] = None
    proof_points: List[str] = Field(default_factory=list, description="Awards, ratings, case-study numbers")
    read_ok: bool = Field(default=True, description="False if the site could not be read")


class FitScore(BaseModel):
    name: str
    score: int = Field(ge=0, le=10, description="0-10: would the target's buyer realistically pick this firm instead?")
    tier: str = Field(description="One of: Direct, AI-pitch, Big-brand, Product, Not a fit")
    reason: str


class FitScoreList(BaseModel):
    scores: List[FitScore]
