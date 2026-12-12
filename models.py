from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


SentimentType = Literal["positive", "negative", "neutral", "cautious"]
ClassificationType = Literal["consensus", "contradiction", "unique_insight"]
SeverityType = Literal["high", "medium", "low"]
MatchType = Literal["exact", "normalized", "fuzzy", "repaired", "unverified"]


class DocumentInput(BaseModel):
    source_id: Optional[str] = None
    advisor_name: str = Field(..., min_length=1)
    role: Optional[str] = "External Advisor"
    organization: Optional[str] = "Independent"
    date: Optional[str] = None
    transcript: str = Field(..., min_length=10)


class AnalyzeRequest(BaseModel):
    topic_id: Optional[str] = None
    topic_title: Optional[str] = None
    documents: Optional[list[DocumentInput]] = None
    force_refresh: bool = False


class CreateTopicRequest(BaseModel):
    title: str = Field(..., min_length=2)
    category: str = "Custom Advisory"
    description: str = ""
    documents: list[DocumentInput] = Field(..., min_length=2)


class TopicSummary(BaseModel):
    topic_id: str
    title: str
    category: str
    date: Optional[str] = None
    description: str
    advisor_count: int
    word_count: int
    advisors: list[dict]
    custom: bool = False


class ExtractedClaim(BaseModel):
    claim_id: str
    source_id: str
    advisor_name: str
    role: str
    sub_topic: str
    claim_summary: str
    stance: str
    sentiment: SentimentType
    verbatim_quote: str


class VerifiedEvidence(BaseModel):
    source_id: str
    advisor_name: str
    role: str
    organization: str
    stance: str
    sentiment: SentimentType
    verbatim_quote: str
    verified: bool
    match_score: float
    match_type: MatchType
    char_start: Optional[int] = None
    char_end: Optional[int] = None


class ConsensusMatrixItem(BaseModel):
    id: str
    sub_topic: str
    classification: ClassificationType
    severity: SeverityType
    summary: str
    implication: str
    evidence: list[VerifiedEvidence]


class InsightLedgerItem(BaseModel):
    rank: int
    id: str
    title: str
    classification: ClassificationType
    severity: SeverityType
    rationale: str
    recommended_action: str
    owner_suggestion: str
    supporting_advisors: list[str]


class KPIStats(BaseModel):
    total_claims: int
    contradictions_found: int
    consensus_points: int
    unique_insights: int
    verified_quotes: int
    total_quotes: int
    estimated_time_saved_minutes: int
    sources_analyzed: int


class ExecutiveBrief(BaseModel):
    headline: str
    summary: str
    key_risk: str
    recommended_decision: str


class TopicMetadata(BaseModel):
    topic_id: str
    title: str
    category: str
    date: Optional[str] = None
    description: str


class PipelineMetadata(BaseModel):
    model: str
    cached: bool = False
    duration_ms: int
    step_timings_ms: dict[str, int]
    repair_count: int


class AnalysisResponse(BaseModel):
    topic: TopicMetadata
    executive_brief: ExecutiveBrief
    kpis: KPIStats
    consensus_matrix: list[ConsensusMatrixItem]
    insight_ledger: list[InsightLedgerItem]
    sources: list[DocumentInput]
    pipeline_metadata: PipelineMetadata
