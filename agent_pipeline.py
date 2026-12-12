from __future__ import annotations

import asyncio
import difflib
import json
import os
import re
import time
from typing import Awaitable, Callable, Optional

from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field

from models import (
    AnalysisResponse,
    ClassificationType,
    ConsensusMatrixItem,
    DocumentInput,
    ExecutiveBrief,
    ExtractedClaim,
    InsightLedgerItem,
    KPIStats,
    PipelineMetadata,
    SentimentType,
    SeverityType,
    TopicMetadata,
    VerifiedEvidence,
)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
# Ordered by measured latency & reliability
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
]
MODELS_SUPPORTING_ZERO_THINKING = {"gemini-3.5-flash", "gemini-3.1-flash-lite"}

StepCallback = Optional[Callable[[str, str, str], Awaitable[None]]]


# --- Internal Gemini structured-output schemas ---

class _RawClaim(BaseModel):
    sub_topic: str = Field(..., description="Short 2-5 word canonical sub-topic label")
    claim_summary: str = Field(..., description="Concise single-sentence atomic claim")
    stance: str = Field(..., description="Advisor's position in 4-10 words")
    sentiment: SentimentType
    verbatim_quote: str = Field(
        ...,
        description="Exact verbatim substring copied character-for-character from that advisor's transcript.",
    )


class _SourceClaimsBatchItem(BaseModel):
    source_id: str
    advisor_name: str
    claims: list[_RawClaim]


class _BatchExtractionSchema(BaseModel):
    sources: list[_SourceClaimsBatchItem]


class _AlignedEvidenceSchema(BaseModel):
    source_id: str
    advisor_name: str
    stance: str
    sentiment: SentimentType
    verbatim_quote: str


class _AlignedClusterSchema(BaseModel):
    id: str
    sub_topic: str
    classification: ClassificationType
    severity: SeverityType
    summary: str
    implication: str
    evidence: list[_AlignedEvidenceSchema]


class _AlignmentSchema(BaseModel):
    matrix: list[_AlignedClusterSchema]


class _RepairQuoteItem(BaseModel):
    cluster_id: str
    source_id: str
    repaired_quote: str = Field(
        ...,
        description="Exact character-for-character substring from the advisor transcript that supports the claim, or empty string if unsupported.",
    )


class _RepairSchema(BaseModel):
    repairs: list[_RepairQuoteItem]


class _SynthesisLedgerSchema(BaseModel):
    rank: int
    id: str
    title: str
    classification: ClassificationType
    severity: SeverityType
    rationale: str
    recommended_action: str
    owner_suggestion: str
    supporting_advisors: list[str]


class _SynthesisSchema(BaseModel):
    executive_brief: ExecutiveBrief
    insight_ledger: list[_SynthesisLedgerSchema]


# --- Programmatic Citation Verification Helpers ---

def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Normalize text for punctuation/whitespace differences while mapping each char back to original index."""
    norm_chars: list[str] = []
    index_map: list[int] = []
    prev_space = True
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
    }
    for idx, ch in enumerate(text):
        ch = replacements.get(ch, ch)
        if ch.isspace():
            if not prev_space:
                norm_chars.append(" ")
                index_map.append(idx)
                prev_space = True
        else:
            norm_chars.append(ch.lower())
            index_map.append(idx)
            prev_space = False
    if norm_chars and norm_chars[-1] == " ":
        norm_chars.pop()
        index_map.pop()
    return "".join(norm_chars), index_map


def verify_quote_against_transcript(
    quote: str, transcript: str
) -> tuple[bool, float, str, Optional[int], Optional[int], str]:
    """
    Verify a verbatim quote against the source transcript.
    Returns: (verified, match_score, match_type, char_start, char_end, grounded_quote)
    """
    cleaned = (quote or "").strip().strip('"').strip("'")
    if not cleaned or len(cleaned) < 8:
        return False, 0.0, "unverified", None, None, quote

    # 1. Exact substring match (O(n), microsecond fast)
    pos = transcript.find(cleaned)
    if pos != -1:
        return True, 1.0, "exact", pos, pos + len(cleaned), cleaned

    # 2. Normalized match (case, whitespace, smart quotes/dashes)
    norm_transcript, idx_map = _normalize_with_map(transcript)
    norm_quote, _ = _normalize_with_map(cleaned)
    if norm_quote:
        norm_pos = norm_transcript.find(norm_quote)
        if norm_pos != -1:
            orig_start = idx_map[norm_pos]
            end_norm_idx = min(norm_pos + len(norm_quote) - 1, len(idx_map) - 1)
            orig_end = idx_map[end_norm_idx] + 1
            while orig_end < len(transcript) and transcript[orig_end].isalnum():
                orig_end += 1
            return (
                True,
                0.98,
                "normalized",
                orig_start,
                orig_end,
                transcript[orig_start:orig_end],
            )

    # 3. Fuzzy sentence/window match with quick token-overlap prefilter
    target_lower = cleaned.lower()
    target_words = set(re.findall(r"\w+", target_lower))

    sentence_spans: list[tuple[int, int]] = []
    for match in re.finditer(r"[^.!?\n]+[.!?]?", transcript):
        s_start, s_end = match.span()
        if s_end - s_start >= 12:
            sentence_spans.append((s_start, s_end))

    best_score = 0.0
    best_span: Optional[tuple[int, int]] = None

    for s_start, s_end in sentence_spans:
        candidate = transcript[s_start:s_end].strip()
        if not candidate:
            continue
        score = difflib.SequenceMatcher(None, target_lower, candidate.lower()).ratio()
        if score > best_score:
            best_score = score
            best_span = (s_start, s_end)

    # Only scan sliding word windows if sentence match didn't already clear 0.90
    if best_score < 0.90:
        words = list(re.finditer(r"\S+", transcript))
        quote_word_count = max(4, len(cleaned.split()))
        window_sizes = sorted(
            {
                max(4, quote_word_count - 2),
                quote_word_count,
                quote_word_count + 2,
            }
        )
        for w_size in window_sizes:
            if len(words) < w_size:
                continue
            for i in range(0, len(words) - w_size + 1):
                s_start = words[i].start()
                s_end = words[i + w_size - 1].end()
                candidate = transcript[s_start:s_end]
                cand_lower = candidate.lower()
                if target_words:
                    cand_words = set(re.findall(r"\w+", cand_lower))
                    overlap = len(target_words & cand_words) / len(target_words)
                    if overlap < 0.45:
                        continue
                score = difflib.SequenceMatcher(None, target_lower, cand_lower).ratio()
                if score > best_score:
                    best_score = score
                    best_span = (s_start, s_end)

    if best_span and best_score >= 0.80:
        s_start, s_end = best_span
        matched_text = transcript[s_start:s_end].strip()
        trimmed_start = transcript.find(matched_text, s_start, s_end)
        if trimmed_start != -1:
            s_start = trimmed_start
            s_end = trimmed_start + len(matched_text)
        return True, round(best_score, 3), "fuzzy", s_start, s_end, matched_text

    return False, round(best_score, 3), "unverified", None, None, cleaned


# --- Gemini Client & Step Implementations ---

def _get_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set a valid Gemini API key in backend/.env."
        )
    return genai.Client(api_key=api_key)


def _generate_structured(
    client: genai.Client,
    prompt: str,
    schema: type[BaseModel],
    temperature: float = 0.15,
) -> tuple[BaseModel, str]:
    candidates = [DEFAULT_MODEL] + [m for m in FALLBACK_MODELS if m != DEFAULT_MODEL]
    last_err: Exception | None = None

    for model_name in candidates:
        for attempt in range(2):
            try:
                cfg = types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=temperature,
                )
                if model_name in MODELS_SUPPORTING_ZERO_THINKING:
                    cfg.thinking_config = types.ThinkingConfig(thinking_budget=0)

                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=cfg,
                )
                if getattr(response, "parsed", None) is not None:
                    return response.parsed, model_name
                raw_text = (response.text or "").strip()
                if not raw_text:
                    raise ValueError("Empty response from Gemini API")
                return schema.model_validate(json.loads(raw_text)), model_name
            except APIError as exc:
                last_err = exc
                code = getattr(exc, "code", None)
                if code == 404:
                    break
                if code in (429, 500, 503):
                    if attempt == 0:
                        time.sleep(0.35)
                        continue
                    break
                raise

    if last_err is not None:
        raise last_err
    raise RuntimeError("No working Gemini model available")


async def _step1_extract_batch(
    client: genai.Client,
    sources: list[DocumentInput],
    topic_title: str,
) -> tuple[list[ExtractedClaim], str]:
    sources_payload = [
        {
            "source_id": s.source_id,
            "advisor_name": s.advisor_name,
            "role": s.role or "Advisor",
            "organization": s.organization or "Independent",
            "transcript": s.transcript,
        }
        for s in sources
    ]

    prompt = f"""You are an analytical claim-extraction agent analyzing executive advisory transcripts.

Topic: {topic_title}

Advisor Sources:
{json.dumps(sources_payload, indent=2)}

Instructions:
1. For EACH advisor source above, extract 3 to 5 distinct atomic claims made by that advisor.
2. Focus on concrete strategic recommendations, timelines, financial figures, risks, technical choices, and explicit points of agreement or disagreement.
3. For each claim, provide:
   - sub_topic: concise 2-5 word canonical theme label
   - claim_summary: clear one-sentence summary of the atomic claim
   - stance: concise 4-10 word position statement
   - sentiment: one of "positive", "negative", "neutral", "cautious"
   - verbatim_quote: an EXACT substring copied character-for-character from that specific advisor's transcript (do NOT paraphrase, alter punctuation, or use ellipses).
"""
    parsed, model_used = await asyncio.to_thread(
        _generate_structured, client, prompt, _BatchExtractionSchema, 0.1
    )

    source_lookup = {s.source_id: s for s in sources}
    claims: list[ExtractedClaim] = []
    for src_item in parsed.sources:
        matched_src = source_lookup.get(src_item.source_id) or next(
            (s for s in sources if s.advisor_name.lower() == src_item.advisor_name.lower()),
            None,
        )
        sid = matched_src.source_id if matched_src else src_item.source_id
        adv_name = matched_src.advisor_name if matched_src else src_item.advisor_name
        role = (matched_src.role if matched_src and matched_src.role else "External Advisor")

        for idx, item in enumerate(src_item.claims, start=1):
            claims.append(
                ExtractedClaim(
                    claim_id=f"{sid}-c{idx}",
                    source_id=sid or adv_name,
                    advisor_name=adv_name,
                    role=role,
                    sub_topic=item.sub_topic,
                    claim_summary=item.claim_summary,
                    stance=item.stance,
                    sentiment=item.sentiment,
                    verbatim_quote=item.verbatim_quote,
                )
            )
    return claims, model_used


async def _step2_align_and_detect(
    client: genai.Client,
    topic: TopicMetadata,
    claims: list[ExtractedClaim],
) -> tuple[list[_AlignedClusterSchema], str]:
    claims_payload = [c.model_dump() for c in claims]
    prompt = f"""You are a multi-source synthesis and contradiction-detection agent.

Topic: {topic.title}
Context: {topic.description}

Below are atomic claims extracted from multiple advisors:
{json.dumps(claims_payload, indent=2)}

Instructions:
1. Group semantically related claims into canonical sub-topics so every meaningful claim is accounted for.
2. Classify each sub-topic cluster strictly as one of:
   - "contradiction": advisors hold incompatible, opposing, or mutually exclusive recommendations/facts.
   - "consensus": two or more advisors explicitly align on the same requirement, decision, or conclusion.
   - "unique_insight": a critical risk, metric, regulatory constraint, or opportunity surfaced by only one advisor that others did not address.
3. Assign severity ("high", "medium", "low") based on financial, strategic, timeline, or compliance impact.
4. For every evidence item in a cluster, preserve the exact source_id, advisor_name, and verbatim_quote from the input claims without altering the quote text.
5. Assign clean sequential IDs like "mtx-1", "mtx-2", etc.
"""
    parsed, model_used = await asyncio.to_thread(
        _generate_structured, client, prompt, _AlignmentSchema, 0.15
    )
    return parsed.matrix, model_used


async def _step3_verify_and_repair(
    client: genai.Client,
    clusters: list[_AlignedClusterSchema],
    source_map: dict[str, DocumentInput],
) -> tuple[list[ConsensusMatrixItem], int]:
    repair_requests: list[dict] = []
    preliminary_results: list[dict] = []

    for cluster in clusters:
        cluster_evidence: list[dict] = []
        for ev in cluster.evidence:
            source = source_map.get(ev.source_id)
            if not source:
                source = next(
                    (
                        s
                        for s in source_map.values()
                        if s.advisor_name.lower() == ev.advisor_name.lower()
                    ),
                    None,
                )
            transcript = source.transcript if source else ""
            verified, score, match_type, c_start, c_end, grounded = (
                verify_quote_against_transcript(ev.verbatim_quote, transcript)
            )
            entry = {
                "ev": ev,
                "source": source,
                "verified": verified,
                "score": score,
                "match_type": match_type,
                "char_start": c_start,
                "char_end": c_end,
                "quote": grounded,
            }
            cluster_evidence.append(entry)
            if not verified and source is not None:
                repair_requests.append(
                    {
                        "cluster_id": cluster.id,
                        "source_id": source.source_id,
                        "advisor_name": source.advisor_name,
                        "sub_topic": cluster.sub_topic,
                        "stance": ev.stance,
                        "bad_quote": ev.verbatim_quote,
                        "transcript": source.transcript,
                    }
                )
        preliminary_results.append({"cluster": cluster, "items": cluster_evidence})

    repair_count = 0
    repaired_lookup: dict[tuple[str, str], str] = {}

    if repair_requests:
        prompt = f"""You are a citation re-grounding agent.
The following quotes failed programmatic verification against their source transcripts.
For each item, extract an EXACT character-for-character substring from the provided "transcript" that supports the advisor's "stance" on the "sub_topic".
If no part of the transcript supports it, return an empty string "".

Items needing citation repair:
{json.dumps(repair_requests, indent=2)}
"""
        try:
            repair_resp, _ = await asyncio.to_thread(
                _generate_structured, client, prompt, _RepairSchema, 0.0
            )
            for rep in repair_resp.repairs:
                if rep.repaired_quote.strip():
                    repaired_lookup[(rep.cluster_id, rep.source_id)] = rep.repaired_quote.strip()
        except Exception:
            pass

    matrix: list[ConsensusMatrixItem] = []
    for entry in preliminary_results:
        cluster: _AlignedClusterSchema = entry["cluster"]
        verified_evidence: list[VerifiedEvidence] = []

        for item in entry["items"]:
            ev: _AlignedEvidenceSchema = item["ev"]
            source: Optional[DocumentInput] = item["source"]
            verified = item["verified"]
            score = item["score"]
            match_type = item["match_type"]
            c_start = item["char_start"]
            c_end = item["char_end"]
            final_quote = item["quote"]

            if not verified and source is not None:
                candidate = repaired_lookup.get((cluster.id, source.source_id or ""))
                if candidate:
                    r_ver, r_score, _, r_start, r_end, r_grounded = (
                        verify_quote_against_transcript(candidate, source.transcript)
                    )
                    if r_ver:
                        verified = True
                        score = r_score
                        match_type = "repaired"
                        c_start = r_start
                        c_end = r_end
                        final_quote = r_grounded
                        repair_count += 1

            verified_evidence.append(
                VerifiedEvidence(
                    source_id=source.source_id if source else ev.source_id,
                    advisor_name=source.advisor_name if source else ev.advisor_name,
                    role=(source.role if source and source.role else "External Advisor"),
                    organization=(
                        source.organization if source and source.organization else "Independent"
                    ),
                    stance=ev.stance,
                    sentiment=ev.sentiment,
                    verbatim_quote=final_quote,
                    verified=verified,
                    match_score=score,
                    match_type=match_type,  # type: ignore[arg-type]
                    char_start=c_start,
                    char_end=c_end,
                )
            )

        matrix.append(
            ConsensusMatrixItem(
                id=cluster.id,
                sub_topic=cluster.sub_topic,
                classification=cluster.classification,
                severity=cluster.severity,
                summary=cluster.summary,
                implication=cluster.implication,
                evidence=verified_evidence,
            )
        )

    return matrix, repair_count


async def _step4_synthesize(
    client: genai.Client,
    topic: TopicMetadata,
    matrix: list[ConsensusMatrixItem],
) -> tuple[_SynthesisSchema, str]:
    compact_matrix = [
        {
            "id": m.id,
            "sub_topic": m.sub_topic,
            "classification": m.classification,
            "severity": m.severity,
            "summary": m.summary,
            "implication": m.implication,
            "advisors": [
                {
                    "advisor_name": e.advisor_name,
                    "stance": e.stance,
                    "sentiment": e.sentiment,
                    "verified": e.verified,
                }
                for e in m.evidence
            ],
        }
        for m in matrix
    ]

    prompt = f"""You are an executive strategy synthesis agent creating a board-ready brief and action ledger.

Topic: {topic.title}
Category: {topic.category}
Description: {topic.description}

Verified Consensus & Contradiction Matrix:
{json.dumps(compact_matrix, indent=2)}

Instructions:
1. Write an executive_brief with:
   - headline: sharp 8-14 word executive headline capturing the core tension and direction
   - summary: concise 2-3 sentence synthesis of where advisors align and where they diverge
   - key_risk: the single biggest unmitigated risk or contradiction requiring immediate resolution
   - recommended_decision: concrete, balanced executive recommendation for next steps
2. Create an insight_ledger ranked 1..N (most critical high-severity contradictions and unique risks first, followed by high-leverage consensus actions).
   - For each item include: rank, id (e.g. "ins-1"), title, classification, severity, rationale, recommended_action (specific and actionable), owner_suggestion (e.g., "VP Infrastructure & CISO", "CFO & CRO"), and supporting_advisors.
"""
    return await asyncio.to_thread(
        _generate_structured, client, prompt, _SynthesisSchema, 0.2
    )


async def run_agent_pipeline(
    topic: TopicMetadata,
    documents: list[DocumentInput],
    on_step: StepCallback = None,
) -> AnalysisResponse:
    """Execute the 4-step PS-04 synthesis & contradiction detection pipeline."""
    total_start = time.perf_counter()
    step_timings: dict[str, int] = {}
    client = _get_genai_client()

    normalized_docs: list[DocumentInput] = []
    source_map: dict[str, DocumentInput] = {}
    for idx, doc in enumerate(documents, start=1):
        sid = (doc.source_id or f"src-{idx}").strip()
        norm_doc = doc.model_copy(update={"source_id": sid})
        normalized_docs.append(norm_doc)
        source_map[sid] = norm_doc

    async def emit(step: str, status: str, detail: str) -> None:
        if on_step is not None:
            await on_step(step, status, detail)

    # STEP 1: Extract atomic claims across sources (batched in chunks of 4 for speed & lower 503 contention)
    await emit("extract", "in_progress", f"Extracting atomic claims from {len(normalized_docs)} sources...")
    t1 = time.perf_counter()
    chunks = [normalized_docs[i : i + 4] for i in range(0, len(normalized_docs), 4)]
    chunk_results = await asyncio.gather(
        *[_step1_extract_batch(client, ch, topic.title) for ch in chunks]
    )
    all_claims: list[ExtractedClaim] = [c for claims, _ in chunk_results for c in claims]
    model_used = chunk_results[0][1] if chunk_results else DEFAULT_MODEL
    step_timings["extract"] = int((time.perf_counter() - t1) * 1000)
    await emit("extract", "done", f"Extracted {len(all_claims)} atomic claims across {len(normalized_docs)} advisors.")

    # STEP 2: Align & Detect contradictions / consensus / unique insights
    await emit("align", "in_progress", "Aligning sub-topics and detecting contradictions...")
    t2 = time.perf_counter()
    aligned_clusters, align_model = await _step2_align_and_detect(client, topic, all_claims)
    model_used = align_model
    step_timings["align"] = int((time.perf_counter() - t2) * 1000)
    await emit("align", "done", f"Clustered into {len(aligned_clusters)} sub-topics.")

    # STEP 3: Verify Citations (+ repair pass if needed)
    await emit("verify", "in_progress", "Programmatically verifying verbatim quotes against transcripts...")
    t3 = time.perf_counter()
    verified_matrix, repair_count = await _step3_verify_and_repair(
        client, aligned_clusters, source_map
    )
    step_timings["verify"] = int((time.perf_counter() - t3) * 1000)
    total_quotes = sum(len(m.evidence) for m in verified_matrix)
    verified_quotes = sum(1 for m in verified_matrix for e in m.evidence if e.verified)
    await emit(
        "verify",
        "done",
        f"Verified {verified_quotes}/{total_quotes} quotes ({repair_count} repaired).",
    )

    # STEP 4: Synthesize Executive Brief & Ranked Insight Ledger
    await emit("synthesize", "in_progress", "Synthesizing executive brief and ranked action ledger...")
    t4 = time.perf_counter()
    synthesis, synth_model = await _step4_synthesize(client, topic, verified_matrix)
    model_used = synth_model
    step_timings["synthesize"] = int((time.perf_counter() - t4) * 1000)
    await emit("synthesize", "done", "Executive synthesis complete.")

    contradictions_found = sum(1 for m in verified_matrix if m.classification == "contradiction")
    consensus_points = sum(1 for m in verified_matrix if m.classification == "consensus")
    unique_insights = sum(1 for m in verified_matrix if m.classification == "unique_insight")
    total_words = sum(len(d.transcript.split()) for d in normalized_docs)
    estimated_time_saved = max(25, round(total_words / 18 + len(all_claims) * 3.5 + len(normalized_docs) * 12))

    kpis = KPIStats(
        total_claims=len(all_claims),
        contradictions_found=contradictions_found,
        consensus_points=consensus_points,
        unique_insights=unique_insights,
        verified_quotes=verified_quotes,
        total_quotes=total_quotes,
        estimated_time_saved_minutes=estimated_time_saved,
        sources_analyzed=len(normalized_docs),
    )

    insight_ledger = [
        InsightLedgerItem(**item.model_dump())
        for item in sorted(synthesis.insight_ledger, key=lambda x: x.rank)
    ]

    total_duration = int((time.perf_counter() - total_start) * 1000)

    return AnalysisResponse(
        topic=topic,
        executive_brief=synthesis.executive_brief,
        kpis=kpis,
        consensus_matrix=verified_matrix,
        insight_ledger=insight_ledger,
        sources=normalized_docs,
        pipeline_metadata=PipelineMetadata(
            model=model_used,
            cached=False,
            duration_ms=total_duration,
            step_timings_ms=step_timings,
            repair_count=repair_count,
        ),
    )
