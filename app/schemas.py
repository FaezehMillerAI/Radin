"""Pydantic v2 request and explainable response schemas for RADIN."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class AnalyzeTextRequest(BaseModel):
    """JSON body for text analysis."""

    text: str = Field(..., min_length=40, description="متن علمی فارسی (همراه یا بدون فهرست منابع)")
    title: str | None = Field(default=None, description="عنوان اختیاری سند")
    check_citations: bool = Field(default=True, description="فعال‌سازی ممیزی برخط مراجع")


class TamperingReport(BaseModel):
    """Adversarial character-level tampering inspection."""

    detected: bool = False
    severity: Literal["none", "low", "medium", "high"] = "none"
    zero_width_count: int = 0
    kashida_count: int = 0
    homoglyph_count: int = 0
    arabic_norm_count: int = 0
    findings: list[str] = Field(default_factory=list)
    xray_preview: str | None = None


class LayerDetail(BaseModel):
    """Individual analytical layer output."""

    score: float = Field(..., ge=0.0, le=100.0)
    status_label: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    evidence: list[str] = Field(default_factory=list)


class LayerScores(BaseModel):
    """Scores and evidence across the four RADIN layers."""

    statistical: LayerDetail
    stylometry: LayerDetail
    crosslingual: LayerDetail
    citation: LayerDetail


class ParagraphEvidence(BaseModel):
    """Paragraph-level risk attribution for explainable highlighting."""

    index: int
    text: str
    risk_score: float = Field(..., ge=0.0, le=100.0)
    label: Literal["low", "medium", "high"]
    reasons: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


class SentenceEvidence(BaseModel):
    """Sentence-level risk and perplexity/burstiness point for fine-grained XAI."""

    index: int
    paragraph_index: int
    text: str
    word_count: int
    ppl: float
    risk_score: float = Field(..., ge=0.0, le=100.0)
    label: Literal["low", "medium", "high"]
    flags: list[str] = Field(default_factory=list)


class FeatureContribution(BaseModel):
    """SHAP-style directional feature attribution driving overall risk score."""

    feature: str
    layer: str
    impact: float
    detail: str


class SectionPoint(BaseModel):
    """Section/chapter-level stylometric profile point."""

    label: str
    word_count: int
    ttr: float
    avg_sentence_len: float
    style_shift_score: float = Field(..., ge=0.0, le=100.0)


class CitationResult(BaseModel):
    """Verification result for a single bibliographic reference."""

    raw: str
    extracted_title: str | None = None
    extracted_year: str | None = None
    extracted_doi: str | None = None
    status: Literal["verified", "mismatch", "not_found", "persian_manual_check"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    source: str
    matched_title: str | None = None
    matched_url: str | None = None
    explanation: str


class DocumentStats(BaseModel):
    """Basic structural metrics of the analyzed document."""

    char_count: int
    word_count: int
    sentence_count: int
    paragraph_count: int
    reference_count: int


class AnalysisReport(BaseModel):
    """Complete explainable RADIN evaluation report."""

    title: str | None = None
    runtime_mode: Literal["gpu_cuda", "cpu_light"]
    processing_time_ms: int
    overall_risk_score: float = Field(..., ge=0.0, le=100.0)
    risk_level: Literal["low", "medium", "high"]
    verdict_title: str
    verdict_summary: str
    confidence_note: str
    disclaimer: str
    tampering_report: TamperingReport
    layer_scores: LayerScores
    paragraphs: list[ParagraphEvidence]
    sentences: list[SentenceEvidence] = Field(default_factory=list)
    feature_contributions: list[FeatureContribution] = Field(default_factory=list)
    section_stylometry: list[SectionPoint]
    citations: list[CitationResult]
    document_stats: DocumentStats
