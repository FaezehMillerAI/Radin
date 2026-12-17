"""Automated verification suite for all 6 RADIN benchmark scenarios."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ["RADIN_LIGHT_MODE"] = "1"
os.environ["RADIN_LIVE_CITATIONS"] = "0"

from app.pipeline.aggregator import RadinPipeline  # noqa: E402
from app.pipeline.preprocessor import inspect_and_clean_text, split_body_and_references  # noqa: E402

DATA_PATH = Path(__file__).resolve().parent.parent / "app" / "data" / "demo_cases.json"
DEMO_CASES = {item["id"]: item for item in json.loads(DATA_PATH.read_text(encoding="utf-8"))}


@pytest.mark.asyncio
async def test_human_original_is_low_risk() -> None:
    pipeline = RadinPipeline()
    case = DEMO_CASES["human_original"]
    report = await pipeline.analyze_text(case["text"], title=case["title"])

    assert report.risk_level == "low"
    assert report.overall_risk_score <= 31.0
    assert report.tampering_report.detected is False
    assert len(report.sentences) > 0
    assert len(report.feature_contributions) > 0
    assert any(c.status == "verified" for c in report.citations)


@pytest.mark.asyncio
async def test_ai_raw_is_high_risk() -> None:
    pipeline = RadinPipeline()
    case = DEMO_CASES["ai_raw"]
    report = await pipeline.analyze_text(case["text"], title=case["title"])

    assert report.risk_level == "high"
    assert report.overall_risk_score >= 65.0
    assert report.layer_scores.statistical.score >= 65.0


@pytest.mark.asyncio
async def test_mt_english_to_persian_triggers_crosslingual() -> None:
    pipeline = RadinPipeline()
    case = DEMO_CASES["mt_english_to_persian"]
    report = await pipeline.analyze_text(case["text"], title=case["title"])

    assert report.layer_scores.crosslingual.score >= 55.0
    assert report.overall_risk_score >= 60.0


@pytest.mark.asyncio
async def test_human_ai_edited_avoids_high_false_positive() -> None:
    pipeline = RadinPipeline()
    case = DEMO_CASES["human_ai_edited"]
    report = await pipeline.analyze_text(case["text"], title=case["title"])

    assert report.risk_level in {"low", "medium"}
    assert report.overall_risk_score < 64.0


@pytest.mark.asyncio
async def test_hallucinated_citations_detected_alongside_real_ones() -> None:
    pipeline = RadinPipeline()
    case = DEMO_CASES["hallucinated_citations"]
    report = await pipeline.analyze_text(case["text"], title=case["title"])

    verified = [c for c in report.citations if c.status == "verified"]
    not_found = [c for c in report.citations if c.status == "not_found"]
    assert len(verified) == 2
    assert len(not_found) == 2
    assert report.layer_scores.citation.score >= 45.0
    assert report.overall_risk_score >= 65.0


@pytest.mark.asyncio
async def test_adversarial_tampering_detected_and_cleaned() -> None:
    pipeline = RadinPipeline()
    case = DEMO_CASES["adversarial_tampered"]
    report = await pipeline.analyze_text(case["text"], title=case["title"])

    assert report.tampering_report.detected is True
    assert report.tampering_report.zero_width_count >= 3
    assert report.tampering_report.kashida_count >= 5
    assert report.tampering_report.homoglyph_count >= 3
    assert report.tampering_report.xray_preview is not None
    assert "⟦" in report.tampering_report.xray_preview
    assert report.risk_level == "high"


def test_preprocessor_splits_body_and_references() -> None:
    sample = "این متن مقدمه پژوهش است.\n\nفهرست منابع\n1. Doe, J. 2022. Sample Paper. https://doi.org/10.1000/xyz\n2. علی‌زاده، رضا. ۱۴۰۰. مقاله نمونه."
    clean, report = inspect_and_clean_text(sample)
    body, refs = split_body_and_references(clean)

    assert report.detected is False
    assert "مقدمه پژوهش" in body
    assert len(refs) == 2
