"""Calibrated Bayesian-style 4-Layer Evidence Aggregator for RADIN."""

from __future__ import annotations

import math
import re
import time
from typing import Any

from app.config import settings
from app.pipeline.layer1_statistical import StatisticalAnalyzer
from app.pipeline.layer2_stylometry import StylometryAnalyzer
from app.pipeline.layer3_crosslingual import (
    MT_CALQUE_PHRASES,
    MT_PASSIVE_PATTERNS,
    CrossLingualAnalyzer,
)
from app.pipeline.layer4_citations import CitationVerifier
from app.pipeline.preprocessor import (
    inspect_and_clean_text,
    split_body_and_references,
    split_paragraphs_and_sentences,
)
from app.schemas import (
    AnalysisReport,
    DocumentStats,
    FeatureContribution,
    LayerDetail,
    LayerScores,
    ParagraphEvidence,
    SentenceEvidence,
)


def _layer_status_label(score: float) -> str:
    if score <= 31.0:
        return "طبیعی / بدون شاهد قابل توجه"
    if score <= 64.0:
        return "شواهد متوسط / مرزی"
    return "هشدار بالا"


def _sigmoid_calibrate(raw_score: float) -> float:
    """Apply gentle logistic (Platt-like) calibration centered around 48."""
    z = (raw_score - 48.0) / 16.0
    prob = 1.0 / (1.0 + math.exp(-z))
    return round(max(3.0, min(98.0, prob * 100.0)), 1)


class RadinPipeline:
    """End-to-end orchestrator across Preprocessing and all 4 RADIN layers."""

    def __init__(self) -> None:
        self.layer1 = StatisticalAnalyzer()
        self.layer2 = StylometryAnalyzer()
        self.layer3 = CrossLingualAnalyzer()
        self.layer4 = CitationVerifier()

    async def analyze_text(
        self,
        raw_text: str,
        title: str | None = None,
        check_citations: bool = True,
    ) -> AnalysisReport:
        t0 = time.perf_counter()

        clean_text, tampering = inspect_and_clean_text(raw_text)
        body_text, references = split_body_and_references(clean_text)
        paragraphs = split_paragraphs_and_sentences(body_text or clean_text)

        # Execute analytical layers
        l1_score, l1_metrics, l1_ev, l1_paras = self.layer1.analyze(paragraphs)
        l2_score, l2_metrics, l2_ev, section_points, l2_paras = self.layer2.analyze(paragraphs)
        l3_score, l3_metrics, l3_ev, l3_paras = self.layer3.analyze(paragraphs)

        if check_citations:
            l4_score, l4_metrics, l4_ev, citation_results = await self.layer4.verify_all(references)
        else:
            l4_score, l4_metrics, l4_ev, citation_results = (
                0.0,
                {"total_references": len(references), "skipped": True},
                ["ممیزی برخط مراجع غیرفعال شده بود."],
                [],
            )

        # Combine per-paragraph explainable evidence & build sentence-level XAI items
        para_evidences: list[ParagraphEvidence] = []
        sentence_evidences: list[SentenceEvidence] = []
        sent_global_idx = 0

        for idx, p in enumerate(paragraphs):
            p1 = l1_paras[idx] if idx < len(l1_paras) else {"stat_score": l1_score, "reasons": [], "sentence_metrics": []}
            p2 = l2_paras[idx] if idx < len(l2_paras) else {"stylometry_score": l2_score, "reasons": []}
            p3 = l3_paras[idx] if idx < len(l3_paras) else {"crosslingual_score": l3_score, "reasons": []}

            combined_p = (
                0.48 * p1["stat_score"]
                + 0.22 * p2["stylometry_score"]
                + 0.30 * p3["crosslingual_score"]
            )
            p_score = round(max(4.0, min(97.0, combined_p)), 1)
            reasons = list(dict.fromkeys(p1.get("reasons", []) + p2.get("reasons", []) + p3.get("reasons", [])))
            if not reasons:
                if p_score <= settings.low_risk_max:
                    reasons = ["الگوی نگارشی طبیعی، تنوع واژگانی مناسب و عدم شناسایی کلیشه‌های ماشینی"]
                else:
                    reasons = ["ساختار نسبی متقارن؛ نیازمند تطبیق با سایر بخش‌های سند"]

            p_label = "low" if p_score <= settings.low_risk_max else ("medium" if p_score <= settings.medium_risk_max else "high")
            para_evidences.append(
                ParagraphEvidence(
                    index=p["index"],
                    text=p["text"],
                    risk_score=p_score,
                    label=p_label,  # type: ignore[arg-type]
                    reasons=reasons,
                    metrics={
                        "statistical": p1.get("stat_score"),
                        "stylometry": p2.get("stylometry_score"),
                        "crosslingual": p3.get("crosslingual_score"),
                    },
                )
            )

            for sm in p1.get("sentence_metrics", []):
                s_text = sm["text"]
                s_flags = list(sm.get("flags", []))
                mt_passives = sum(len(re.findall(pat, s_text)) for pat in MT_PASSIVE_PATTERNS)
                mt_calques = [c for c in MT_CALQUE_PHRASES if c in s_text]
                mt_boost = mt_passives * 18.0 + len(mt_calques) * 14.0
                if mt_passives > 0:
                    s_flags.append("ساختار مجهولِ گرته‌برداری ترجمه")
                if mt_calques:
                    s_flags.append(f"گرته‌برداری ترجمه‌ای: «{mt_calques[0]}»")

                s_risk = round(max(4.0, min(98.0, 0.72 * sm["stat_score"] + 0.28 * p_score + mt_boost)), 1)
                s_label = "low" if s_risk <= settings.low_risk_max else ("medium" if s_risk <= settings.medium_risk_max else "high")
                if not s_flags:
                    s_flags = ["ساختار طبیعی جمله"] if s_label == "low" else ["الگوی یکنواخت جمله"]

                sentence_evidences.append(
                    SentenceEvidence(
                        index=sent_global_idx,
                        paragraph_index=p["index"],
                        text=s_text,
                        word_count=sm["word_count"],
                        ppl=sm["ppl"],
                        risk_score=s_risk,
                        label=s_label,  # type: ignore[arg-type]
                        flags=list(dict.fromkeys(s_flags)),
                    )
                )
                sent_global_idx += 1

        # Bayesian-like weighted fusion
        has_auditable_refs = bool(
            citation_results
            and any(c.status in {"verified", "mismatch", "not_found"} for c in citation_results)
        )
        if has_auditable_refs:
            weighted_raw = (
                settings.weight_statistical * l1_score
                + settings.weight_stylometry * l2_score
                + settings.weight_crosslingual * l3_score
                + settings.weight_citation * l4_score
            )
        else:
            # Re-normalize weights across text layers when no auditable Latin/DOI references exist
            w_sum = settings.weight_statistical + settings.weight_stylometry + settings.weight_crosslingual
            weighted_raw = (
                (settings.weight_statistical / w_sum) * l1_score
                + (settings.weight_stylometry / w_sum) * l2_score
                + (settings.weight_crosslingual / w_sum) * l3_score
            )

        # Noisy-OR escalation for direct Persian LLM statistical evidence
        if l1_score >= 78.0:
            weighted_raw = max(weighted_raw, 0.72 * l1_score + 0.28 * weighted_raw)
        elif l1_score >= 58.0:
            weighted_raw = max(weighted_raw, 0.50 * l1_score + 0.50 * weighted_raw)

        # Strong cross-lingual or citation hallucination escalation
        if l3_score >= 68.0:
            weighted_raw = max(weighted_raw, 0.55 * l3_score + 0.45 * weighted_raw)
        if has_auditable_refs and l4_metrics.get("not_found", 0) >= 1 and l4_score >= 45.0:
            weighted_raw = max(weighted_raw, 0.45 * l4_score + 0.55 * weighted_raw + 10.0)

        # Tampering boost
        if tampering.detected:
            boost = 18.0 if tampering.severity == "high" else 10.0
            weighted_raw = min(98.0, weighted_raw + boost)

        overall_score = _sigmoid_calibrate(weighted_raw)

        # Enforce guardrails so genuine human texts stay low and hallucinated/tampered texts surface clearly
        if tampering.detected and overall_score < 66.0:
            overall_score = 71.5
        if has_auditable_refs and l4_metrics.get("not_found", 0) >= 2 and overall_score < 68.0:
            overall_score = 74.0

        if overall_score <= settings.low_risk_max:
            risk_level = "low"
            verdict_title = "نگارش طبیعی و اصیل — ریسک پایین"
            verdict_summary = (
                "در تحلیل چهارلایه رادین، شواهد قابل توجهی از تولید ماشینی، ترجمه معکوس یا استناد جعلی مشاهده نشد. "
                "تغییرات طول جملات و سبک نگارش در محدوده طبیعی متون پژوهشی انسانی قرار دارد."
            )
        elif overall_score <= settings.medium_risk_max:
            risk_level = "medium"
            verdict_title = "شواهد ویراستاری یا بازنویسی مرزی — ریسک متوسط"
            verdict_summary = (
                "برخی بخش‌های متن دارای تقارن سبکی، اصلاح نگارشی یا نشانه‌های جزئی بازنویسی هستند، اما شواهد کافی "
                "برای انتساب قطعی به تولید تمام‌ماشینی وجود ندارد. این الگو معمولاً منطبق با «ویراستاری صوری یا بازنویسی جمله‌به‌جمله با ابزارهای کمکی» است."
            )
        else:
            risk_level = "high"
            verdict_title = "ریسک بالای تولید ماشینی یا تخلف استنادی — نیازمند بررسی داور"
            verdict_summary = (
                "هم‌گرایی شواهد در لایه‌های چندگانه (الگوهای آماری-زبانی، شواهد ترجمه ماشینی، دستکاری کاراکتری یا مراجع تاییدنشده) "
                "نشان‌دهنده ریسک بالای استفاده غیرمتعارف از هوش مصنوعی در تدوین این سند است."
            )

        # SHAP-style directional feature attributions
        feature_contributions = self._build_feature_contributions(
            tampering=tampering,
            l1_metrics=l1_metrics,
            l2_metrics=l2_metrics,
            l3_score=l3_score,
            l3_metrics=l3_metrics,
            l4_metrics=l4_metrics,
            has_auditable_refs=has_auditable_refs,
        )

        total_words = sum(p["word_count"] for p in paragraphs)
        total_sents = sum(len(p["sentences"]) for p in paragraphs)
        runtime_mode = "cpu_light" if l1_metrics.get("engine") == "cpu_statistical" else "gpu_cuda"
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        return AnalysisReport(
            title=title,
            runtime_mode=runtime_mode,  # type: ignore[arg-type]
            processing_time_ms=elapsed_ms,
            overall_risk_score=overall_score,
            risk_level=risk_level,  # type: ignore[arg-type]
            verdict_title=verdict_title,
            verdict_summary=verdict_summary,
            confidence_note=(
                f"تحلیل در حالت {'شتاب‌دهنده GPU (CUDA)' if runtime_mode == 'gpu_cuda' else 'هسته آماری سریع (CPU)'} "
                f"بر روی {len(paragraphs)} پاراگراف ({total_words} واژه) و {len(references)} مرجع انجام شد."
            ),
            disclaimer=(
                "تبصره اخلاق پژوهش: خروجی سامانه رادین صرفاً «کارنامه شواهد پشتیبان تصمیم» است و به تنهایی حکم قطعی تخلف محسوب نمی‌شود؛ "
                "قضاوت نهایی منحصراً بر عهده داوران و کمیته اخلاق دانشگاه است."
            ),
            tampering_report=tampering,
            layer_scores=LayerScores(
                statistical=LayerDetail(
                    score=l1_score,
                    status_label=_layer_status_label(l1_score),
                    metrics=l1_metrics,
                    evidence=l1_ev,
                ),
                stylometry=LayerDetail(
                    score=l2_score,
                    status_label=_layer_status_label(l2_score),
                    metrics=l2_metrics,
                    evidence=l2_ev,
                ),
                crosslingual=LayerDetail(
                    score=l3_score,
                    status_label=_layer_status_label(l3_score),
                    metrics=l3_metrics,
                    evidence=l3_ev,
                ),
                citation=LayerDetail(
                    score=l4_score,
                    status_label="بدون مرجع" if not references else _layer_status_label(l4_score),
                    metrics=l4_metrics,
                    evidence=l4_ev,
                ),
            ),
            paragraphs=para_evidences,
            sentences=sentence_evidences,
            feature_contributions=feature_contributions,
            section_stylometry=section_points,
            citations=citation_results,
            document_stats=DocumentStats(
                char_count=len(clean_text),
                word_count=total_words,
                sentence_count=total_sents,
                paragraph_count=len(paragraphs),
                reference_count=len(references),
            ),
        )

    def _build_feature_contributions(
        self,
        tampering: Any,
        l1_metrics: dict[str, Any],
        l2_metrics: dict[str, Any],
        l3_score: float,
        l3_metrics: dict[str, Any],
        l4_metrics: dict[str, Any],
        has_auditable_refs: bool,
    ) -> list[FeatureContribution]:
        """Construct SHAP-like directional feature attributions sorted by absolute impact."""
        contribs: list[FeatureContribution] = []

        cliches = int(l1_metrics.get("cliche_count", 0))
        if cliches > 0:
            contribs.append(
                FeatureContribution(
                    feature="کلیشه‌های گفتمانی LLM",
                    layer="لایه ۱ (آماری)",
                    impact=round(min(28.0, 6.0 + cliches * 4.5), 1),
                    detail=f"شناسایی {cliches} عبارت قالبی پرتکرار مدل‌های زبانی در متن.",
                )
            )

        burstiness = float(l1_metrics.get("burstiness_index", 50.0))
        if burstiness < 48.0:
            contribs.append(
                FeatureContribution(
                    feature="یکنواختی طول جملات (Burstiness پایین)",
                    layer="لایه ۱ (آماری)",
                    impact=round(min(24.0, (48.0 - burstiness) * 0.75 + 4.0), 1),
                    detail=f"شاخص جهش‌پذیری {burstiness:.1f} نشان‌دهنده ریتم یکنواخت ماشینی است.",
                )
            )
        else:
            contribs.append(
                FeatureContribution(
                    feature="تنوع طبیعی طول جملات (Burstiness بالا)",
                    layer="لایه ۱ (آماری)",
                    impact=round(-min(18.0, (burstiness - 45.0) * 0.45 + 4.0), 1),
                    detail=f"نوسان طبیعی جملات (شاخص {burstiness:.1f}) هم‌راستا با نگارش انسانی است.",
                )
            )

        humans = int(l1_metrics.get("human_marker_count", 0))
        if humans > 0:
            contribs.append(
                FeatureContribution(
                    feature="نشانگرهای روش‌پژوهی و استدلال انسانی",
                    layer="لایه ۱ (آماری)",
                    impact=round(-min(22.0, 5.5 + humans * 4.0), 1),
                    detail=f"وجود {humans} نشانگر اصیل پژوهشی (محدودیت، آزمون فرضیه، تحلیل داده).",
                )
            )

        mt_artifacts = int(l3_metrics.get("passive_constructions", 0)) + int(
            l3_metrics.get("calque_phrases", 0)
        )
        if mt_artifacts > 0 and l3_score >= 30.0:
            contribs.append(
                FeatureContribution(
                    feature="گرته‌برداری و ساختارهای ترجمه ماشینی",
                    layer="لایه ۳ (دوزبانه)",
                    impact=round(min(30.0, 5.0 + mt_artifacts * 3.8), 1),
                    detail=f"کشف {mt_artifacts} الگوی مجهول ترجمه‌ای و گرته‌برداری انگلیسی←فارسی.",
                )
            )
        elif l3_score <= 22.0:
            contribs.append(
                FeatureContribution(
                    feature="نحو طبیعی زبان فارسی (عدم گرته‌برداری)",
                    layer="لایه ۳ (دوزبانه)",
                    impact=-11.5,
                    detail="ساختار جملات فاقد نشانه‌های ترجمه ماشینی معکوس است.",
                )
            )

        max_shift = float(l2_metrics.get("max_style_shift", 0.0))
        if max_shift >= 30.0:
            contribs.append(
                FeatureContribution(
                    feature="جهش سبکی بین بخش‌های سند",
                    layer="لایه ۲ (سبک‌سنجی)",
                    impact=round(min(22.0, (max_shift - 20.0) * 0.45), 1),
                    detail=f"تغییر ناگهانی کلمات کارکردی و نحو به میزان {max_shift:.1f}٪ بین بخش‌ها.",
                )
            )

        if has_auditable_refs:
            bad_refs = int(l4_metrics.get("not_found", 0)) + int(l4_metrics.get("mismatch", 0))
            good_refs = int(l4_metrics.get("verified", 0))
            if bad_refs > 0:
                contribs.append(
                    FeatureContribution(
                        feature="استنادهای جعلی / تاییدنشده",
                        layer="لایه ۴ (مراجع)",
                        impact=round(min(34.0, bad_refs * 16.0), 1),
                        detail=f"شناسایی {bad_refs} مرجع ناموجود یا دارای مغایرت در Crossref/OpenAlex.",
                    )
                )
            if good_refs > 0:
                contribs.append(
                    FeatureContribution(
                        feature="مراجع معتبر تاییدشده (DOI/Crossref)",
                        layer="لایه ۴ (مراجع)",
                        impact=round(-min(16.0, good_refs * 6.5), 1),
                        detail=f"تطابق کامل {good_refs} مرجع علمی با پایگاه‌های استنادی بین‌المللی.",
                    )
                )

        if tampering.detected:
            contribs.append(
                FeatureContribution(
                    feature="دستکاری کاراکتری و حمله متخاصم",
                    layer="پیش‌پردازش امنیتی",
                    impact=28.0 if tampering.severity == "high" else 18.0,
                    detail="تزریق کاراکترهای نامرئی، کشیده یا حروف هم‌شکل سیریلیک برای فریب سامانه.",
                )
            )

        contribs.sort(key=lambda c: abs(c.impact), reverse=True)
        return contribs[:8]
