"""Layer 2: Intra-Document & Section-Level Stylometric Analysis."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np

from app.pipeline.preprocessor import tokenize_persian
from app.schemas import SectionPoint

PERSIAN_FUNCTION_WORDS: list[str] = [
    "و",
    "در",
    "به",
    "از",
    "که",
    "با",
    "را",
    "این",
    "آن",
    "برای",
    "تا",
    "بر",
    "اما",
    "یا",
    "اگر",
    "زیرا",
    "چون",
    "همچون",
    "همچنین",
    "بنابراین",
    "می",
    "است",
    "بود",
    "شد",
    "شود",
    "خود",
    "ما",
    "آنها",
    "همه",
    "هر",
]

SECTION_HEADING_RE = re.compile(
    r"^(?:فصل\s+[اولدومسومچهارمپنجم\d]+|مقدمه|پیشینه\s+پژوهش|روش\s+پژوهش|روش‌شناسی|یافته‌ها|بحث\s+و\s+نتیجه‌گیری|نتیجه‌گیری|چکیده)\b",
    re.MULTILINE,
)


def _cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    return max(0.0, min(1.0, 1.0 - sim))


def _style_vector(words: list[str], sentences: list[str]) -> tuple[np.ndarray, float, float]:
    n = max(1, len(words))
    counts = Counter(words)
    func_freqs = [counts[fw] / n for fw in PERSIAN_FUNCTION_WORDS]

    # Moving-average or normalized Type-Token Ratio (stabilized for paragraph length)
    ttr = len(counts) / n
    mattr_like = len(counts) / (n ** 0.78) if n > 0 else 0.0

    sent_lens = [max(1, len(tokenize_persian(s))) for s in sentences] or [n]
    avg_sl = float(np.mean(sent_lens))

    vec = np.array(func_freqs + [ttr, min(avg_sl / 40.0, 1.5)], dtype=float)
    return vec, round(ttr, 3), round(avg_sl, 1)


class StylometryAnalyzer:
    """Detects intra-document stylistic anomalies and sudden chapter/section shifts."""

    def analyze(
        self, paragraphs: list[dict[str, Any]]
    ) -> tuple[float, dict[str, Any], list[str], list[SectionPoint], list[dict[str, Any]]]:
        """Compute section stylometry, style-shift distances, and per-paragraph scores."""
        if not paragraphs:
            return 10.0, {}, ["متن کافی برای تحلیل سبک‌سنجی وجود ندارد."], [], []

        # Group paragraphs into sections (either by headings or balanced chunks)
        sections: list[dict[str, Any]] = []
        current_label = "بخش ۱"
        current_paras: list[dict[str, Any]] = []

        for p in paragraphs:
            first_line = p["text"].splitlines()[0].strip()
            if SECTION_HEADING_RE.match(first_line) and len(first_line) <= 70:
                if current_paras:
                    sections.append({"label": current_label, "paras": current_paras})
                current_label = first_line[:35]
                current_paras = [p]
            else:
                current_paras.append(p)
        if current_paras:
            sections.append({"label": current_label, "paras": current_paras})

        # If document has no explicit headings and >= 3 paragraphs, split into 3–4 logical segments
        if len(sections) == 1 and len(paragraphs) >= 3:
            sections = []
            num_chunks = min(4, len(paragraphs))
            chunk_size = max(1, len(paragraphs) // num_chunks)
            for i in range(0, len(paragraphs), chunk_size):
                chunk = paragraphs[i : i + chunk_size]
                sections.append({"label": f"قطعه {len(sections) + 1}", "paras": chunk})

        section_vectors: list[np.ndarray] = []
        section_points: list[SectionPoint] = []
        all_ttrs: list[float] = []
        all_avg_sls: list[float] = []

        for idx, sec in enumerate(sections):
            sec_words = [w for p in sec["paras"] for w in p["words"]]
            sec_sents = [s for p in sec["paras"] for s in p["sentences"]]
            vec, ttr, avg_sl = _style_vector(sec_words, sec_sents)
            section_vectors.append(vec)
            all_ttrs.append(ttr)
            all_avg_sls.append(avg_sl)

            shift = 0.0
            if idx > 0:
                dist = _cosine_distance(section_vectors[idx - 1], vec)
                shift = round(min(100.0, dist * 280.0), 1)

            section_points.append(
                SectionPoint(
                    label=sec["label"],
                    word_count=len(sec_words),
                    ttr=ttr,
                    avg_sentence_len=avg_sl,
                    style_shift_score=shift,
                )
            )

        max_shift = max((sp.style_shift_score for sp in section_points), default=0.0)
        avg_shift = float(np.mean([sp.style_shift_score for sp in section_points[1:]])) if len(section_points) > 1 else 0.0
        mean_ttr = float(np.mean(all_ttrs)) if all_ttrs else 0.65
        ttr_std = float(np.std(all_ttrs)) if len(all_ttrs) > 1 else 0.05

        # Compute per-paragraph stylometric anomaly relative to document baseline
        doc_words = [w for p in paragraphs for w in p["words"]]
        doc_sents = [s for p in paragraphs for s in p["sentences"]]
        doc_vec, doc_ttr, doc_sl = _style_vector(doc_words, doc_sents)

        para_flags: list[dict[str, Any]] = []
        para_scores: list[float] = []
        for p in paragraphs:
            p_vec, p_ttr, p_sl = _style_vector(p["words"], p["sentences"])
            dist_from_doc = _cosine_distance(doc_vec, p_vec)
            # Detect overly polished / template-like paragraph (very consistent medium-long sentences + high TTR uniformity)
            sl_anomaly = max(0.0, min(35.0, abs(p_sl - 22.0) < 3.5 and 18.0 or 6.0))
            shift_signal = min(75.0, dist_from_doc * 220.0)
            p_score = max(5.0, min(90.0, 0.65 * shift_signal + 0.35 * sl_anomaly))
            para_scores.append(p_score)

            reasons: list[str] = []
            if dist_from_doc > 0.18 and len(paragraphs) > 1:
                reasons.append("انحراف سبکی محسوس نسبت به میانگین کلمات کارکردی و نحو کل سند")
            if 19.0 <= p_sl <= 27.0 and p["word_count"] >= 45:
                reasons.append(f"طول میانگین جملات بسیار متقارن و قالبی ({p_sl} واژه در جمله)")
            para_flags.append(
                {
                    "index": p["index"],
                    "stylometry_score": round(p_score, 1),
                    "ttr": p_ttr,
                    "avg_sentence_len": p_sl,
                    "reasons": reasons,
                }
            )

        # Overall Layer 2 score combines cross-section shift & stylistic homogeneity
        homogeneity_signal = max(0.0, min(60.0, (0.09 - ttr_std) * 450.0)) if len(section_points) > 1 else 20.0
        shift_component = min(85.0, max_shift * 0.65 + avg_shift * 0.35)
        layer_score = max(8.0, min(92.0, 0.60 * shift_component + 0.40 * homogeneity_signal))

        evidence: list[str] = [
            f"تعداد بخش‌های تحلیل‌شده: {len(section_points)} | میانگین تنوع واژگانی (TTR): {mean_ttr:.2f}",
        ]
        if max_shift >= 35.0:
            shifted = max(section_points, key=lambda x: x.style_shift_score)
            evidence.append(
                f"جهش سبکی قابل توجه در «{shifted.label}» (شاخص تغییر سبک: {shifted.style_shift_score}/100)."
            )
        else:
            evidence.append(f"بیشینه تغییر سبک بین بخش‌ها: {max_shift:.1f} از ۱۰۰ (یکنواختی/تغییر ملایم).")

        metrics = {
            "sections_analyzed": len(section_points),
            "mean_ttr": round(mean_ttr, 3),
            "doc_avg_sentence_len": doc_sl,
            "max_style_shift": round(max_shift, 1),
            "avg_style_shift": round(avg_shift, 1),
        }
        return round(layer_score, 1), metrics, evidence, section_points, para_flags
