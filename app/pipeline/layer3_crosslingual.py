"""Layer 3: Machine Translation & Bilingual Heterogeneity Evidence Analyzer."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from app.config import settings

# Structural calques and English-to-Persian machine translation patterns
MT_PASSIVE_PATTERNS: list[str] = [
    r"انجام\s+داده\s+شده\s+است",
    r"مورد\s+بررسی\s+قرار\s+گرفته\s+است",
    r"مورد\s+تجزیه\s+و\s+تحلیل\s+قرار\s+گرفت",
    r"نشان\s+داده\s+شده\s+است\s+که",
    r"توسط\s+[\u0600-\u06FF\s]{2,25}\s+(?:انجام|طراحی|پیشنهاد|توسعه|ارائه)\s+(?:شده|گردیده)\s+است",
    r"استفاده\s+شده\s+است",
    r"مشاهده\s+شده\s+است",
    r"گزارش\s+شده\s+است",
]

MT_CALQUE_PHRASES: list[str] = [
    "این مطالعه به بررسی",
    "این پژوهش به بررسی",
    "در حالی که",
    "به طرز چشمگیری",
    "به طور قابل توجهی",
    "در مقایسه با",
    "به منظور درک بهتر",
    "نقش کلیدی ایفا می‌کند",
    "نقش مهمی ایفا می‌کند",
    "با این حال،",
    "به عبارت دیگر،",
    "به‌طور فزاینده‌ای",
    "به طور فزاینده ای",
    "یک چالش بزرگ",
    "یک ابزار قدرتمند",
    "در نتیجه، این",
    "علاوه بر این،",
    "با توجه به این واقعیت که",
]


class CrossLingualAnalyzer:
    """Evaluates probabilistic evidence of English-to-Persian machine translation."""

    def __init__(self) -> None:
        self._embed_model: Any = None
        self._embed_failed = False

    def _ensure_labse(self) -> bool:
        """Lazy-load LaBSE on GPU CUDA when available."""
        if settings.light_mode or self._embed_failed:
            return False
        if self._embed_model is not None:
            return True
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            if not torch.cuda.is_available():
                self._embed_failed = True
                return False
            self._embed_model = SentenceTransformer(settings.embed_model, device="cuda")
            return True
        except Exception:
            self._embed_failed = True
            return False

    def analyze(
        self, paragraphs: list[dict[str, Any]]
    ) -> tuple[float, dict[str, Any], list[str], list[dict[str, Any]]]:
        """Return probabilistic MT evidence (layer_score, metrics, evidence, paragraph_details)."""
        use_labse = self._ensure_labse()

        total_passives = 0
        total_calques = 0
        total_words = 0
        para_details: list[dict[str, Any]] = []
        semantic_uniformities: list[float] = []

        for p in paragraphs:
            text = p["text"]
            w_count = max(1, p["word_count"])
            total_words += w_count

            passive_hits = 0
            for pat in MT_PASSIVE_PATTERNS:
                passive_hits += len(re.findall(pat, text))
            calque_hits = [c for c in MT_CALQUE_PHRASES if c in text]

            total_passives += passive_hits
            total_calques += len(calque_hits)

            # Literal "یک + صفت/اسم" translation artifact density
            yek_calques = len(re.findall(r"\bیک\s+[\u0600-\u06FF]+\s+(?:مهم|جدید|قوی|اساسی|کلیدی|بزرگ|پیچیده)\b", text))

            density = ((passive_hits * 1.4 + len(calque_hits) + yek_calques * 0.9) / w_count) * 100.0
            base_score = min(92.0, density * 14.5 + passive_hits * 5.0 + len(calque_hits) * 4.5)

            sem_sim_std: float | None = None
            if use_labse and len(p["sentences"]) >= 3:
                embs = self._embed_model.encode(p["sentences"], normalize_embeddings=True)
                sims = [float(np.dot(embs[i], embs[i + 1])) for i in range(len(embs) - 1)]
                if sims:
                    sem_sim_std = float(np.std(sims))
                    mean_sim = float(np.mean(sims))
                    semantic_uniformities.append(mean_sim)
                    if mean_sim > 0.62 and sem_sim_std < 0.08:
                        base_score = min(95.0, base_score + 16.0)

            reasons: list[str] = []
            if passive_hits >= 2:
                reasons.append(f"تراکم بالای ساختارهای مجهول و گرته‌برداری ترجمه‌ای ({passive_hits} مورد)")
            if len(calque_hits) >= 2:
                reasons.append(f"الگوهای واژگانی منطبق با ترجمه ماشینی انگلیسی←فارسی («{'»، «'.join(calque_hits[:2])}»)")
            if yek_calques >= 1:
                reasons.append("کاربرد ناهمگون ساختارهای توصیفی گرته‌برداری‌شده از زبان انگلیسی")

            para_details.append(
                {
                    "index": p["index"],
                    "crosslingual_score": round(max(4.0, base_score), 1),
                    "passive_hits": passive_hits,
                    "calque_count": len(calque_hits),
                    "reasons": reasons,
                }
            )

        layer_score = float(np.mean([d["crosslingual_score"] for d in para_details])) if para_details else 10.0
        evidence: list[str] = []
        if total_passives == 0 and total_calques <= 1:
            evidence.append("شواهد معناداری از گرته‌برداری ترجمه ماشینی مشاهده نشد (ساختار نحوی طبیعی فارسی).")
        else:
            if total_passives > 0:
                evidence.append(f"شناسایی {total_passives} ساختار مجهولِ متداول در خروجی ترجمه ماشینی انگلیسی به فارسی.")
            if total_calques > 0:
                evidence.append(f"شناسایی {total_calques} الگوی گرته‌برداری نحوی و پیونددهنده‌های ترجمه‌ای.")
            if layer_score >= 55:
                evidence.append(
                    "ارزیابی احتمالاتی: شواهد متوسط تا قوی برای ترجمه ماشینی یا بازنویسی دوزبانه وجود دارد (نیازمند بررسی داور)."
                )
            else:
                evidence.append("ارزیابی احتمالاتی: شواهد خفیف ناهمگونی دوزبانه (می‌تواند ناشی از سبک نگارش علمی باشد).")

        if use_labse and semantic_uniformities:
            evidence.append(
                f"یکنواختی بردار معنایی دوزبانه (LaBSE): میانگین همسانی بین‌جمله‌ای {float(np.mean(semantic_uniformities)):.2f}"
            )

        metrics = {
            "engine": "labse_cuda" if use_labse else "structural_calque",
            "passive_constructions": total_passives,
            "calque_phrases": total_calques,
            "evidence_strength": "قوی" if layer_score >= 60 else ("متوسط" if layer_score >= 35 else "ضعیف"),
        }
        return round(layer_score, 1), metrics, evidence, para_details
