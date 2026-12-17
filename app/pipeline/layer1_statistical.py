"""Layer 1: Statistical-Linguistic Analysis (Perplexity, Burstiness & Discourse Uniformity).

Uses NVIDIA CUDA + HuggingFace causal LMs (Qwen2.5-1.5B Observer/Performer) when GPU is available,
and falls back cleanly to a calibrated statistical-entropy + Persian discourse-marker engine on CPU.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np

from app.config import settings
from app.pipeline.preprocessor import tokenize_persian

# Common Persian LLM structural/discourse clichés (high signal when dense)
PERSIAN_LLM_CLICHES: list[str] = [
    "در دنیای امروز",
    "در عصر حاضر",
    "شایان ذکر است",
    "لازم به ذکر است",
    "قابل توجه است",
    "نقش حیاتی",
    "نقش بسزایی",
    "نقش کلیدی",
    "به‌طور کلی",
    "به طور کلی",
    "در نهایت",
    "از سوی دیگر",
    "علاوه بر این",
    "در این راستا",
    "می‌توان نتیجه گرفت",
    "به عنوان یک",
    "به‌عنوان یک",
    "تحول شگرف",
    "چشم‌انداز",
    "هموار می‌سازد",
    "بستر مناسبی",
    "پتانسیل بالایی",
    "چالش‌های متعددی",
    "اهمیت بسزایی",
    "گامی مؤثر",
    "گامی موثر",
]

# Authentic academic hedging / human research markers (reduce false positives)
HUMAN_RESEARCH_MARKERS: list[str] = [
    "محدودیت",
    "فرضیه",
    "جامعه آماری",
    "انحراف معیار",
    "معناداری",
    "همبستگی",
    "در این بخش",
    "چنانچه",
    "هرچند",
    "به نظر می‌رسد",
    "مقایسه نشان داد",
    "نمونه‌گیری",
    "پژوهش پیشین",
    "در جدول",
    "در نمودار",
]


class StatisticalAnalyzer:
    """Computes Perplexity/Burstiness (CUDA LLM) and calibrated statistical features."""

    def __init__(self) -> None:
        self._models_loaded = False
        self._load_failed = False
        self._observer_tok: Any = None
        self._observer_model: Any = None
        self._performer_tok: Any = None
        self._performer_model: Any = None

    def _ensure_gpu_models(self) -> bool:
        """Lazy-load causal LMs on CUDA GPU when not in light mode."""
        if settings.light_mode or self._load_failed:
            return False
        if self._models_loaded:
            return True

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if not torch.cuda.is_available():
                self._load_failed = True
                return False

            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            self._observer_tok = AutoTokenizer.from_pretrained(settings.observer_model)
            self._observer_model = AutoModelForCausalLM.from_pretrained(
                settings.observer_model,
                torch_dtype=dtype,
                device_map="auto",
            )
            self._observer_model.eval()

            # Load performer model for Binoculars-style cross-perplexity if distinct
            if settings.performer_model and settings.performer_model != settings.observer_model:
                self._performer_tok = AutoTokenizer.from_pretrained(settings.performer_model)
                self._performer_model = AutoModelForCausalLM.from_pretrained(
                    settings.performer_model,
                    torch_dtype=dtype,
                    device_map="auto",
                )
                self._performer_model.eval()

            self._models_loaded = True
            return True
        except Exception:
            self._load_failed = True
            return False

    def _compute_ppl_cuda(self, text: str) -> tuple[float, float | None]:
        """Compute token perplexity using observer (and optional cross-perplexity ratio)."""
        import torch

        inputs = self._observer_tok(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=settings.max_tokens_per_paragraph,
        )
        input_ids = inputs["input_ids"].to(self._observer_model.device)
        if input_ids.shape[1] < 4:
            return 35.0, None

        with torch.no_grad():
            outputs = self._observer_model(input_ids, labels=input_ids)
            ppl = float(torch.exp(outputs.loss).item())

            ratio: float | None = None
            if self._performer_model is not None and self._performer_tok is not None:
                p_inputs = self._performer_tok(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=settings.max_tokens_per_paragraph,
                )
                p_ids = p_inputs["input_ids"].to(self._performer_model.device)
                p_out = self._performer_model(p_ids, labels=p_ids)
                p_ppl = float(torch.exp(p_out.loss).item())
                if p_ppl > 0:
                    ratio = ppl / p_ppl
        return min(ppl, 500.0), ratio

    def analyze(
        self, paragraphs: list[dict[str, Any]]
    ) -> tuple[float, dict[str, Any], list[str], list[dict[str, Any]]]:
        """Analyze paragraphs and return (layer_score, metrics, evidence, paragraph_details)."""
        use_gpu = self._ensure_gpu_models()

        para_outputs: list[dict[str, Any]] = []
        all_sentence_lengths: list[int] = []
        all_ppls: list[float] = []
        all_ratios: list[float] = []
        total_cliches = 0
        total_human_markers = 0
        total_words = 0

        for p in paragraphs:
            text = p["text"]
            words = p["words"]
            sentences = p["sentences"]
            w_count = max(1, len(words))
            total_words += w_count

            sent_lens = [max(1, len(tokenize_persian(s))) for s in sentences]
            all_sentence_lengths.extend(sent_lens)

            cliche_hits = [c for c in PERSIAN_LLM_CLICHES if c in text]
            human_hits = [h for h in HUMAN_RESEARCH_MARKERS if h in text]
            total_cliches += len(cliche_hits)
            total_human_markers += len(human_hits)

            # Shannon lexical entropy & bigram repetition
            counts = Counter(words)
            probs = [cnt / w_count for cnt in counts.values()]
            lexical_entropy = -sum(pr * math.log2(pr) for pr in probs if pr > 0)
            sent_cv = float(np.std(sent_lens) / (np.mean(sent_lens) + 1e-6)) if len(sent_lens) > 1 else 0.35

            ppl_val: float
            ratio_val: float | None = None
            if use_gpu:
                ppl_val, ratio_val = self._compute_ppl_cuda(text)
                all_ppls.append(ppl_val)
                if ratio_val is not None:
                    all_ratios.append(ratio_val)
                # Lower PPL + lower sentence CV + clichés -> higher statistical AI score
                ppl_signal = max(0.0, min(100.0, (42.0 - ppl_val) * 2.2))
                ratio_signal = max(0.0, min(100.0, (1.15 - (ratio_val or 1.0)) * 180.0)) if ratio_val else ppl_signal
                stat_para_score = 0.50 * ppl_signal + 0.25 * ratio_signal
            else:
                # Calibrated proxy perplexity/predictability on CPU
                # Low lexical entropy relative to length & uniform sentence lengths signal AI
                norm_entropy = lexical_entropy / max(1.0, math.log2(w_count + 1))
                uniformity_signal = max(0.0, min(100.0, (0.48 - sent_cv) * 165.0))
                predictability_signal = max(0.0, min(100.0, (0.86 - norm_entropy) * 210.0))
                ppl_val = round(14.0 + (norm_entropy * 38.0) + (sent_cv * 24.0), 2)
                all_ppls.append(ppl_val)
                stat_para_score = 0.52 * uniformity_signal + 0.48 * predictability_signal

            cliche_density = (len(cliche_hits) / w_count) * 100.0
            cliche_boost = min(45.0, cliche_density * 13.5 + len(cliche_hits) * 6.5)
            human_discount = min(24.0, len(human_hits) * 7.5)

            para_score = max(4.0, min(97.0, stat_para_score + cliche_boost - human_discount))

            reasons: list[str] = []
            if len(cliche_hits) >= 2:
                reasons.append(f"تراکم بالای الگوهای گفتمانی کلیشه‌ای LLM ({'، '.join(cliche_hits[:3])})")
            elif len(cliche_hits) == 1:
                reasons.append(f"وجود عبارت کلیشه‌ای متداول در مدل‌های زبانی («{cliche_hits[0]}»)")
            if len(sent_lens) >= 2 and sent_cv < 0.24:
                reasons.append("یکنواختی غیرمعمول در طول جملات (جهش‌پذیری/Burstiness پایین)")
            if use_gpu and ppl_val < 20.0:
                reasons.append(f"سردرگمی توکنی بسیار پایین در مدل ارزیاب (PPL={ppl_val:.1f})")
            if len(human_hits) >= 1 and para_score < 45:
                reasons.append("وجود نشانگرهای طبیعی استدلال و روش‌پژوهی انسانی")

            # Compute per-sentence PPL/burstiness metrics for fine-grained XAI & heartbeat chart
            mean_slen = float(np.mean(sent_lens)) if sent_lens else 12.0
            sentence_metrics: list[dict[str, Any]] = []
            for s_text, sw in zip(sentences, sent_lens):
                s_words = tokenize_persian(s_text)
                s_counts = Counter(s_words)
                sw_safe = max(1, len(s_words))
                s_probs = [c / sw_safe for c in s_counts.values()]
                s_ent = -sum(pr * math.log2(pr) for pr in s_probs if pr > 0)
                s_norm_ent = s_ent / max(1.0, math.log2(sw_safe + 1))

                s_cliches = [c for c in PERSIAN_LLM_CLICHES if c in s_text]
                s_humans = [h for h in HUMAN_RESEARCH_MARKERS if h in s_text]
                len_deviation = abs(sw - mean_slen) / max(1.0, mean_slen)

                if use_gpu:
                    # Fast perturbation around paragraph PPL based on sentence entropy, length diversity & clichés
                    s_ppl = max(
                        4.0,
                        ppl_val
                        * (0.85 + 0.35 * len_deviation + 0.15 * max(0.0, s_norm_ent - 0.78))
                        - len(s_cliches) * 4.2
                        + len(s_humans) * 4.0,
                    )
                else:
                    s_ppl = max(
                        5.0,
                        12.0
                        + (s_norm_ent * 34.0)
                        + (len_deviation * 26.0)
                        - len(s_cliches) * 5.0
                        + len(s_humans) * 5.5,
                    )

                s_score = para_score * 0.55
                s_score += max(0.0, (0.35 - len_deviation) * 65.0)
                s_score += min(35.0, len(s_cliches) * 18.0)
                s_score -= min(22.0, len(s_humans) * 11.0)
                s_score = max(4.0, min(97.0, s_score))

                s_flags: list[str] = []
                if s_cliches:
                    s_flags.append(f"عبارت کلیشه‌ای: «{s_cliches[0]}»")
                if len(sent_lens) >= 2 and len_deviation < 0.14 and sw >= 14:
                    s_flags.append("طول جمله هم‌تراز با الگوی یکنواخت")
                if s_humans:
                    s_flags.append("نشانگر روش‌پژوهی انسانی")

                sentence_metrics.append(
                    {
                        "text": s_text,
                        "word_count": sw,
                        "ppl": round(s_ppl, 2),
                        "stat_score": round(s_score, 1),
                        "flags": s_flags,
                    }
                )

            para_outputs.append(
                {
                    "index": p["index"],
                    "stat_score": round(para_score, 1),
                    "ppl": round(ppl_val, 2),
                    "sent_cv": round(sent_cv, 3),
                    "cliche_hits": cliche_hits,
                    "human_hits": human_hits,
                    "reasons": reasons,
                    "sentence_metrics": sentence_metrics,
                }
            )

        mean_ppl = float(np.mean(all_ppls)) if all_ppls else 30.0
        ppl_std = float(np.std(all_ppls)) if len(all_ppls) > 1 else 4.0
        global_sent_cv = (
            float(np.std(all_sentence_lengths) / (np.mean(all_sentence_lengths) + 1e-6))
            if len(all_sentence_lengths) > 1
            else 0.35
        )
        burstiness_index = round(min(100.0, (global_sent_cv * 120.0) + (ppl_std * 2.2)), 1)

        layer_score = float(np.mean([po["stat_score"] for po in para_outputs])) if para_outputs else 25.0
        # Slight adjustment if global burstiness is very low across whole document
        if global_sent_cv < 0.26 and total_words > 60:
            layer_score = min(96.0, layer_score + 8.0)

        evidence: list[str] = []
        if total_cliches > 0:
            evidence.append(f"تعداد {total_cliches} عبارت کلیشه‌ای پرتکرار مدل‌های مولد در متن شناسایی شد.")
        evidence.append(
            f"شاخص جهش‌پذیری جملات (Burstiness): {burstiness_index} از ۱۰۰ "
            + ("(یکنواختی مشکوک)" if burstiness_index < 45 else "(تنوع طبیعی)")
        )
        if use_gpu:
            evidence.append(
                f"میانگین سردرگمی (Perplexity) محاسبه‌شده با {settings.observer_model}: {mean_ppl:.1f}"
            )
            if all_ratios:
                evidence.append(f"نسبت متقاطع Observer/Performer (معیار Binoculars): {float(np.mean(all_ratios)):.2f}")
        else:
            evidence.append(
                f"تخمین سردرگمی توزیعی-آماری (حالت سبک CPU): {mean_ppl:.1f} | ضریب پراکندگی طول جمله: {global_sent_cv:.2f}"
            )
        if total_human_markers >= 2:
            evidence.append(f"شناسایی {total_human_markers} نشانگر اصالت پژوهشی (عدم قطعیت علمی/تحلیل داده).")

        metrics = {
            "engine": "cuda_llm" if use_gpu else "cpu_statistical",
            "mean_perplexity": round(mean_ppl, 2),
            "burstiness_index": burstiness_index,
            "sentence_length_cv": round(global_sent_cv, 3),
            "cliche_count": total_cliches,
            "human_marker_count": total_human_markers,
        }
        return round(layer_score, 1), metrics, evidence, para_outputs
