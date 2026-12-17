"""Text extraction, adversarial character inspection, and segmentation for RADIN."""

from __future__ import annotations

import io
import re
import unicodedata
from typing import Any

from app.schemas import TamperingReport

# Invisible/zero-width characters often abused to evade detectors
SUSPICIOUS_ZERO_WIDTH = {
    "\u200b",  # ZERO WIDTH SPACE
    "\u200d",  # ZERO WIDTH JOINER
    "\ufeff",  # BOM / ZERO WIDTH NO-BREAK SPACE
    "\u2060",  # WORD JOINER
    "\u200e",  # LRM
    "\u200f",  # RLM
    "\u00ad",  # SOFT HYPHEN
}

# Cyrillic & Greek lookalikes frequently substituted for Latin or mixed in adversarial texts
HOMOGLYPH_MAP: dict[str, str] = {
    "\u0430": "a",  # Cyrillic а
    "\u0435": "e",  # Cyrillic е
    "\u043e": "o",  # Cyrillic о
    "\u0440": "p",  # Cyrillic р
    "\u0441": "c",  # Cyrillic с
    "\u0445": "x",  # Cyrillic х
    "\u0456": "i",  # Cyrillic і
    "\u0410": "A",  # Cyrillic А
    "\u0412": "B",  # Cyrillic В
    "\u0415": "E",  # Cyrillic Е
    "\u041a": "K",  # Cyrillic К
    "\u041c": "M",  # Cyrillic М
    "\u041d": "H",  # Cyrillic Н
    "\u041e": "O",  # Cyrillic О
    "\u0420": "P",  # Cyrillic Р
    "\u0421": "C",  # Cyrillic С
    "\u0422": "T",  # Cyrillic Т
    "\u0425": "X",  # Cyrillic Х
}

ARABIC_TO_PERSIAN: dict[str, str] = {
    "\u0643": "\u06a9",  # ك -> ک
    "\u064a": "\u06cc",  # ي -> ی
    "\u0649": "\u06cc",  # ى -> ی
    "\u0629": "\u0647",  # ة -> ه
    "\u06c0": "\u0647\u200c\u06cc",  # ۀ
}

REFERENCE_HEADERS_RE = re.compile(
    r"^\s*(?:فهرست\s+منابع(?:\s+و\s+مآخذ)?|منابع\s+و\s+مآخذ|منابع(?:\s+اصلی)?|مراجع|کتابنامه|References|Bibliography|Works\s+Cited)\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!؟?!])\s+(?=[^\s])")


def extract_text_from_file(filename: str, content: bytes) -> str:
    """Extract UTF-8 text from .pdf, .docx, or .txt files."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        import fitz  # PyMuPDF

        doc = fitz.open(stream=content, filetype="pdf")
        pages = [page.get_text("text") for page in doc]
        return "\n\n".join(p.strip() for p in pages if p.strip())

    if lower.endswith(".docx"):
        import docx  # python-docx

        document = docx.Document(io.BytesIO(content))
        parts = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        return "\n\n".join(parts)

    if lower.endswith(".txt"):
        for encoding in ("utf-8-sig", "utf-8", "cp1256"):
            try:
                return content.decode(encoding)
            except UnicodeDecodeError:
                continue
        return content.decode("utf-8", errors="replace")

    raise ValueError("فرمت فایل پشتیبانی نمی‌شود. لطفاً فایل PDF، DOCX یا TXT ارسال کنید.")


def inspect_and_clean_text(raw_text: str) -> tuple[str, TamperingReport]:
    """Detect zero-width, kashida, and homoglyph tampering; return normalized Persian text."""
    zero_width_count = sum(raw_text.count(ch) for ch in SUSPICIOUS_ZERO_WIDTH)
    # Also detect abnormal repeated ZWNJ (\u200c\u200c or ZWNJ next to whitespace)
    abnormal_zwnj = len(re.findall(r"\u200c{2,}|\s\u200c|\u200c\s", raw_text))
    zero_width_count += abnormal_zwnj

    kashida_count = raw_text.count("\u0640")
    homoglyph_count = sum(raw_text.count(ch) for ch in HOMOGLYPH_MAP)
    arabic_norm_count = sum(raw_text.count(ch) for ch in ARABIC_TO_PERSIAN)

    findings: list[str] = []
    if zero_width_count >= 3:
        findings.append(
            f"شناسایی {zero_width_count} کاراکتر نامرئی یا نیم‌فاصله نامتعارف (احتمال تلاش برای فریب توکن‌سازی)."
        )
    if kashida_count >= 5:
        findings.append(
            f"شناسایی {kashida_count} کشیده تزئینی/گسسته‌ساز (Tatweel) در میان واژگان جهت اختلال در تشخیص."
        )
    if homoglyph_count >= 1:
        findings.append(
            f"شناسایی {homoglyph_count} نویسه هم‌شکل سیریلیک/غیرلاتین در میان متن (حمله Homoglyph)."
        )
    if arabic_norm_count >= 15 and (zero_width_count > 0 or homoglyph_count > 0 or kashida_count >= 5):
        findings.append(
            f"ترکیب غیرعادی نویسه‌های عربی غیرمعیار ({arabic_norm_count} مورد) همراه با کاراکترهای مخفی."
        )

    detected = bool(zero_width_count >= 3 or homoglyph_count >= 1 or kashida_count >= 5)
    if homoglyph_count >= 3 or zero_width_count >= 12 or kashida_count >= 10:
        severity = "high"
    elif detected:
        severity = "medium"
    elif arabic_norm_count >= 25:
        severity = "low"
        findings.append(
            f"وجود {arabic_norm_count} نویسه «ي/ك» عربی در متن؛ نرمال‌سازی استاندارد فارسی اعمال شد."
        )
    else:
        severity = "none"

    cleaned = unicodedata.normalize("NFKC", raw_text)
    for ch in SUSPICIOUS_ZERO_WIDTH:
        cleaned = cleaned.replace(ch, "")
    cleaned = cleaned.replace("\u0640", "")
    cleaned = re.sub(r"\u200c{2,}", "\u200c", cleaned)
    cleaned = re.sub(r"\s+\u200c|\u200c\s+", " ", cleaned)
    for src, dst in HOMOGLYPH_MAP.items():
        cleaned = cleaned.replace(src, dst)
    for src, dst in ARABIC_TO_PERSIAN.items():
        cleaned = cleaned.replace(src, dst)

    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    xray_preview: str | None = None
    if detected:
        snippet = raw_text[:480]
        xray_chars: list[str] = []
        for ch in snippet:
            if ch == "\u200b":
                xray_chars.append("⟦ZWSP⟧")
            elif ch == "\u200d":
                xray_chars.append("⟦ZWJ⟧")
            elif ch in {"\ufeff", "\u2060", "\u00ad", "\u200e", "\u200f"}:
                xray_chars.append("⟦مخفی⟧")
            elif ch == "\u0640":
                xray_chars.append("⟦ـ⟧")
            elif ch in HOMOGLYPH_MAP:
                xray_chars.append(f"⟦{ch}:سیریلیک⟧")
            else:
                xray_chars.append(ch)
        xray_preview = "".join(xray_chars)
        if len(raw_text) > 480:
            xray_preview += " ..."

    report = TamperingReport(
        detected=detected,
        severity=severity,
        zero_width_count=zero_width_count,
        kashida_count=kashida_count,
        homoglyph_count=homoglyph_count,
        arabic_norm_count=arabic_norm_count,
        findings=findings,
        xray_preview=xray_preview,
    )
    return cleaned, report


def split_body_and_references(clean_text: str) -> tuple[str, list[str]]:
    """Separate main academic body text from the bibliography/references block."""
    match = REFERENCE_HEADERS_RE.search(clean_text)
    if match:
        body = clean_text[: match.start()].strip()
        ref_block = clean_text[match.end() :].strip()
        refs = _parse_reference_lines(ref_block)
        return body, refs

    # Fallback: check trailing lines starting with [1], 1., or containing doi/http
    lines = clean_text.splitlines()
    ref_start_idx: int | None = None
    for idx in range(len(lines) - 1, max(-1, len(lines) - 25), -1):
        line = lines[idx].strip()
        if not line:
            continue
        if re.match(r"^(?:\[\d+\]|\d+[.)\-]\s+.*(?:10\.\d{4,}|doi|et\s+al\.|19\d\d|20\d\d|۱۳\d\d|۱۴\d\d))", line, re.I):
            ref_start_idx = idx
        elif ref_start_idx is not None:
            break

    if ref_start_idx is not None and ref_start_idx > 0:
        body = "\n".join(lines[:ref_start_idx]).strip()
        refs = _parse_reference_lines("\n".join(lines[ref_start_idx:]))
        return body, refs

    return clean_text, []


def _parse_reference_lines(ref_block: str) -> list[str]:
    """Split a references section into individual bibliographic entries."""
    lines = [ln.strip() for ln in ref_block.splitlines() if ln.strip()]
    entries: list[str] = []
    for ln in lines:
        # Strip leading numbering like [1], 1., ۱-
        is_new_numbered = bool(re.match(r"^(?:\[\d+\]|\d+[.)\-]|[۰-۹]+[.)\-])\s+", ln))
        cleaned_ln = re.sub(r"^(?:\[\d+\]|\d+[.)\-]|[۰-۹]+[.)\-])\s+", "", ln).strip()
        if len(cleaned_ln) < 12:
            continue
        if entries and not is_new_numbered and len(entries[-1]) < 90 and not re.search(r"(?:19|20|۱۳|۱۴)\d{2}|doi", entries[-1], re.I):
            entries[-1] = f"{entries[-1]} {cleaned_ln}"
        else:
            entries.append(cleaned_ln)
    return entries[:40]


def split_paragraphs_and_sentences(body_text: str) -> list[dict[str, Any]]:
    """Split body text into paragraphs and their sentences."""
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", body_text) if p.strip()]
    if len(raw_paras) == 1 and len(raw_paras[0]) > 700:
        # Split single long blocks by newline if user pasted single-newline paragraphs
        line_paras = [p.strip() for p in body_text.splitlines() if p.strip()]
        if len(line_paras) > 1:
            raw_paras = line_paras

    result: list[dict[str, Any]] = []
    for idx, para in enumerate(raw_paras):
        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(para) if len(s.strip()) >= 8]
        if not sentences:
            sentences = [para]
        words = tokenize_persian(para)
        result.append(
            {
                "index": idx,
                "text": para,
                "sentences": sentences,
                "words": words,
                "word_count": len(words),
            }
        )
    return result


def tokenize_persian(text: str) -> list[str]:
    """Lightweight word tokenizer supporting Persian/Arabic/Latin tokens."""
    return re.findall(r"[\u0600-\u06FF\u200c]+|[A-Za-z0-9]+", text)
