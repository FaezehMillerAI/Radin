"""Layer 4: Live Bibliographic Reference Audit & Hallucinated Citation Verifier."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import httpx
from rapidfuzz import fuzz

from app.config import DATA_DIR, settings
from app.schemas import CitationResult

DOI_RE = re.compile(r"(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(19\d{2}|20[0-2]\d)\b")
PERSIAN_YEAR_RE = re.compile(r"\b(13\d{2}|140\d|[۱۳][۳-۹][۰-۹]{2}|[۱][۴][۰][۰-۹])\b")
LATIN_LETTERS_RE = re.compile(r"[A-Za-z]{4,}")


def _normalize_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _extract_title_guess(raw: str) -> str | None:
    """Heuristically extract the paper title from a bibliographic string."""
    quoted = re.search(r"[«\"“]([^»\"”]{10,220})[»\"”]", raw)
    if quoted:
        return quoted.group(1).strip()

    # Try stripping author + year prefix up to period
    cleaned = DOI_RE.sub("", raw)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    parts = [p.strip() for p in re.split(r"\.\s+", cleaned) if len(p.strip()) >= 12]
    if len(parts) >= 2:
        # Usually part 0 is authors (or authors + year), part 1 is title
        if YEAR_RE.search(parts[0]) or len(parts[0].split()) <= 8:
            return parts[1][:200]
        return parts[0][:200]
    return parts[0][:200] if parts else None


def _is_persian_dominant(raw: str) -> bool:
    persian_chars = len(re.findall(r"[\u0600-\u06FF]", raw))
    latin_chars = len(re.findall(r"[A-Za-z]", raw))
    return persian_chars > latin_chars and not DOI_RE.search(raw)


class CitationVerifier:
    """Audits extracted citations against local demo cache + live Crossref & OpenAlex APIs."""

    def __init__(self, cache_path: Path | None = None) -> None:
        self.cache_path = cache_path or (DATA_DIR / "citation_cache.json")
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return {_normalize_key(k): v for k, v in data.items()}
        except Exception:
            return {}

    async def verify_all(
        self, references: list[str], live_enabled: bool = True
    ) -> tuple[float, dict[str, Any], list[str], list[CitationResult]]:
        """Verify all references concurrently and compute Layer 4 risk score."""
        if not references:
            return (
                0.0,
                {
                    "total_references": 0,
                    "verified": 0,
                    "mismatch": 0,
                    "not_found": 0,
                    "persian_manual": 0,
                },
                ["فهرست منابع در متن ورودی شناسایی نشد (لایه ممیزی مراجع بدون اثر منفی خنثی شد)."],
                [],
            )

        timeout = httpx.Timeout(settings.citation_timeout)
        headers = {"User-Agent": f"RADIN-Irandoc-Demo/0.9 (mailto:{settings.contact_email})"}
        async with httpx.AsyncClient(timeout=timeout, headers=headers, follow_redirects=True) as client:
            tasks = [self._verify_single(ref, client, live_enabled) for ref in references]
            results = await asyncio.gather(*tasks)

        verified_cnt = sum(1 for r in results if r.status == "verified")
        mismatch_cnt = sum(1 for r in results if r.status == "mismatch")
        not_found_cnt = sum(1 for r in results if r.status == "not_found")
        persian_cnt = sum(1 for r in results if r.status == "persian_manual_check")

        auditable = verified_cnt + mismatch_cnt + not_found_cnt
        if auditable == 0:
            layer_score = 10.0
        else:
            invalid_weight = not_found_cnt * 1.0 + mismatch_cnt * 0.72
            layer_score = min(100.0, (invalid_weight / auditable) * 100.0)

        evidence: list[str] = [
            f"تعداد کل مراجع استخراج‌شده: {len(results)} مورد "
            f"(تاییدشده: {verified_cnt} | مغایرت فراداده: {mismatch_cnt} | ناموجود: {not_found_cnt} | فارسی: {persian_cnt})."
        ]
        if not_found_cnt > 0:
            evidence.append(
                f"هشدار جدی استنادی: {not_found_cnt} مرجع در پایگاه‌های Crossref و OpenAlex یافت نشد (احتمال بالای استناد موهوم/توهم LLM)."
            )
        if mismatch_cnt > 0:
            evidence.append(
                f"شناسایی {mismatch_cnt} مرجع با مغایرت در سال انتشار، نویسنده یا شناسه DOI."
            )
        if not_found_cnt == 0 and mismatch_cnt == 0 and verified_cnt > 0:
            evidence.append("تمامی مراجع لاتین/DOI قابل استعلام با پایگاه‌های علمی بین‌المللی تطابق کامل داشتند.")

        metrics = {
            "total_references": len(results),
            "verified": verified_cnt,
            "mismatch": mismatch_cnt,
            "not_found": not_found_cnt,
            "persian_manual": persian_cnt,
        }
        return round(layer_score, 1), metrics, evidence, results

    async def _verify_single(
        self, raw: str, client: httpx.AsyncClient, live_enabled: bool
    ) -> CitationResult:
        doi_match = DOI_RE.search(raw)
        extracted_doi = doi_match.group(1).rstrip(".,;)") if doi_match else None
        year_match = YEAR_RE.search(raw) or PERSIAN_YEAR_RE.search(raw)
        extracted_year = year_match.group(1) if year_match else None
        extracted_title = _extract_title_guess(raw)

        # 1. Check demo cache first for zero-latency reliability
        norm = _normalize_key(raw)
        if norm in self._cache:
            c = self._cache[norm]
            return CitationResult(
                raw=raw,
                extracted_title=c.get("extracted_title", extracted_title),
                extracted_year=c.get("extracted_year", extracted_year),
                extracted_doi=c.get("extracted_doi", extracted_doi),
                status=c["status"],
                confidence=float(c.get("confidence", 0.95)),
                source=c.get("source", "Crossref / OpenAlex (حافظه محلی)"),
                matched_title=c.get("matched_title"),
                matched_url=c.get("matched_url"),
                explanation=c["explanation"],
            )

        # 2. Persian-only references (avoid false hallucination flag before Ganj/Magiran integration)
        if _is_persian_dominant(raw):
            return CitationResult(
                raw=raw,
                extracted_title=extracted_title,
                extracted_year=extracted_year,
                extracted_doi=None,
                status="persian_manual_check",
                confidence=0.65,
                source="نیازمند اتصال به پایگاه گنج / مگ‌ایران",
                matched_title=None,
                matched_url=None,
                explanation="مرجع فارسی بدون DOI؛ در نسخه عملیاتی با پایگاه‌های گنج ایرانداک و مگ‌ایران تطبیق داده می‌شود.",
            )

        if not live_enabled or not settings.enable_live_citations:
            return CitationResult(
                raw=raw,
                extracted_title=extracted_title,
                extracted_year=extracted_year,
                extracted_doi=extracted_doi,
                status="not_found",
                confidence=0.5,
                source="حالت آفلاین",
                explanation="استعلام برخط غیرفعال است و این مرجع در کش محلی وجود ندارد.",
            )

        # 3. Live verification via Crossref & OpenAlex
        if extracted_doi:
            doi_res = await self._check_doi_crossref(
                raw, extracted_doi, extracted_title, extracted_year, client
            )
            if doi_res is not None:
                return doi_res

        query_text = extracted_title or raw
        if len(LATIN_LETTERS_RE.findall(query_text)) < 2:
            return CitationResult(
                raw=raw,
                extracted_title=extracted_title,
                extracted_year=extracted_year,
                extracted_doi=extracted_doi,
                status="persian_manual_check",
                confidence=0.6,
                source="پایش داخلی",
                explanation="اطلاعات لاتین کافی برای استعلام خودکار بین‌المللی یافت نشد.",
            )

        cr_task = self._search_crossref(raw, query_text, extracted_year, extracted_doi, client)
        oa_task = self._search_openalex(raw, query_text, extracted_year, extracted_doi, client)
        cr_res, oa_res = await asyncio.gather(cr_task, oa_task)

        for candidate in (cr_res, oa_res):
            if candidate and candidate.status == "verified":
                return candidate
        for candidate in (cr_res, oa_res):
            if candidate and candidate.status == "mismatch":
                return candidate

        return CitationResult(
            raw=raw,
            extracted_title=extracted_title,
            extracted_year=extracted_year,
            extracted_doi=extracted_doi,
            status="not_found",
            confidence=0.90,
            source="Crossref + OpenAlex (استعلام زنده)",
            matched_title=None,
            matched_url=None,
            explanation="در جستجوی زنده پایگاه‌های Crossref و OpenAlex هیچ مقاله‌ای با مشخصات ذکرشده یافت نشد (احتمال قوی استناد ساختگی).",
        )

    async def _check_doi_crossref(
        self,
        raw: str,
        doi: str,
        extracted_title: str | None,
        extracted_year: str | None,
        client: httpx.AsyncClient,
    ) -> CitationResult | None:
        try:
            resp = await client.get(f"https://api.crossref.org/works/{doi}")
            if resp.status_code == 404:
                return CitationResult(
                    raw=raw,
                    extracted_title=extracted_title,
                    extracted_year=extracted_year,
                    extracted_doi=doi,
                    status="not_found",
                    confidence=0.96,
                    source="Crossref DOI Lookup",
                    explanation=f"شناسه DOI ({doi}) در رجیستری رسمی Crossref نامعتبر و ناموجود است.",
                )
            if resp.status_code != 200:
                return None

            msg = resp.json().get("message", {})
            titles = msg.get("title") or []
            matched_title = titles[0] if titles else ""
            pub_parts = (
                msg.get("published-print", {}).get("date-parts")
                or msg.get("published-online", {}).get("date-parts")
                or msg.get("created", {}).get("date-parts")
                or [[None]]
            )
            matched_year = str(pub_parts[0][0]) if pub_parts and pub_parts[0] else None
            url = msg.get("URL") or f"https://doi.org/{doi}"

            title_sim = fuzz.token_set_ratio(extracted_title or raw, matched_title) if matched_title else 85
            year_ok = not extracted_year or not matched_year or abs(int(extracted_year) - int(matched_year)) <= 1

            if title_sim >= 74 and year_ok:
                return CitationResult(
                    raw=raw,
                    extracted_title=extracted_title,
                    extracted_year=extracted_year,
                    extracted_doi=doi,
                    status="verified",
                    confidence=round(min(0.99, title_sim / 100.0), 2),
                    source="Crossref DOI Lookup (زنده)",
                    matched_title=matched_title,
                    matched_url=url,
                    explanation=f"شناسه DOI تایید شد و عنوان مقاله با تطابق {title_sim:.0f}٪ در Crossref ثبت شده است.",
                )
            return CitationResult(
                raw=raw,
                extracted_title=extracted_title,
                extracted_year=extracted_year,
                extracted_doi=doi,
                status="mismatch",
                confidence=0.88,
                source="Crossref DOI Lookup (زنده)",
                matched_title=matched_title,
                matched_url=url,
                explanation=f"شناسه DOI متعلق به مقاله‌ای دیگر است («{matched_title[:70]}»، سال {matched_year})؛ نشان‌دهنده ترکیب جعلی فراداده.",
            )
        except Exception:
            return None

    async def _search_crossref(
        self,
        raw: str,
        query: str,
        extracted_year: str | None,
        extracted_doi: str | None,
        client: httpx.AsyncClient,
    ) -> CitationResult | None:
        try:
            resp = await client.get(
                "https://api.crossref.org/works",
                params={"query.bibliographic": query[:220], "rows": 3},
            )
            if resp.status_code != 200:
                return None
            items = resp.json().get("message", {}).get("items", [])
            best: CitationResult | None = None
            best_sim = 0.0
            for item in items:
                titles = item.get("title") or []
                if not titles:
                    continue
                m_title = titles[0]
                sim = float(fuzz.token_set_ratio(query, m_title))
                if sim > best_sim:
                    best_sim = sim
                    doi = item.get("DOI")
                    url = item.get("URL") or (f"https://doi.org/{doi}" if doi else None)
                    pub_parts = (
                        item.get("published-print", {}).get("date-parts")
                        or item.get("published-online", {}).get("date-parts")
                        or [[None]]
                    )
                    m_year = str(pub_parts[0][0]) if pub_parts and pub_parts[0] else None
                    year_ok = not extracted_year or not m_year or abs(int(extracted_year) - int(m_year)) <= 1
                    if sim >= 80 and year_ok:
                        best = CitationResult(
                            raw=raw,
                            extracted_title=query,
                            extracted_year=extracted_year,
                            extracted_doi=extracted_doi or doi,
                            status="verified",
                            confidence=round(sim / 100.0, 2),
                            source="Crossref Search (زنده)",
                            matched_title=m_title,
                            matched_url=url,
                            explanation=f"مرجع با تطابق عنوان {sim:.0f}٪ در پایگاه Crossref تایید شد.",
                        )
                    elif sim >= 62:
                        best = CitationResult(
                            raw=raw,
                            extracted_title=query,
                            extracted_year=extracted_year,
                            extracted_doi=extracted_doi or doi,
                            status="mismatch",
                            confidence=0.78,
                            source="Crossref Search (زنده)",
                            matched_title=m_title,
                            matched_url=url,
                            explanation=f"شباهت جزئی ({sim:.0f}٪) با مقاله «{m_title[:65]}» ولی مغایرت در سال/مشخصات.",
                        )
            return best
        except Exception:
            return None

    async def _search_openalex(
        self,
        raw: str,
        query: str,
        extracted_year: str | None,
        extracted_doi: str | None,
        client: httpx.AsyncClient,
    ) -> CitationResult | None:
        try:
            resp = await client.get(
                "https://api.openalex.org/works",
                params={"search": query[:200], "per-page": 3},
            )
            if resp.status_code != 200:
                return None
            results = resp.json().get("results", [])
            for item in results:
                m_title = item.get("title") or ""
                if not m_title:
                    continue
                sim = float(fuzz.token_set_ratio(query, m_title))
                m_year = str(item.get("publication_year")) if item.get("publication_year") else None
                year_ok = not extracted_year or not m_year or abs(int(extracted_year) - int(m_year)) <= 1
                if sim >= 82 and year_ok:
                    return CitationResult(
                        raw=raw,
                        extracted_title=query,
                        extracted_year=extracted_year,
                        extracted_doi=extracted_doi or item.get("doi"),
                        status="verified",
                        confidence=round(sim / 100.0, 2),
                        source="OpenAlex API (زنده)",
                        matched_title=m_title,
                        matched_url=item.get("doi") or item.get("id"),
                        explanation=f"مرجع با تطابق {sim:.0f}٪ در پایگاه OpenAlex تایید شد.",
                    )
                if sim >= 64:
                    return CitationResult(
                        raw=raw,
                        extracted_title=query,
                        extracted_year=extracted_year,
                        extracted_doi=extracted_doi or item.get("doi"),
                        status="mismatch",
                        confidence=0.75,
                        source="OpenAlex API (زنده)",
                        matched_title=m_title,
                        matched_url=item.get("doi") or item.get("id"),
                        explanation=f"تطابق ناقص در OpenAlex با مقاله «{m_title[:65]}» (مغایرت در سال یا عنوان).",
                    )
            return None
        except Exception:
            return None
