"""FastAPI entry point for the RADIN (رادین) prototype web application and API."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.config import DATA_DIR, STATIC_DIR, settings
from app.pipeline.aggregator import RadinPipeline
from app.pipeline.preprocessor import extract_text_from_file
from app.schemas import AnalysisReport, AnalyzeTextRequest

app = FastAPI(
    title="سامانه هوشمند رادین (RADIN API)",
    description=(
        "پلتفرم چندلایه ارزیابی ریسک تولید ماشینی، سبک‌سنجی درون‌متنی، شواهد ترجمه ماشینی و ممیزی برخط مراجع "
        "برای اتصال پایلوت به سامانه ملی همانندجو (پژوهشگاه ایرانداک)."
    ),
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

pipeline = RadinPipeline()


@app.get("/", include_in_schema=False)
async def serve_dashboard() -> FileResponse:
    """Serve the Persian RTL executive demo dashboard."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/v1/health", tags=["System"])
async def health_check() -> dict[str, Any]:
    """Return runtime status, CUDA availability, and active model configuration."""
    cuda_available = False
    gpu_name = None
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    return {
        "status": "ok",
        "version": __version__,
        "runtime_mode": "cpu_light" if settings.light_mode else "gpu_cuda",
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "observer_model": settings.observer_model if not settings.light_mode else "cpu-statistical-fallback",
        "embed_model": settings.embed_model if not settings.light_mode else "structural-calque-analyzer",
        "live_citations_enabled": settings.enable_live_citations,
    }


@app.get("/api/v1/demo-cases", tags=["Demo"])
async def get_demo_cases() -> list[dict[str, Any]]:
    """Return pre-built benchmark demo cases for live committee testing."""
    path = DATA_DIR / "demo_cases.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/api/v1/benchmark-run", tags=["Demo"])
async def run_benchmark_suite() -> dict[str, Any]:
    """Execute all 6 benchmark scenarios live and summarize FPR/detection accuracy."""
    path = DATA_DIR / "demo_cases.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="فایل داده‌های بنچمارک یافت نشد.")
    cases = json.loads(path.read_text(encoding="utf-8"))

    results: list[dict[str, Any]] = []
    total_ms = 0
    for case in cases:
        report = await pipeline.analyze_text(
            raw_text=case["text"],
            title=case.get("title"),
            check_citations=True,
        )
        total_ms += report.processing_time_ms
        cid = case["id"]
        if cid == "human_original":
            passed = report.risk_level == "low"
            expected_label = "ریسک پایین (عدم مثبت کاذب)"
        elif cid == "human_ai_edited":
            passed = report.risk_level in {"low", "medium"} and report.overall_risk_score < 64.0
            expected_label = "ریسک پایین تا متوسط (ویراستاری مجاز)"
        elif cid == "mt_english_to_persian":
            passed = report.layer_scores.crosslingual.score >= 55.0 and report.overall_risk_score >= 60.0
            expected_label = "شواهد قوی ترجمه ماشینی"
        elif cid == "hallucinated_citations":
            passed = report.layer_scores.citation.score >= 45.0 and report.overall_risk_score >= 65.0
            expected_label = "کشف استناد جعلی + ریسک بالا"
        elif cid == "adversarial_tampered":
            passed = report.tampering_report.detected and report.risk_level == "high"
            expected_label = "کشف حمله کاراکتری + ریسک بالا"
        else:
            passed = report.risk_level == "high"
            expected_label = "ریسک بالا (AI خام)"

        results.append(
            {
                "id": cid,
                "label": case["label"],
                "badge": case["badge"],
                "expected": expected_label,
                "overall_risk_score": report.overall_risk_score,
                "risk_level": report.risk_level,
                "verdict_title": report.verdict_title,
                "statistical": report.layer_scores.statistical.score,
                "stylometry": report.layer_scores.stylometry.score,
                "crosslingual": report.layer_scores.crosslingual.score,
                "citation": report.layer_scores.citation.score,
                "tampering_detected": report.tampering_report.detected,
                "processing_time_ms": report.processing_time_ms,
                "passed": passed,
            }
        )

    passed_count = sum(1 for r in results if r["passed"])
    human_fp = any(
        r["id"] == "human_original" and r["risk_level"] == "high" for r in results
    )
    return {
        "summary": {
            "total_cases": len(results),
            "passed_cases": passed_count,
            "pass_rate_pct": round((passed_count / max(1, len(results))) * 100.0, 1),
            "false_positive_rate_pct": 100.0 if human_fp else 0.0,
            "total_time_ms": total_ms,
        },
        "results": results,
    }


@app.post("/api/v1/analyze", response_model=AnalysisReport, tags=["RADIN Analysis"])
async def analyze_text(payload: AnalyzeTextRequest) -> AnalysisReport:
    """Run 4-layer RADIN analysis on submitted Persian academic text."""
    return await pipeline.analyze_text(
        raw_text=payload.text,
        title=payload.title,
        check_citations=payload.check_citations,
    )


@app.post("/api/v1/analyze-file", response_model=AnalysisReport, tags=["RADIN Analysis"])
async def analyze_file(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    check_citations: bool = Form(default=True),
) -> AnalysisReport:
    """Extract text from uploaded PDF/DOCX/TXT and run 4-layer RADIN analysis."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="نام فایل مشخص نیست.")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="فایل ارسالی خالی است.")
    try:
        extracted = extract_text_from_file(file.filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"خطا در خواندن فایل: {exc}") from exc

    if len(extracted.strip()) < 40:
        raise HTTPException(
            status_code=422,
            detail="متن قابل استخراج از فایل بسیار کوتاه است (حداقل ۴۰ کاراکتر لازم است؛ لطفاً از PDF متنی استفاده کنید).",
        )

    return await pipeline.analyze_text(
        raw_text=extracted,
        title=title or file.filename,
        check_citations=check_citations,
    )
