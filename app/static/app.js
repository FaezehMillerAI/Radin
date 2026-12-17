/* RADIN Executive Demo Client — Powered by Apache ECharts 5 */

const state = {
  demoCases: [],
  selectedFile: null,
  lastReport: null,
  xaiMode: "paragraph",
  charts: {
    gauge: null,
    radar: null,
    dna: null,
    shap: null,
    heartbeat: null,
    stylometry: null,
    benchmark: null,
  },
};

const els = {
  runtimeBadge: document.getElementById("runtimeBadge"),
  printBtn: document.getElementById("printBtn"),
  printDate: document.getElementById("printDate"),
  demoCasesGrid: document.getElementById("demoCasesGrid"),
  docTitle: document.getElementById("docTitle"),
  inputText: document.getElementById("inputText"),
  wordCounter: document.getElementById("wordCounter"),
  fileInput: document.getElementById("fileInput"),
  dropZone: document.getElementById("dropZone"),
  selectedFileName: document.getElementById("selectedFileName"),
  checkCitations: document.getElementById("checkCitations"),
  analyzeBtn: document.getElementById("analyzeBtn"),
  analyzeBtnText: document.getElementById("analyzeBtnText"),
  analyzeSpinner: document.getElementById("analyzeSpinner"),
  clearBtn: document.getElementById("clearBtn"),
  errorBox: document.getElementById("errorBox"),
  resultsSection: document.getElementById("resultsSection"),
  tamperingBanner: document.getElementById("tamperingBanner"),
  tamperingFindings: document.getElementById("tamperingFindings"),
  tamperingXrayContainer: document.getElementById("tamperingXrayContainer"),
  tamperingXrayBox: document.getElementById("tamperingXrayBox"),
  verdictTitle: document.getElementById("verdictTitle"),
  verdictSummary: document.getElementById("verdictSummary"),
  confidenceNote: document.getElementById("confidenceNote"),
  processingMeta: document.getElementById("processingMeta"),
  disclaimerBox: document.getElementById("disclaimerBox"),
  layerCardsGrid: document.getElementById("layerCardsGrid"),
  modeParaBtn: document.getElementById("modeParaBtn"),
  modeSentBtn: document.getElementById("modeSentBtn"),
  paragraphsContainer: document.getElementById("paragraphsContainer"),
  sentencesContainer: document.getElementById("sentencesContainer"),
  paragraphInspector: document.getElementById("paragraphInspector"),
  inspectorTitle: document.getElementById("inspectorTitle"),
  inspectorScore: document.getElementById("inspectorScore"),
  inspectorReasons: document.getElementById("inspectorReasons"),
  docStatsSummary: document.getElementById("docStatsSummary"),
  citationSummaryBadge: document.getElementById("citationSummaryBadge"),
  citationsEmpty: document.getElementById("citationsEmpty"),
  citationsTableWrapper: document.getElementById("citationsTableWrapper"),
  citationsTbody: document.getElementById("citationsTbody"),
  runBenchmarkBtn: document.getElementById("runBenchmarkBtn"),
  benchmarkBtnText: document.getElementById("benchmarkBtnText"),
  benchmarkKpis: document.getElementById("benchmarkKpis"),
  benchmarkResultsBox: document.getElementById("benchmarkResultsBox"),
  benchmarkTbody: document.getElementById("benchmarkTbody"),
  liveJsonOutput: document.getElementById("liveJsonOutput"),
};

function toFa(val) {
  const map = "۰۱۲۳۴۵۶۷۸۹";
  return String(val).replace(/\d/g, (d) => map[Number(d)]);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function getChart(key, domId) {
  const dom = document.getElementById(domId);
  if (!dom) return null;
  if (state.charts[key]) {
    state.charts[key].dispose();
  }
  state.charts[key] = echarts.init(dom);
  return state.charts[key];
}

function resizeAllCharts() {
  Object.values(state.charts).forEach((ch) => {
    if (ch) {
      try {
        ch.resize();
      } catch {}
    }
  });
}

let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(resizeAllCharts, 120);
});

// Tab Navigation
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".nav-tab").forEach((b) => {
      b.classList.remove("nav-tab-active", "text-white");
      b.classList.add("text-slate-300");
    });
    btn.classList.add("nav-tab-active");
    btn.classList.remove("text-slate-300");

    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.add("hidden");
    });
    document.getElementById(`tab-${target}`).classList.remove("hidden");
    setTimeout(resizeAllCharts, 60);
  });
});

function updateWordCount() {
  const text = els.inputText.value.trim();
  const words = text ? text.split(/\s+/).length : 0;
  els.wordCounter.textContent = `${toFa(words)} واژه`;
}

function showError(msg) {
  els.errorBox.textContent = msg;
  els.errorBox.classList.remove("hidden");
}

function clearError() {
  els.errorBox.classList.add("hidden");
  els.errorBox.textContent = "";
}

async function loadHealth() {
  try {
    const res = await fetch("/api/v1/health");
    const data = await res.json();
    if (data.runtime_mode === "gpu_cuda") {
      els.runtimeBadge.innerHTML = `<span class="w-2 h-2 rounded-full bg-emerald-400"></span>شتاب‌دهنده GPU فعال (${data.gpu_name || "CUDA"})`;
    } else {
      els.runtimeBadge.innerHTML = `<span class="w-2 h-2 rounded-full bg-cyan-400"></span>هسته آماری سریع (CPU Mode)`;
    }
  } catch {
    els.runtimeBadge.innerHTML = `<span class="w-2 h-2 rounded-full bg-rose-400"></span>خطا در اتصال به سرور`;
  }
}

async function loadDemoCases() {
  try {
    const res = await fetch("/api/v1/demo-cases");
    state.demoCases = await res.json();
    const badgeClasses = {
      emerald: "bg-emerald-100 text-emerald-800 border-emerald-200",
      rose: "bg-rose-100 text-rose-800 border-rose-200",
      orange: "bg-orange-100 text-orange-800 border-orange-200",
      amber: "bg-amber-100 text-amber-800 border-amber-200",
      purple: "bg-purple-100 text-purple-800 border-purple-200",
    };

    els.demoCasesGrid.innerHTML = "";
    state.demoCases.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className =
        "text-right p-3 rounded-xl border border-slate-200 bg-slate-50/70 hover:bg-indigo-50/70 hover:border-indigo-300 transition flex flex-col justify-between gap-1.5 cursor-pointer";
      const badgeCls = badgeClasses[item.badge_color] || "bg-slate-100 text-slate-700";
      btn.innerHTML = `
        <div class="flex items-center justify-between gap-2 w-full">
          <span class="text-xs font-bold text-slate-800">${item.label}</span>
          <span class="text-[10px] font-semibold px-2 py-0.5 rounded-full border ${badgeCls} shrink-0">${item.badge}</span>
        </div>
        <p class="text-[11px] text-slate-500 leading-4 line-clamp-2">${item.description}</p>
      `;
      btn.addEventListener("click", () => {
        state.selectedFile = null;
        els.selectedFileName.classList.add("hidden");
        els.docTitle.value = item.title || "";
        els.inputText.value = item.text || "";
        updateWordCount();
        runAnalysis();
      });
      els.demoCasesGrid.appendChild(btn);
    });
  } catch (e) {
    console.error("Failed loading demo cases", e);
  }
}

function setLoading(isLoading) {
  els.analyzeBtn.disabled = isLoading;
  if (isLoading) {
    els.analyzeBtnText.textContent = "در حال تحلیل چهارلایه و استعلام مراجع...";
    els.analyzeSpinner.classList.remove("hidden");
  } else {
    els.analyzeBtnText.textContent = "شروع ارزیابی چندلایه رادین";
    els.analyzeSpinner.classList.add("hidden");
  }
}

async function runAnalysis() {
  clearError();
  setLoading(true);

  try {
    let response;
    if (state.selectedFile) {
      const formData = new FormData();
      formData.append("file", state.selectedFile);
      if (els.docTitle.value.trim()) {
        formData.append("title", els.docTitle.value.trim());
      }
      formData.append("check_citations", els.checkCitations.checked ? "true" : "false");
      response = await fetch("/api/v1/analyze-file", { method: "POST", body: formData });
    } else {
      const text = els.inputText.value.trim();
      if (text.length < 40) {
        showError("لطفاً حداقل ۴۰ کاراکتر متن وارد کنید یا یک فایل PDF/DOCX بارگذاری نمایید.");
        setLoading(false);
        return;
      }
      response = await fetch("/api/v1/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          title: els.docTitle.value.trim() || null,
          check_citations: els.checkCitations.checked,
        }),
      });
    }

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "خطا در تحلیل سند");
    }

    state.lastReport = data;
    els.liveJsonOutput.textContent = JSON.stringify(data, null, 2);
    renderReport(data);
  } catch (err) {
    showError(err.message || "ارتباط با سرور برقرار نشد.");
  } finally {
    setLoading(false);
  }
}

function renderReport(report) {
  els.resultsSection.classList.remove("hidden");
  els.printBtn.classList.remove("hidden");
  els.printDate.textContent = `تاریخ گزارش: ${new Date().toLocaleDateString("fa-IR")}`;

  // 1. Tampering Banner & X-Ray
  if (report.tampering_report?.detected) {
    els.tamperingBanner.classList.remove("hidden");
    els.tamperingFindings.innerHTML = report.tampering_report.findings
      .map((f) => `<li>${escapeHtml(f)}</li>`)
      .join("");
    if (report.tampering_report.xray_preview) {
      els.tamperingXrayContainer.classList.remove("hidden");
      const escaped = escapeHtml(report.tampering_report.xray_preview);
      els.tamperingXrayBox.innerHTML = escaped.replace(
        /⟦([^⟧]+)⟧/g,
        '<span class="xray-token">⟦$1⟧</span>'
      );
    } else {
      els.tamperingXrayContainer.classList.add("hidden");
    }
  } else {
    els.tamperingBanner.classList.add("hidden");
    els.tamperingXrayContainer.classList.add("hidden");
  }

  // 2. Verdict & Text
  const colorMap = {
    low: { text: "text-emerald-700", hex: "#10b981" },
    medium: { text: "text-amber-600", hex: "#f59e0b" },
    high: { text: "text-rose-600", hex: "#e11d48" },
  };
  const theme = colorMap[report.risk_level] || colorMap.medium;

  els.verdictTitle.className = `text-lg sm:text-xl font-black mt-1 ${theme.text}`;
  els.verdictTitle.textContent = report.verdict_title;
  els.verdictSummary.textContent = report.verdict_summary;
  els.confidenceNote.textContent = report.confidence_note;
  els.processingMeta.textContent = `${report.processing_time_ms} ms | ${report.runtime_mode}`;
  els.disclaimerBox.textContent = report.disclaimer;

  // 3. All 6 ECharts Visualizations
  renderGaugeEChart(report.overall_risk_score, theme.hex);
  renderRadarEChart(report.layer_scores, theme.hex);
  renderDnaHeatmapEChart(report.sentences, report.paragraphs);
  renderLayerCards(report.layer_scores);
  renderShapTornadoEChart(report.feature_contributions || []);
  renderHeartbeatEChart(report.sentences || []);
  renderXaiTexts(report.paragraphs, report.sentences || []);
  renderStylometryEChart(report.section_stylometry, report.document_stats);
  renderCitations(report.citations, report.layer_scores.citation);

  els.resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderGaugeEChart(score, activeHex) {
  const chart = getChart("gauge", "gaugeChart");
  if (!chart) return;
  chart.setOption({
    series: [
      {
        type: "gauge",
        startAngle: 205,
        endAngle: -25,
        min: 0,
        max: 100,
        splitNumber: 5,
        radius: "95%",
        center: ["50%", "60%"],
        axisLine: {
          lineStyle: {
            width: 14,
            color: [
              [0.31, "#10b981"],
              [0.64, "#f59e0b"],
              [1, "#e11d48"],
            ],
          },
        },
        pointer: {
          icon: "path://M12.8,0.7l12,40.1H0.7L12.8,0.7z",
          length: "55%",
          width: 9,
          offsetCenter: [0, "-12%"],
          itemStyle: { color: "#0f172a" },
        },
        axisTick: { length: 6, lineStyle: { color: "auto", width: 1.5 } },
        splitLine: { length: 12, lineStyle: { color: "auto", width: 2 } },
        axisLabel: {
          color: "#64748b",
          fontSize: 10,
          distance: -36,
          fontFamily: "Vazirmatn",
          formatter: (v) => (v === 0 || v === 50 || v === 100 ? toFa(v) : ""),
        },
        title: {
          offsetCenter: [0, "34%"],
          fontSize: 11,
          fontFamily: "Vazirmatn",
          color: "#64748b",
        },
        detail: {
          valueAnimation: true,
          fontSize: 28,
          fontWeight: 900,
          fontFamily: "Vazirmatn",
          color: activeHex,
          offsetCenter: [0, "12%"],
          formatter: (val) => `${toFa(val.toFixed(1))}`,
        },
        data: [{ value: score, name: "شاخص ریسک از ۱۰۰" }],
      },
    ],
  });
}

function renderRadarEChart(layers, activeHex) {
  const chart = getChart("radar", "radarChart");
  if (!chart) return;
  chart.setOption({
    tooltip: {
      trigger: "item",
      textStyle: { fontFamily: "Vazirmatn", fontSize: 12 },
    },
    legend: {
      bottom: 0,
      textStyle: { fontFamily: "Vazirmatn", fontSize: 11 },
      data: ["سند فعلی", "خط پایه متون اصیل فارسی"],
    },
    radar: {
      radius: "62%",
      center: ["50%", "45%"],
      indicator: [
        { name: "آماری-زبانی", max: 100 },
        { name: "سبک‌سنجی", max: 100 },
        { name: "ترجمه ماشینی", max: 100 },
        { name: "ممیزی مراجع", max: 100 },
      ],
      axisName: { color: "#334155", fontFamily: "Vazirmatn", fontWeight: 700, fontSize: 11 },
      splitArea: { areaStyle: { color: ["#f8fafc", "#f1f5f9"] } },
    },
    series: [
      {
        type: "radar",
        data: [
          {
            value: [
              layers.statistical.score,
              layers.stylometry.score,
              layers.crosslingual.score,
              layers.citation.score,
            ],
            name: "سند فعلی",
            symbol: "circle",
            symbolSize: 6,
            lineStyle: { color: activeHex, width: 2.5 },
            itemStyle: { color: activeHex },
            areaStyle: { color: activeHex, opacity: 0.22 },
          },
          {
            value: [18, 20, 12, 5],
            name: "خط پایه متون اصیل فارسی",
            symbol: "none",
            lineStyle: { color: "#10b981", width: 2, type: "dashed" },
            itemStyle: { color: "#10b981" },
            areaStyle: { color: "#10b981", opacity: 0.08 },
          },
        ],
      },
    ],
  });
}

function renderDnaHeatmapEChart(sentences, paragraphs) {
  const chart = getChart("dna", "dnaHeatmapChart");
  if (!chart) return;
  const items = sentences && sentences.length > 0 ? sentences : paragraphs;
  const isSent = Boolean(sentences && sentences.length > 0);
  const data = items.map((item, idx) => [idx, 0, item.risk_score]);

  chart.setOption({
    tooltip: {
      position: "top",
      textStyle: { fontFamily: "Vazirmatn", fontSize: 11 },
      formatter: (params) => {
        const item = items[params.data[0]];
        const label = isSent ? `جمله ${toFa(params.data[0] + 1)}` : `پاراگراف ${toFa(params.data[0] + 1)}`;
        const snippet = escapeHtml(item.text.slice(0, 75)) + (item.text.length > 75 ? "..." : "");
        return `<div dir="rtl" style="max-width:260px;white-space:normal"><b>${label} — ریسک ${toFa(item.risk_score)}٪</b><br/>${snippet}</div>`;
      },
    },
    grid: { top: 8, bottom: 22, left: 10, right: 10 },
    xAxis: {
      type: "category",
      data: items.map((_, i) => toFa(i + 1)),
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { fontFamily: "Vazirmatn", fontSize: 10, color: "#64748b" },
    },
    yAxis: { type: "category", data: ["DNA"], show: false },
    visualMap: {
      min: 0,
      max: 100,
      show: false,
      inRange: { color: ["#10b981", "#fbbf24", "#e11d48"] },
    },
    series: [
      {
        type: "heatmap",
        data,
        itemStyle: { borderColor: "#ffffff", borderWidth: 2, borderRadius: 4 },
      },
    ],
  });

  chart.on("click", (params) => {
    const item = items[params.data[0]];
    if (!item) return;
    const pIdx = isSent ? item.paragraph_index : item.index;
    const targetCard = document.querySelector(`[data-para-idx="${pIdx}"]`);
    if (targetCard) {
      setXaiMode("paragraph");
      targetCard.click();
      targetCard.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  });
}

function renderShapTornadoEChart(contribs) {
  const chart = getChart("shap", "shapChart");
  if (!chart) return;
  if (!contribs || contribs.length === 0) {
    chart.clear();
    return;
  }

  const ordered = [...contribs].reverse();
  chart.setOption({
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      textStyle: { fontFamily: "Vazirmatn", fontSize: 11 },
      formatter: (params) => {
        const idx = params[0].dataIndex;
        const c = ordered[idx];
        const sign = c.impact > 0 ? `+${toFa(c.impact)} (افزایش ریسک)` : `${toFa(c.impact)} (تایید اصالت انسانی)`;
        return `<div dir="rtl" style="max-width:260px;white-space:normal"><b>${c.feature}</b><br/><span style="color:#94a3b8">${c.layer}</span><br/>اثر: <b>${sign}</b><br/>${c.detail}</div>`;
      },
    },
    grid: { top: 12, bottom: 26, left: 16, right: 155 },
    xAxis: {
      type: "value",
      axisLabel: { fontFamily: "Vazirmatn", fontSize: 10, formatter: (v) => toFa(v) },
      splitLine: { lineStyle: { type: "dashed", color: "#e2e8f0" } },
    },
    yAxis: {
      type: "category",
      data: ordered.map((c) => c.feature),
      axisLabel: { fontFamily: "Vazirmatn", fontSize: 10.5, color: "#334155", width: 140, overflow: "truncate" },
      axisTick: { show: false },
    },
    series: [
      {
        type: "bar",
        barWidth: 16,
        data: ordered.map((c) => ({
          value: c.impact,
          itemStyle: {
            color: c.impact > 0 ? "#e11d48" : "#10b981",
            borderRadius: c.impact > 0 ? [0, 6, 6, 0] : [6, 0, 0, 6],
          },
        })),
        label: {
          show: true,
          position: "outside",
          fontFamily: "Vazirmatn",
          fontSize: 10,
          formatter: (p) => (p.value > 0 ? `+${toFa(p.value)}` : toFa(p.value)),
        },
      },
    ],
  });
}

function renderHeartbeatEChart(sentences) {
  const chart = getChart("heartbeat", "heartbeatChart");
  if (!chart) return;
  if (!sentences || sentences.length === 0) {
    chart.clear();
    return;
  }

  chart.setOption({
    tooltip: {
      trigger: "axis",
      textStyle: { fontFamily: "Vazirmatn", fontSize: 11 },
      formatter: (params) => {
        const idx = params[0].dataIndex;
        const s = sentences[idx];
        return `<div dir="rtl" style="max-width:270px;white-space:normal">
          <b>جمله ${toFa(idx + 1)}</b> (${toFa(s.word_count)} واژه)<br/>
          سردرگمی تخمینی (PPL): <b>${toFa(s.ppl)}</b><br/>
          ریسک جمله: <b>${toFa(s.risk_score)}٪</b>
        </div>`;
      },
    },
    legend: {
      top: 0,
      textStyle: { fontFamily: "Vazirmatn", fontSize: 11 },
      data: ["سردرگمی جمله‌ای (PPL)", "طول جمله (واژه)"],
    },
    grid: { top: 38, bottom: 48, left: 42, right: 42 },
    dataZoom: [{ type: "inside" }, { type: "slider", height: 16, bottom: 6 }],
    xAxis: {
      type: "category",
      data: sentences.map((_, i) => `ج${toFa(i + 1)}`),
      axisLabel: { fontFamily: "Vazirmatn", fontSize: 10 },
    },
    yAxis: [
      {
        type: "value",
        name: "PPL",
        nameTextStyle: { fontFamily: "Vazirmatn", fontSize: 10 },
        axisLabel: { fontFamily: "Vazirmatn", fontSize: 10, formatter: (v) => toFa(v) },
        splitLine: { lineStyle: { type: "dashed", color: "#f1f5f9" } },
      },
      {
        type: "value",
        name: "واژه",
        nameTextStyle: { fontFamily: "Vazirmatn", fontSize: 10 },
        axisLabel: { fontFamily: "Vazirmatn", fontSize: 10, formatter: (v) => toFa(v) },
        splitLine: { show: false },
      },
    ],
    series: [
      {
        name: "طول جمله (واژه)",
        type: "bar",
        yAxisIndex: 1,
        barMaxWidth: 22,
        itemStyle: { color: "rgba(99, 102, 241, 0.22)", borderRadius: [4, 4, 0, 0] },
        data: sentences.map((s) => s.word_count),
      },
      {
        name: "سردرگمی جمله‌ای (PPL)",
        type: "line",
        smooth: true,
        symbolSize: 7,
        lineStyle: { width: 3, color: "#4f46e5" },
        itemStyle: { color: "#4f46e5" },
        areaStyle: {
          color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
            { offset: 0, color: "rgba(79, 70, 229, 0.28)" },
            { offset: 1, color: "rgba(79, 70, 229, 0.02)" },
          ]),
        },
        markArea: {
          silent: true,
          itemStyle: { color: "rgba(225, 29, 72, 0.08)" },
          data: [[{ yAxis: 0 }, { yAxis: 34 }]],
        },
        data: sentences.map((s) => s.ppl),
      },
    ],
  });
}

function renderStylometryEChart(sections, stats) {
  const chart = getChart("stylometry", "stylometryChart");
  if (chart && sections) {
    chart.setOption({
      tooltip: { trigger: "axis", textStyle: { fontFamily: "Vazirmatn", fontSize: 11 } },
      legend: {
        top: 0,
        textStyle: { fontFamily: "Vazirmatn", fontSize: 11 },
        data: ["جهش سبکی (%)", "تنوع واژگانی (TTR %)"],
      },
      grid: { top: 36, bottom: 26, left: 36, right: 20 },
      xAxis: {
        type: "category",
        data: sections.map((s) => s.label),
        axisLabel: { fontFamily: "Vazirmatn", fontSize: 10 },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 100,
        axisLabel: { fontFamily: "Vazirmatn", fontSize: 10, formatter: (v) => toFa(v) },
      },
      series: [
        {
          name: "جهش سبکی (%)",
          type: "line",
          smooth: true,
          lineStyle: { color: "#e11d48", width: 2.5 },
          itemStyle: { color: "#e11d48" },
          areaStyle: { color: "rgba(225, 29, 72, 0.14)" },
          markPoint: {
            data: [{ type: "max", name: "بیشینه" }],
            label: { fontFamily: "Vazirmatn", fontSize: 10 },
          },
          data: sections.map((s) => s.style_shift_score),
        },
        {
          name: "تنوع واژگانی (TTR %)",
          type: "line",
          smooth: true,
          lineStyle: { color: "#4f46e5", width: 2, type: "dashed" },
          itemStyle: { color: "#4f46e5" },
          data: sections.map((s) => Math.round(s.ttr * 100)),
        },
      ],
    });
  }

  els.docStatsSummary.innerHTML = `
    <div class="bg-slate-50 rounded-lg p-2">
      <div class="text-sm font-black text-slate-800">${toFa(stats.word_count)}</div>
      <div class="text-[10px] text-slate-500">واژه</div>
    </div>
    <div class="bg-slate-50 rounded-lg p-2">
      <div class="text-sm font-black text-slate-800">${toFa(stats.sentence_count)}</div>
      <div class="text-[10px] text-slate-500">جمله</div>
    </div>
    <div class="bg-slate-50 rounded-lg p-2">
      <div class="text-sm font-black text-slate-800">${toFa(stats.paragraph_count)}</div>
      <div class="text-[10px] text-slate-500">پاراگراف</div>
    </div>
    <div class="bg-slate-50 rounded-lg p-2">
      <div class="text-sm font-black text-slate-800">${toFa(stats.reference_count)}</div>
      <div class="text-[10px] text-slate-500">مرجع</div>
    </div>
  `;
}

function renderLayerCards(layers) {
  const defs = [
    { key: "statistical", title: "لایه ۱: آماری-زبانی", subtitle: "Perplexity و Burstiness" },
    { key: "stylometry", title: "لایه ۲: سبک‌سنجی فصلی", subtitle: "کلمات کارکردی و TTR" },
    { key: "crosslingual", title: "لایه ۳: ترجمه ماشینی", subtitle: "ناهمگونی و گرته‌برداری" },
    { key: "citation", title: "لایه ۴: ممیزی مراجع", subtitle: "Crossref و OpenAlex" },
  ];

  els.layerCardsGrid.innerHTML = defs
    .map((d) => {
      const item = layers[d.key];
      const barColor =
        item.score <= 31 ? "bg-emerald-500" : item.score <= 64 ? "bg-amber-500" : "bg-rose-500";
      const badgeColor =
        item.score <= 31
          ? "bg-emerald-50 text-emerald-700"
          : item.score <= 64
          ? "bg-amber-50 text-amber-700"
          : "bg-rose-50 text-rose-700";

      const evidenceHtml = (item.evidence || [])
        .map((ev) => `<li class="text-[11px] text-slate-600 leading-5">${escapeHtml(ev)}</li>`)
        .join("");

      return `
        <div class="bg-white rounded-2xl shadow-sm border border-slate-200/80 p-4 flex flex-col justify-between">
          <div>
            <div class="flex items-start justify-between gap-2">
              <div>
                <h4 class="text-xs font-extrabold text-slate-900">${d.title}</h4>
                <span class="text-[11px] text-slate-400">${d.subtitle}</span>
              </div>
              <span class="text-sm font-black px-2 py-0.5 rounded-lg ${badgeColor}">
                ${toFa(item.score.toFixed(0))}٪
              </span>
            </div>
            <div class="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden my-3">
              <div class="h-full ${barColor} rounded-full" style="width: ${Math.min(100, item.score)}%"></div>
            </div>
            <ul class="space-y-1 list-disc list-inside">${evidenceHtml}</ul>
          </div>
          <div class="mt-3 pt-2 border-t border-slate-100 text-[11px] font-semibold text-slate-500">
            وضعیت: ${item.status_label}
          </div>
        </div>
      `;
    })
    .join("");
}

function setXaiMode(mode) {
  state.xaiMode = mode;
  if (mode === "paragraph") {
    els.modeParaBtn.className = "px-3 py-1 rounded-lg bg-white text-indigo-700 shadow-sm cursor-pointer transition";
    els.modeSentBtn.className = "px-3 py-1 rounded-lg text-slate-600 hover:text-slate-900 cursor-pointer transition";
    els.paragraphsContainer.classList.remove("hidden");
    els.sentencesContainer.classList.add("hidden");
  } else {
    els.modeSentBtn.className = "px-3 py-1 rounded-lg bg-white text-indigo-700 shadow-sm cursor-pointer transition";
    els.modeParaBtn.className = "px-3 py-1 rounded-lg text-slate-600 hover:text-slate-900 cursor-pointer transition";
    els.paragraphsContainer.classList.add("hidden");
    els.sentencesContainer.classList.remove("hidden");
  }
}

els.modeParaBtn.addEventListener("click", () => setXaiMode("paragraph"));
els.modeSentBtn.addEventListener("click", () => setXaiMode("sentence"));

function renderXaiTexts(paragraphs, sentences) {
  els.paragraphsContainer.innerHTML = "";
  els.sentencesContainer.innerHTML = "";
  els.paragraphInspector.classList.add("hidden");

  const styleMap = {
    low: "bg-emerald-50/70 border-emerald-200 hover:border-emerald-400",
    medium: "bg-amber-50/80 border-amber-300 hover:border-amber-500",
    high: "bg-rose-50/85 border-rose-300 hover:border-rose-500",
  };
  const pillMap = {
    low: "bg-emerald-100 text-emerald-800",
    medium: "bg-amber-100 text-amber-800",
    high: "bg-rose-100 text-rose-800",
  };

  paragraphs.forEach((p, idx) => {
    const card = document.createElement("div");
    card.dataset.paraIdx = String(p.index);
    card.className = `para-card rounded-xl border p-3.5 cursor-pointer ${styleMap[p.label]}`;
    card.innerHTML = `
      <div class="flex items-center justify-between gap-2 mb-1.5">
        <span class="text-[11px] font-bold text-slate-600">پاراگراف ${toFa(idx + 1)}</span>
        <span class="text-[10px] font-bold px-2 py-0.5 rounded-full ${pillMap[p.label]}">
          ریسک: ${toFa(p.risk_score.toFixed(0))} از ۱۰۰
        </span>
      </div>
      <p class="text-xs sm:text-[13px] leading-7 text-slate-800 whitespace-pre-line">${escapeHtml(p.text)}</p>
    `;

    card.addEventListener("click", () => {
      document.querySelectorAll(".para-card").forEach((el) => el.classList.remove("para-selected"));
      card.classList.add("para-selected");
      els.paragraphInspector.classList.remove("hidden");
      els.inspectorTitle.textContent = `شواهد تحلیلی پاراگراف ${toFa(idx + 1)}`;
      els.inspectorScore.textContent = `امتیاز ریسک: ${toFa(p.risk_score.toFixed(1))}٪`;
      els.inspectorReasons.innerHTML = (p.reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
    });

    els.paragraphsContainer.appendChild(card);
    if (idx === 0) card.click();
  });

  // Render inline Sentence XAI
  const sentBgMap = {
    low: "bg-emerald-100/70 text-emerald-950",
    medium: "bg-amber-100/80 text-amber-950",
    high: "bg-rose-100/90 text-rose-950",
  };
  sentences.forEach((s, idx) => {
    const span = document.createElement("span");
    span.className = `sent-pill ${sentBgMap[s.label]} ml-1.5`;
    span.textContent = s.text;
    span.addEventListener("click", () => {
      document.querySelectorAll(".sent-pill").forEach((el) => el.classList.remove("sent-selected"));
      span.classList.add("sent-selected");
      els.paragraphInspector.classList.remove("hidden");
      els.inspectorTitle.textContent = `تحلیل جمله ${toFa(idx + 1)} (PPL تخمینی: ${toFa(s.ppl)})`;
      els.inspectorScore.textContent = `ریسک جمله: ${toFa(s.risk_score.toFixed(1))}٪`;
      els.inspectorReasons.innerHTML = (s.flags || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
    });
    els.sentencesContainer.appendChild(span);
  });
}

function renderCitations(citations, layer4) {
  if (!citations || citations.length === 0) {
    els.citationsEmpty.classList.remove("hidden");
    els.citationsTableWrapper.classList.add("hidden");
    els.citationSummaryBadge.textContent = "بدون مرجع";
    return;
  }

  els.citationsEmpty.classList.add("hidden");
  els.citationsTableWrapper.classList.remove("hidden");

  const m = layer4.metrics || {};
  els.citationSummaryBadge.textContent = `کل: ${toFa(citations.length)} | تایید: ${toFa(m.verified || 0)} | ناموجود: ${toFa(m.not_found || 0)}`;

  const statusBadges = {
    verified: `<span class="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-emerald-100 text-emerald-800 font-bold">✅ معتبر</span>`,
    mismatch: `<span class="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-amber-100 text-amber-800 font-bold">⚠️ مغایرت</span>`,
    not_found: `<span class="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-rose-100 text-rose-800 font-bold">❌ ناموجود</span>`,
    persian_manual_check: `<span class="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-sky-100 text-sky-800 font-bold">📘 منبع فارسی</span>`,
  };

  els.citationsTbody.innerHTML = citations
    .map((c, idx) => {
      const linkHtml = c.matched_url
        ? `<a href="${c.matched_url}" target="_blank" class="text-indigo-600 hover:underline font-medium block mt-1" dir="ltr">${escapeHtml(c.matched_url)}</a>`
        : "";
      return `
        <tr class="hover:bg-slate-50/80 align-top">
          <td class="py-3 px-3 font-bold text-slate-500">${toFa(idx + 1)}</td>
          <td class="py-3 px-3 whitespace-nowrap">${statusBadges[c.status] || c.status}</td>
          <td class="py-3 px-3 text-slate-700 leading-5 max-w-md">${escapeHtml(c.raw)}</td>
          <td class="py-3 px-3 text-slate-600">
            <div class="font-semibold">${escapeHtml(c.source)}</div>
            ${linkHtml}
          </td>
          <td class="py-3 px-3 text-slate-600 leading-5">${escapeHtml(c.explanation)}</td>
        </tr>
      `;
    })
    .join("");
}

// ==================== BENCHMARK LAB ====================
els.runBenchmarkBtn.addEventListener("click", async () => {
  els.runBenchmarkBtn.disabled = true;
  els.benchmarkBtnText.textContent = "در حال اجرای همزمان ۶ سناریو و ممیزی مراجع...";
  try {
    const res = await fetch("/api/v1/benchmark-run", { method: "POST" });
    const data = await res.json();
    renderBenchmarkResults(data);
  } catch (err) {
    alert("خطا در اجرای بنچمارک: " + err.message);
  } finally {
    els.runBenchmarkBtn.disabled = false;
    els.benchmarkBtnText.textContent = "اجرای مجدد بنچمارک ۶ سناریو";
  }
});

function renderBenchmarkResults(data) {
  const s = data.summary;
  els.benchmarkKpis.classList.remove("hidden");
  els.benchmarkResultsBox.classList.remove("hidden");

  els.benchmarkKpis.innerHTML = `
    <div class="rounded-xl bg-emerald-50 border border-emerald-200 p-3.5 text-center">
      <div class="text-2xl font-black text-emerald-700">${toFa(s.pass_rate_pct)}٪</div>
      <div class="text-xs font-semibold text-emerald-900 mt-0.5">نرخ موفقیت سناریوها (${toFa(s.passed_cases)} از ${toFa(s.total_cases)})</div>
    </div>
    <div class="rounded-xl bg-sky-50 border border-sky-200 p-3.5 text-center">
      <div class="text-2xl font-black text-sky-700">${toFa(s.false_positive_rate_pct)}٪</div>
      <div class="text-xs font-semibold text-sky-900 mt-0.5">نرخ مثبت کاذب در متن اصیل</div>
    </div>
    <div class="rounded-xl bg-indigo-50 border border-indigo-200 p-3.5 text-center">
      <div class="text-2xl font-black text-indigo-700">${toFa(s.total_time_ms)} ms</div>
      <div class="text-xs font-semibold text-indigo-900 mt-0.5">زمان کل اجرای ۶ پرونده</div>
    </div>
    <div class="rounded-xl bg-slate-100 border border-slate-200 p-3.5 text-center">
      <div class="text-2xl font-black text-slate-800">۴ لایه + X-Ray</div>
      <div class="text-xs font-semibold text-slate-700 mt-0.5">پوشش کامل معماری رادین</div>
    </div>
  `;

  const chart = getChart("benchmark", "benchmarkChart");
  if (chart) {
    const labels = data.results.map((r) => r.badge);
    chart.setOption({
      tooltip: { trigger: "axis", textStyle: { fontFamily: "Vazirmatn", fontSize: 11 } },
      legend: {
        top: 0,
        textStyle: { fontFamily: "Vazirmatn", fontSize: 11 },
        data: ["ریسک کل", "لایه ۱ (آماری)", "لایه ۲ (سبک)", "لایه ۳ (ترجمه)", "لایه ۴ (مراجع)"],
      },
      grid: { top: 42, bottom: 28, left: 36, right: 20 },
      xAxis: { type: "category", data: labels, axisLabel: { fontFamily: "Vazirmatn", fontSize: 11, fontWeight: 700 } },
      yAxis: { type: "value", min: 0, max: 100, axisLabel: { fontFamily: "Vazirmatn", fontSize: 10, formatter: (v) => toFa(v) } },
      series: [
        { name: "ریسک کل", type: "bar", data: data.results.map((r) => r.overall_risk_score), itemStyle: { color: "#0f172a", borderRadius: [4, 4, 0, 0] } },
        { name: "لایه ۱ (آماری)", type: "bar", data: data.results.map((r) => r.statistical), itemStyle: { color: "#4f46e5" } },
        { name: "لایه ۲ (سبک)", type: "bar", data: data.results.map((r) => r.stylometry), itemStyle: { color: "#06b6d4" } },
        { name: "لایه ۳ (ترجمه)", type: "bar", data: data.results.map((r) => r.crosslingual), itemStyle: { color: "#f59e0b" } },
        { name: "لایه ۴ (مراجع)", type: "bar", data: data.results.map((r) => r.citation), itemStyle: { color: "#e11d48" } },
      ],
    });
  }

  els.benchmarkTbody.innerHTML = data.results
    .map((r) => `
      <tr class="hover:bg-slate-50">
        <td class="py-2.5 px-3 font-bold text-slate-800">${escapeHtml(r.label)}</td>
        <td class="py-2.5 px-3 text-slate-600">${escapeHtml(r.expected)}</td>
        <td class="py-2.5 px-3 font-black">${toFa(r.overall_risk_score.toFixed(1))}٪</td>
        <td class="py-2.5 px-3">${toFa(r.statistical.toFixed(0))}٪</td>
        <td class="py-2.5 px-3">${toFa(r.stylometry.toFixed(0))}٪</td>
        <td class="py-2.5 px-3">${toFa(r.crosslingual.toFixed(0))}٪</td>
        <td class="py-2.5 px-3">${toFa(r.citation.toFixed(0))}٪</td>
        <td class="py-2.5 px-3 font-bold">${r.passed ? '<span class="text-emerald-700">✅ تایید</span>' : '<span class="text-rose-700">❌ خطا</span>'}</td>
      </tr>
    `)
    .join("");
}

// Event Listeners
els.inputText.addEventListener("input", updateWordCount);
els.analyzeBtn.addEventListener("click", runAnalysis);
els.clearBtn.addEventListener("click", () => {
  state.selectedFile = null;
  els.fileInput.value = "";
  els.selectedFileName.classList.add("hidden");
  els.docTitle.value = "";
  els.inputText.value = "";
  updateWordCount();
  clearError();
});

els.fileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) {
    state.selectedFile = file;
    els.selectedFileName.textContent = `فایل آماده تحلیل: ${file.name}`;
    els.selectedFileName.classList.remove("hidden");
  }
});

els.dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropZone.classList.add("border-indigo-500", "bg-indigo-50/60");
});
els.dropZone.addEventListener("dragleave", () => {
  els.dropZone.classList.remove("border-indigo-500", "bg-indigo-50/60");
});
els.dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropZone.classList.remove("border-indigo-500", "bg-indigo-50/60");
  const file = e.dataTransfer?.files?.[0];
  if (file) {
    state.selectedFile = file;
    els.selectedFileName.textContent = `فایل آماده تحلیل: ${file.name}`;
    els.selectedFileName.classList.remove("hidden");
  }
});

// Init
loadHealth();
loadDemoCases();
updateWordCount();
