/* ===================================================================
   TruthScanner v2 — Frontend Logic
   =================================================================== */

const API_BASE = "http://127.0.0.1:5000";
const HISTORY_KEY = "truthscanner_history";

// ─── DOM References ──────────────────────────────────────────────
const sidebar = document.getElementById("sidebar");
const menuToggle = document.getElementById("menuToggle");
const sidebarClose = document.getElementById("sidebarClose");
const topbarTitle = document.getElementById("topbarTitle");
const navItems = document.querySelectorAll(".nav-item");

// ─── Sidebar Toggle ─────────────────────────────────────────────
menuToggle.addEventListener("click", () => sidebar.classList.add("open"));
sidebarClose.addEventListener("click", () => sidebar.classList.remove("open"));

document.addEventListener("click", (e) => {
    if (window.innerWidth <= 860 && sidebar.classList.contains("open") &&
        !sidebar.contains(e.target) && !menuToggle.contains(e.target)) {
        sidebar.classList.remove("open");
    }
});

// ─── Tab Navigation ──────────────────────────────────────────────
const tabTitles = {
    analyzer: "News Analyzer",
    plagiarism: "Plagiarism Checker",
    history: "Analysis History",
    about: "About TruthScanner",
};

navItems.forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

function switchTab(tabName) {
    navItems.forEach((n) => n.classList.remove("active"));
    const navBtn = document.querySelector(`[data-tab="${tabName}"]`);
    if (navBtn) navBtn.classList.add("active");

    document.querySelectorAll(".tab-content").forEach((t) => t.classList.remove("active"));
    const tabEl = document.getElementById(`tab-${tabName}`);
    if (tabEl) tabEl.classList.add("active");

    topbarTitle.textContent = tabTitles[tabName] || tabName;
    sidebar.classList.remove("open");

    if (tabName === "history") renderHistory();
    if (tabName === "about") loadModelStats();
}

// ─── Character Count ─────────────────────────────────────────────
const newsInput = document.getElementById("newsInput");
const charCount = document.getElementById("charCount");
const plagInput = document.getElementById("plagInput");
const plagCharCount = document.getElementById("plagCharCount");

newsInput.addEventListener("input", () => { charCount.textContent = newsInput.value.length; });
plagInput.addEventListener("input", updatePlagCharCount);
function updatePlagCharCount() { plagCharCount.textContent = plagInput.value.length; }

// ─── API Status Check ───────────────────────────────────────────
async function checkApiStatus() {
    const statusEl = document.getElementById("apiStatus");
    const dot = statusEl.querySelector(".status-dot");
    const text = statusEl.querySelector(".status-text");

    dot.className = "status-dot checking";
    text.textContent = "Checking...";

    try {
        const res = await fetch(`${API_BASE}/api/stats`, { signal: AbortSignal.timeout(3000) });
        if (res.ok) {
            dot.className = "status-dot online";
            text.textContent = "API Online";
        } else {
            dot.className = "status-dot offline";
            text.textContent = "API Error";
        }
    } catch {
        dot.className = "status-dot offline";
        text.textContent = "API Offline";
    }
}

// ─── News Analysis ───────────────────────────────────────────────
let lastResult = null;

async function analyzeNews() {
    const text = newsInput.value.trim();
    if (text.length < 10) {
        showToast("Please enter at least 10 characters to analyze.");
        return;
    }

    const btn = document.getElementById("analyzeBtn");
    const resultsPanel = document.getElementById("resultsPanel");
    const loadingState = document.getElementById("loadingState");
    const resultsState = document.getElementById("resultsState");

    btn.disabled = true;
    btn.querySelector("span").textContent = "Analyzing...";
    resultsPanel.classList.remove("hidden");
    loadingState.classList.remove("hidden");
    resultsState.classList.add("hidden");

    animateSteps();

    try {
        const response = await fetch(`${API_BASE}/api/analyze`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text }),
        });

        if (!response.ok) throw new Error(`Server error: ${response.status}`);
        const data = await response.json();
        if (data.error) throw new Error(data.error);

        lastResult = data;
        lastResult._inputText = text;

        await sleep(1800);

        loadingState.classList.add("hidden");
        resultsState.classList.remove("hidden");
        renderResults(data);
        saveToHistory(text, data);

    } catch (error) {
        console.error("Analysis error:", error);
        loadingState.classList.add("hidden");
        showToast("Could not connect to the backend. Make sure the Flask server is running on port 5000.");
    } finally {
        btn.disabled = false;
        btn.querySelector("span").textContent = "Analyze Credibility";
    }
}

function animateSteps() {
    const steps = ["step1", "step2", "step3", "step4"];
    steps.forEach((id) => {
        const el = document.getElementById(id);
        el.classList.remove("active", "done");
    });

    steps.forEach((id, i) => {
        setTimeout(() => {
            const el = document.getElementById(id);
            el.classList.add("active");
            if (i > 0) {
                document.getElementById(steps[i - 1]).classList.remove("active");
                document.getElementById(steps[i - 1]).classList.add("done");
            }
        }, i * 450);
    });
}

function renderResults(data) {
    const isFake = data.prediction === "FAKE";
    const confidence = data.confidence;

    // ── Gauge ──
    const circumference = 2 * Math.PI * 52;
    const offset = circumference - (confidence / 100) * circumference;
    const gaugeFill = document.getElementById("gaugeFill");
    const gaugeValue = document.getElementById("gaugeValue");

    gaugeFill.style.stroke = isFake ? "var(--fake-color)" : "var(--real-color)";
    gaugeFill.style.strokeDashoffset = circumference;
    requestAnimationFrame(() => {
        requestAnimationFrame(() => { gaugeFill.style.strokeDashoffset = offset; });
    });
    animateNumber(gaugeValue, 0, Math.round(confidence), 1000);

    // ── Verdict ──
    document.getElementById("verdictLabel").textContent = isFake ? "Likely Fake / Misleading" : "Likely Credible";
    document.getElementById("verdictLabel").style.color = isFake ? "var(--fake-color)" : "var(--real-color)";
    document.getElementById("verdictDesc").textContent = isFake
        ? "Our AI model detected patterns commonly found in fake or misleading content."
        : "Our AI model found patterns consistent with credible, factual reporting.";

    // ── Probability bars ──
    const realProb = data.probabilities?.REAL || 0;
    const fakeProb = data.probabilities?.FAKE || 0;
    document.getElementById("probReal").style.width = realProb + "%";
    document.getElementById("probFake").style.width = fakeProb + "%";
    document.getElementById("probRealVal").textContent = realProb + "%";
    document.getElementById("probFakeVal").textContent = fakeProb + "%";

    // ── Mini Dashboard ──
    renderMiniDashboard(data);

    // ── Indicators ──
    const grid = document.getElementById("indicatorsGrid");
    grid.innerHTML = "";
    if (data.analysis?.indicators) {
        data.analysis.indicators.forEach((ind) => {
            const div = document.createElement("div");
            div.className = `indicator-item ${ind.type}`;
            div.innerHTML = `<span class="indicator-dot"></span><span>${ind.text}</span>`;
            grid.appendChild(div);
        });
    }

    // ── Sentiment Detail ──
    renderSentimentDetail(data.sentiment);

    // ── Stats ──
    const analysis = data.analysis || {};
    document.getElementById("statWords").textContent = (analysis.word_count || 0) + " words";
    document.getElementById("statCaps").textContent = (analysis.caps_ratio || 0) + "% caps";
    document.getElementById("statNumbers").textContent = (analysis.number_count || 0) + " numbers";
    document.getElementById("statReadability").textContent = (data.readability?.grade || "—") + " readability";
}

function renderMiniDashboard(data) {
    // Readability
    const readability = data.readability || {};
    document.getElementById("readabilityValue").textContent = readability.score != null ? readability.score : "—";
    document.getElementById("readabilitySub").textContent = readability.grade ? `${readability.grade} · ${readability.level}` : "—";

    // Sentiment
    const sentiment = data.sentiment || {};
    document.getElementById("sentimentValue").textContent = sentiment.label || "—";
    const sentScore = sentiment.score || 0;
    const sentEl = document.getElementById("sentimentValue");
    if (sentiment.label === "Positive") sentEl.style.color = "var(--real-color)";
    else if (sentiment.label === "Negative") sentEl.style.color = "var(--fake-color)";
    else sentEl.style.color = "var(--text-primary)";
    document.getElementById("sentimentSub").textContent = sentScore >= 0
        ? `Score: +${sentScore}` : `Score: ${sentScore}`;

    // Vocabulary diversity
    const diversity = data.analysis?.lexical_diversity || 0;
    document.getElementById("diversityValue").textContent = diversity + "%";
    let divLabel = "Low";
    if (diversity >= 80) divLabel = "Very High";
    else if (diversity >= 65) divLabel = "High";
    else if (diversity >= 50) divLabel = "Moderate";
    document.getElementById("diversitySub").textContent = divLabel + " diversity";
}

function renderSentimentDetail(sentiment) {
    const section = document.getElementById("sentimentDetail");
    if (!sentiment) { section.classList.add("hidden"); return; }

    const posWords = sentiment.positive_words || [];
    const negWords = sentiment.negative_words || [];

    if (posWords.length === 0 && negWords.length === 0) {
        section.classList.add("hidden");
        return;
    }

    section.classList.remove("hidden");

    const posContainer = document.getElementById("positiveWords");
    const negContainer = document.getElementById("negativeWords");

    posContainer.innerHTML = posWords.length > 0
        ? posWords.map(w => `<span class="word-chip">${escapeHTML(w)}</span>`).join("")
        : '<span class="no-words">None found</span>';

    negContainer.innerHTML = negWords.length > 0
        ? negWords.map(w => `<span class="word-chip">${escapeHTML(w)}</span>`).join("")
        : '<span class="no-words">None found</span>';
}

function animateNumber(el, start, end, duration) {
    const startTime = performance.now();
    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        el.textContent = Math.round(start + (end - start) * eased);
        if (progress < 1) requestAnimationFrame(update);
    }
    requestAnimationFrame(update);
}

// ─── Plagiarism Check ────────────────────────────────────────────
async function checkPlagiarism() {
    const text = plagInput.value.trim();
    if (text.length < 20) {
        showToast("Please enter at least 20 characters for plagiarism checking.");
        return;
    }

    const btn = document.getElementById("plagBtn");
    const resultsPanel = document.getElementById("plagResultsPanel");
    const loadingState = document.getElementById("plagLoadingState");
    const resultsState = document.getElementById("plagResultsState");

    btn.disabled = true;
    btn.querySelector("span").textContent = "Scanning...";
    resultsPanel.classList.remove("hidden");
    loadingState.classList.remove("hidden");
    resultsState.classList.add("hidden");

    try {
        const response = await fetch(`${API_BASE}/api/plagiarism`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text }),
        });

        if (!response.ok) throw new Error(`Server error: ${response.status}`);
        const data = await response.json();
        if (data.error) throw new Error(data.error);

        await sleep(1200);
        loadingState.classList.add("hidden");
        resultsState.classList.remove("hidden");
        renderPlagiarismResults(data);

    } catch (error) {
        console.error("Plagiarism error:", error);
        loadingState.classList.add("hidden");
        showToast("Could not connect to the backend. Make sure the Flask server is running on port 5000.");
    } finally {
        btn.disabled = false;
        btn.querySelector("span").textContent = "Check Plagiarism";
    }
}

function renderPlagiarismResults(data) {
    const score = data.overall_score || 0;
    const originality = Math.max(0, 100 - score);

    const circumference = 2 * Math.PI * 52;
    const offset = circumference - (originality / 100) * circumference;
    const gaugeFill = document.getElementById("plagGaugeFill");
    const gaugeValue = document.getElementById("plagGaugeValue");

    gaugeFill.style.strokeDashoffset = circumference;
    requestAnimationFrame(() => {
        requestAnimationFrame(() => { gaugeFill.style.strokeDashoffset = offset; });
    });
    animateNumber(gaugeValue, 0, Math.round(originality), 1000);

    const label = document.getElementById("plagLabel");
    if (originality >= 80) {
        label.textContent = "Highly Original";
        label.style.color = "var(--real-color)";
        gaugeFill.style.stroke = "var(--real-color)";
    } else if (originality >= 50) {
        label.textContent = "Partially Original";
        label.style.color = "var(--warning-color)";
        gaugeFill.style.stroke = "var(--warning-color)";
    } else {
        label.textContent = "Significant Similarity Found";
        label.style.color = "var(--fake-color)";
        gaugeFill.style.stroke = "var(--fake-color)";
    }

    document.getElementById("plagSentences").textContent = `${data.sentence_count || 0} sentences analyzed`;
    document.getElementById("plagMatches").textContent = `${data.matched_count || 0} matches found`;

    const matchesList = document.getElementById("matchesList");
    const matchesSection = document.getElementById("plagMatchesSection");
    const noMatches = document.getElementById("plagNoMatches");

    matchesList.innerHTML = "";

    if (data.matches && data.matches.length > 0) {
        matchesSection.classList.remove("hidden");
        noMatches.classList.add("hidden");

        data.matches.forEach((match, idx) => {
            const level = match.similarity >= 60 ? "high" : match.similarity >= 30 ? "medium" : "low";
            const card = document.createElement("div");
            card.className = "match-card";
            card.style.setProperty("--i", idx + 1);
            card.innerHTML = `
                <div class="match-header">
                    <span class="match-label">Your Text</span>
                    <span class="match-similarity ${level}">${match.similarity}% match</span>
                </div>
                <div class="match-text input-text">"${escapeHTML(match.input_sentence)}"</div>
                <div class="match-source-label">Matched Source</div>
                <div class="match-text">"${escapeHTML(match.matched_source)}"</div>
            `;
            matchesList.appendChild(card);
        });
    } else {
        matchesSection.classList.add("hidden");
        noMatches.classList.remove("hidden");
    }
}

// ─── History ─────────────────────────────────────────────────────
function saveToHistory(text, data) {
    const history = getHistory();
    history.unshift({
        id: Date.now(),
        text: text.substring(0, 200),
        prediction: data.prediction,
        confidence: data.confidence,
        sentiment: data.sentiment?.label || "—",
        readability: data.readability?.grade || "—",
        timestamp: new Date().toISOString(),
    });
    if (history.length > 50) history.pop();
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
}

function getHistory() {
    try { return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]"); }
    catch { return []; }
}

function renderHistory() {
    const list = document.getElementById("historyList");
    const clearBtn = document.getElementById("clearHistoryBtn");
    const history = getHistory();

    if (history.length === 0) {
        list.innerHTML = `
            <div class="empty-state">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <circle cx="12" cy="12" r="10"/><polyline points="12,6 12,12 16,14"/>
                </svg>
                <p>No analyses yet</p>
                <span>Results will appear here after you analyze an article</span>
            </div>`;
        clearBtn.style.display = "none";
        return;
    }

    clearBtn.style.display = "inline-flex";
    list.innerHTML = "";

    history.forEach((item) => {
        const isFake = item.prediction === "FAKE";
        const date = new Date(item.timestamp);
        const timeStr = date.toLocaleDateString("en-IN", {
            day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"
        });

        const div = document.createElement("div");
        div.className = "history-item";
        div.innerHTML = `
            <div class="history-badge ${isFake ? "fake" : "real"}">${isFake ? "FAKE" : "REAL"}</div>
            <div class="history-info">
                <div class="history-text">${escapeHTML(item.text)}</div>
                <div class="history-meta">${timeStr} · ${item.sentiment || "—"} · ${item.readability || "—"}</div>
            </div>
            <div class="history-confidence" style="color: ${isFake ? "var(--fake-color)" : "var(--real-color)"}">${item.confidence}%</div>
        `;

        div.addEventListener("click", () => {
            newsInput.value = item.text;
            charCount.textContent = item.text.length;
            switchTab("analyzer");
        });

        list.appendChild(div);
    });
}

function clearHistory() {
    if (confirm("Clear all analysis history?")) {
        localStorage.removeItem(HISTORY_KEY);
        renderHistory();
    }
}

// ─── Model Stats (About page) ───────────────────────────────────
async function loadModelStats() {
    try {
        const res = await fetch(`${API_BASE}/api/stats`);
        if (!res.ok) return;
        const data = await res.json();

        document.getElementById("statModel").textContent = data.model_type || "—";
        document.getElementById("statFeatures").textContent = data.features || "—";
        document.getElementById("statSamples").textContent = data.training_samples || "—";
        document.getElementById("statCorpus").textContent = (data.plagiarism_corpus_size || "—") + " articles";
        const statusEl = document.getElementById("statStatus");
        statusEl.textContent = data.status === "operational" ? "Operational" : "Unknown";
        statusEl.className = data.status === "operational" ? "stat-val status-online" : "stat-val";
    } catch {
        document.getElementById("statStatus").textContent = "Offline";
        document.getElementById("statStatus").className = "stat-val";
    }
}

// ─── Utilities ───────────────────────────────────────────────────
function clearInput() {
    newsInput.value = "";
    charCount.textContent = "0";
    document.getElementById("resultsPanel").classList.add("hidden");
}

function analyzeAnother() {
    newsInput.value = "";
    charCount.textContent = "0";
    document.getElementById("resultsPanel").classList.add("hidden");
    newsInput.focus();
}

function copyResults() {
    if (!lastResult) return;
    const isFake = lastResult.prediction === "FAKE";
    const r = lastResult;
    const report = `TruthScanner Analysis Report
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Verdict: ${isFake ? "LIKELY FAKE" : "LIKELY CREDIBLE"}
Confidence: ${r.confidence}%
Real Probability: ${r.probabilities?.REAL || 0}%
Fake Probability: ${r.probabilities?.FAKE || 0}%

Readability: ${r.readability?.grade || "—"} (Score: ${r.readability?.score || "—"}, Level: ${r.readability?.level || "—"})
Sentiment: ${r.sentiment?.label || "—"} (Score: ${r.sentiment?.score || 0})
Vocabulary Diversity: ${r.analysis?.lexical_diversity || 0}%

Text Analyzed:
"${r._inputText?.substring(0, 400) || ""}"

Analysis Indicators:
${r.analysis?.indicators?.map(i => `  ${i.type === "warning" ? "⚠" : i.type === "positive" ? "✓" : "ℹ"} ${i.text}`).join("\n") || "  None"}

Sentiment Keywords:
  Positive: ${r.sentiment?.positive_words?.join(", ") || "none"}
  Negative: ${r.sentiment?.negative_words?.join(", ") || "none"}
`;

    navigator.clipboard.writeText(report).then(() => {
        showToast("Report copied to clipboard!");
    }).catch(() => {
        showToast("Could not copy. Try selecting the text manually.");
    });
}

function escapeHTML(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
}

function sleep(ms) { return new Promise((resolve) => setTimeout(resolve, ms)); }

// ─── Toast Notifications  ───────────────────────────────────────
function showToast(message) {
    const existing = document.querySelector(".toast");
    if (existing) existing.remove();

    const toast = document.createElement("div");
    toast.className = "toast";
    toast.textContent = message;
    toast.style.cssText = `
        position: fixed; bottom: 24px; left: 50%; transform: translateX(-50%) translateY(20px);
        background: var(--bg-elevated); color: var(--text-primary); padding: 12px 24px;
        border-radius: var(--radius-sm); border: 1px solid var(--border-medium);
        font-size: 0.87rem; font-family: inherit; z-index: 9999; opacity: 0;
        transition: all 0.3s ease; box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        max-width: 90vw; text-align: center;
    `;

    document.body.appendChild(toast);
    requestAnimationFrame(() => {
        toast.style.opacity = "1";
        toast.style.transform = "translateX(-50%) translateY(0)";
    });

    setTimeout(() => {
        toast.style.opacity = "0";
        toast.style.transform = "translateX(-50%) translateY(20px)";
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

// ─── Initialize ──────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    renderHistory();
    checkApiStatus();
    // Re-check API status every 30 seconds
    setInterval(checkApiStatus, 30000);
});
