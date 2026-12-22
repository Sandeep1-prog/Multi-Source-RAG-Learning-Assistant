const state = {
  kbId: "",
  sourceType: "PDF",
  sourceName: "",
  documentsCount: 0,
  chunksCount: 0,
  retrievalMode: "",
  metrics: [],
  analytics: [],
};

const pdfInputGroup = document.getElementById("pdfInputGroup");
const csvInputGroup = document.getElementById("csvInputGroup");
const urlInputGroup = document.getElementById("urlInputGroup");
const pdfInput = document.getElementById("pdfInput");
const csvInput = document.getElementById("csvInput");
const websiteUrlInput = document.getElementById("websiteUrlInput");
const languageSelect = document.getElementById("languageSelect");
const buildBtn = document.getElementById("buildBtn");
const sampleBtn = document.getElementById("sampleBtn");
const clearBtn = document.getElementById("clearBtn");
const buildBanner = document.getElementById("buildBanner");
const statusBadge = document.getElementById("statusBadge");
const statusDetails = document.getElementById("statusDetails");
const statusSource = document.getElementById("statusSource");
const statusChunks = document.getElementById("statusChunks");
const statusEngine = document.getElementById("statusEngine");
const apiKeyNotice = document.getElementById("apiKeyNotice");

const chatEmptyState = document.getElementById("chatEmptyState");
const quickPrompts = document.getElementById("quickPrompts");
const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const questionInput = document.getElementById("questionInput");
const askBtn = document.getElementById("askBtn");

const generatePlanBtn = document.getElementById("generatePlanBtn");
const carePlanEmpty = document.getElementById("carePlanEmpty");
const carePlanGrid = document.getElementById("carePlanGrid");
const planSummary = document.getElementById("planSummary");
const planMeds = document.getElementById("planMeds");
const planRedFlags = document.getElementById("planRedFlags");
const planFollowUp = document.getElementById("planFollowUp");
const planQuestions = document.getElementById("planQuestions");

const kbEmpty = document.getElementById("kbEmpty");
const kbTableWrap = document.getElementById("kbTableWrap");
const kbTableBody = document.getElementById("kbTableBody");

const analyticsEmpty = document.getElementById("analyticsEmpty");
const analyticsTableWrap = document.getElementById("analyticsTableWrap");
const analyticsTableBody = document.getElementById("analyticsTableBody");

function updateSourceInputs() {
  pdfInputGroup.classList.toggle("hidden", state.sourceType !== "PDF");
  csvInputGroup.classList.toggle("hidden", state.sourceType !== "CSV");
  urlInputGroup.classList.toggle("hidden", state.sourceType !== "WEBSITE");
}

document.querySelectorAll('input[name="sourceType"]').forEach((radio) => {
  radio.addEventListener("change", (e) => {
    state.sourceType = e.target.value;
    updateSourceInputs();
  });
});

document.querySelectorAll(".tab").forEach((tabBtn) => {
  tabBtn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    tabBtn.classList.add("active");
    document.getElementById(`tab-${tabBtn.dataset.tab}`).classList.add("active");
  });
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    questionInput.value = chip.dataset.q;
    chatForm.dispatchEvent(new Event("submit"));
  });
});

function showBanner(message, type) {
  buildBanner.textContent = message;
  buildBanner.className = `status-banner ${type}`;
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function renderTable(rows, emptyEl, wrapEl, bodyEl) {
  if (!rows || rows.length === 0) {
    emptyEl.classList.remove("hidden");
    wrapEl.classList.add("hidden");
    bodyEl.innerHTML = "";
    return;
  }
  emptyEl.classList.add("hidden");
  wrapEl.classList.remove("hidden");
  bodyEl.innerHTML = rows
    .map((r) => `<tr><td>${escapeHtml(r.metric)}</td><td>${escapeHtml(String(r.value))}</td></tr>`)
    .join("");
}

function renderList(el, items) {
  el.innerHTML = "";
  (items || []).forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    el.appendChild(li);
  });
}

function renderStatus() {
  if (state.kbId && state.chunksCount > 0) {
    statusBadge.textContent = "Hybrid VectorDB Ready";
    statusBadge.className = "badge badge-success";
    statusDetails.classList.remove("hidden");
    statusSource.textContent = state.sourceName || state.sourceType;
    statusChunks.textContent = String(state.chunksCount);
    statusEngine.textContent = state.retrievalMode || "Hybrid";
    chatEmptyState.classList.add("hidden");
    quickPrompts.classList.remove("hidden");
  } else {
    statusBadge.textContent = "Load a clinical document to begin";
    statusBadge.className = "badge badge-info";
    statusDetails.classList.add("hidden");
    chatEmptyState.classList.remove("hidden");
    quickPrompts.classList.add("hidden");
    carePlanGrid.classList.add("hidden");
    carePlanEmpty.classList.remove("hidden");
  }
  renderTable(state.metrics, kbEmpty, kbTableWrap, kbTableBody);
  renderTable(state.analytics, analyticsEmpty, analyticsTableWrap, analyticsTableBody);
}

function appendMessage(role, content, sources = []) {
  const div = document.createElement("div");
  div.className = `msg msg-${role}`;
  div.textContent = content;

  if (sources && sources.length > 0) {
    const details = document.createElement("details");
    details.className = "sources-details";
    const summary = document.createElement("summary");
    summary.textContent = `📚 Retrieved Clinical Sources (${sources.length})`;
    const listWrap = document.createElement("div");
    listWrap.style.marginTop = "8px";

    sources.forEach((src, idx) => {
      const card = document.createElement("div");
      card.className = "source-item";

      if (typeof src === "string") {
        card.textContent = src;
      } else {
        const header = document.createElement("div");
        const title = document.createElement("strong");
        title.textContent = `[Source ${idx + 1}] ${src.label}`;
        header.appendChild(title);

        const scoreParts = [];
        if (src.dense_score !== null && src.dense_score !== undefined) {
          scoreParts.push(`cos=${Number(src.dense_score).toFixed(3)}`);
        }
        if (src.bm25_score !== null && src.bm25_score !== undefined) {
          scoreParts.push(`bm25=${Number(src.bm25_score).toFixed(2)}`);
        }
        if (src.rrf_score !== null && src.rrf_score !== undefined) {
          scoreParts.push(`rrf=${Number(src.rrf_score).toFixed(4)}`);
        }
        if (scoreParts.length > 0) {
          const badge = document.createElement("span");
          badge.className = "source-scores";
          badge.textContent = scoreParts.join(" · ");
          header.appendChild(badge);
        }
        card.appendChild(header);

        if (src.snippet) {
          const snip = document.createElement("div");
          snip.className = "source-snippet";
          snip.textContent = src.snippet;
          card.appendChild(snip);
        }
      }

      listWrap.appendChild(card);
    });

    details.appendChild(summary);
    details.appendChild(listWrap);
    div.appendChild(details);
  }

  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function runBuild(formData, triggerBtn, idleLabel) {
  triggerBtn.disabled = true;
  triggerBtn.textContent = "Indexing VectorDB...";
  showBanner("Chunking, embedding with Hugging Face, and indexing into FAISS VectorDB...", "success");

  try {
    const res = await fetch("/api/build", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      showBanner(data.message || data.detail || "Build failed.", "error");
      return;
    }

    state.kbId = data.kb_id;
    state.sourceType = data.source_type;
    state.sourceName = data.source_name;
    state.documentsCount = data.documents_count;
    state.chunksCount = data.chunks_count;
    state.retrievalMode = data.retrieval_mode || "";
    state.metrics = data.metrics || [];
    state.analytics = [];
    chatMessages.innerHTML = "";
    carePlanGrid.classList.add("hidden");
    carePlanEmpty.classList.remove("hidden");

    showBanner(data.message, "success");
    renderStatus();
  } catch (err) {
    showBanner(`Request failed: ${err.message}`, "error");
  } finally {
    triggerBtn.disabled = false;
    triggerBtn.textContent = idleLabel;
  }
}

buildBtn.addEventListener("click", async () => {
  const formData = new FormData();
  formData.append("source_type", state.sourceType);

  if (state.sourceType === "PDF") {
    if (!pdfInput.files[0]) {
      showBanner("Please upload a clinical PDF file.", "error");
      return;
    }
    formData.append("file", pdfInput.files[0]);
  } else if (state.sourceType === "CSV") {
    if (!csvInput.files[0]) {
      showBanner("Please upload a lab/vitals CSV file.", "error");
      return;
    }
    formData.append("file", csvInput.files[0]);
  } else {
    formData.append("website_url", websiteUrlInput.value.trim());
  }

  await runBuild(formData, buildBtn, "🚀 Build Clinical KB");
});

sampleBtn.addEventListener("click", async () => {
  const formData = new FormData();
  formData.append("source_type", "SAMPLE");
  await runBuild(formData, sampleBtn, "📋 Load Sample Discharge PDF");
});

clearBtn.addEventListener("click", async () => {
  if (state.kbId) {
    try {
      const formData = new FormData();
      formData.append("kb_id", state.kbId);
      await fetch("/api/clear", { method: "POST", body: formData });
    } catch {
      // Ignore cleanup errors
    }
  }
  state.kbId = "";
  state.sourceName = "";
  state.documentsCount = 0;
  state.chunksCount = 0;
  state.retrievalMode = "";
  state.metrics = [];
  state.analytics = [];
  chatMessages.innerHTML = "";
  buildBanner.className = "status-banner hidden";
  renderStatus();
});

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  if (!state.kbId) {
    appendMessage("error", "Build the Clinical Knowledge Base first.");
    return;
  }

  appendMessage("user", question);
  questionInput.value = "";
  askBtn.disabled = true;
  askBtn.textContent = "Searching...";

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        kb_id: state.kbId,
        language: languageSelect.value,
      }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      appendMessage("error", data.message || data.detail || "Question answering failed.");
      return;
    }

    state.analytics = data.analytics || [];
    let role = "assistant";
    if (data.guardrail_triggered) role = "guardrail";
    else if (data.low_confidence) role = "low-confidence";
    appendMessage(role, data.answer, data.sources || []);
    renderStatus();
  } catch (err) {
    appendMessage("error", `Request failed: ${err.message}`);
  } finally {
    askBtn.disabled = false;
    askBtn.textContent = "Send";
  }
});

generatePlanBtn.addEventListener("click", async () => {
  if (!state.kbId) {
    carePlanEmpty.textContent = "Build a Clinical Knowledge Base from the sidebar first.";
    carePlanEmpty.classList.remove("hidden");
    return;
  }

  generatePlanBtn.disabled = true;
  generatePlanBtn.textContent = "Generating...";

  try {
    const res = await fetch("/api/care-plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        kb_id: state.kbId,
        language: languageSelect.value,
      }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      carePlanEmpty.textContent = data.message || data.detail || "Care plan generation failed.";
      carePlanEmpty.classList.remove("hidden");
      carePlanGrid.classList.add("hidden");
      return;
    }

    const plan = data.plan || {};
    planSummary.textContent = plan.summary || "";
    renderList(planMeds, plan.medications);
    renderList(planRedFlags, plan.red_flags);
    renderList(planFollowUp, plan.follow_up);
    renderList(planQuestions, plan.doctor_questions);

    carePlanEmpty.classList.add("hidden");
    carePlanGrid.classList.remove("hidden");
  } catch (err) {
    carePlanEmpty.textContent = `Request failed: ${err.message}`;
    carePlanEmpty.classList.remove("hidden");
  } finally {
    generatePlanBtn.disabled = false;
    generatePlanBtn.textContent = "✨ Generate Care Plan";
  }
});

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (!data.groq_configured) {
      apiKeyNotice.textContent = "GROQ_API_KEY is not set on the server. Add it as an environment variable to enable answering.";
      apiKeyNotice.classList.remove("hidden");
    }
  } catch {
    // Ignore transient health check failures
  }
}

updateSourceInputs();
renderStatus();
checkHealth();
