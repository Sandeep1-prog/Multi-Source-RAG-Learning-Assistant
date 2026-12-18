const state = {
  sourceType: "PDF",
  sourceName: "",
  documentsCount: 0,
  chunks: [],
  metrics: [],
  analytics: [],
  chatHistory: [],
};

const pdfInputGroup = document.getElementById("pdfInputGroup");
const csvInputGroup = document.getElementById("csvInputGroup");
const urlInputGroup = document.getElementById("urlInputGroup");
const pdfInput = document.getElementById("pdfInput");
const csvInput = document.getElementById("csvInput");
const websiteUrlInput = document.getElementById("websiteUrlInput");
const buildBtn = document.getElementById("buildBtn");
const clearBtn = document.getElementById("clearBtn");
const buildBanner = document.getElementById("buildBanner");
const statusBadge = document.getElementById("statusBadge");
const statusDetails = document.getElementById("statusDetails");
const statusSource = document.getElementById("statusSource");
const statusChunks = document.getElementById("statusChunks");
const apiKeyNotice = document.getElementById("apiKeyNotice");

const chatEmptyState = document.getElementById("chatEmptyState");
const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const questionInput = document.getElementById("questionInput");
const askBtn = document.getElementById("askBtn");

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

function showBanner(message, type) {
  buildBanner.textContent = message;
  buildBanner.className = `status-banner ${type}`;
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

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function renderStatus() {
  if (state.chunks.length > 0) {
    statusBadge.textContent = "Retriever Ready";
    statusBadge.className = "badge badge-success";
    statusDetails.classList.remove("hidden");
    statusSource.textContent = state.sourceType;
    statusChunks.textContent = String(state.chunks.length);
    chatEmptyState.classList.add("hidden");
  } else {
    statusBadge.textContent = "Build a Knowledge Base to begin";
    statusBadge.className = "badge badge-info";
    statusDetails.classList.add("hidden");
    chatEmptyState.classList.remove("hidden");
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
    summary.textContent = `📚 Sources (${sources.length})`;
    const ul = document.createElement("ul");
    sources.forEach((src) => {
      const li = document.createElement("li");
      li.textContent = src;
      ul.appendChild(li);
    });
    details.appendChild(summary);
    details.appendChild(ul);
    div.appendChild(details);
  }

  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

buildBtn.addEventListener("click", async () => {
  const formData = new FormData();
  formData.append("source_type", state.sourceType);

  if (state.sourceType === "PDF") {
    if (!pdfInput.files[0]) {
      showBanner("Please upload a PDF file.", "error");
      return;
    }
    formData.append("file", pdfInput.files[0]);
  } else if (state.sourceType === "CSV") {
    if (!csvInput.files[0]) {
      showBanner("Please upload a CSV file.", "error");
      return;
    }
    formData.append("file", csvInput.files[0]);
  } else {
    formData.append("website_url", websiteUrlInput.value.trim());
  }

  buildBtn.disabled = true;
  buildBtn.textContent = "Building...";
  showBanner("Loading, chunking, and indexing source...", "success");

  try {
    const res = await fetch("/api/build", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      showBanner(data.message || data.detail || "Build failed.", "error");
      return;
    }

    state.sourceName = data.source_name;
    state.documentsCount = data.documents_count;
    state.chunks = data.chunks;
    state.metrics = data.metrics;
    state.analytics = [];
    state.chatHistory = [];
    chatMessages.innerHTML = "";

    showBanner(data.message, "success");
    renderStatus();
  } catch (err) {
    showBanner(`Request failed: ${err.message}`, "error");
  } finally {
    buildBtn.disabled = false;
    buildBtn.textContent = "🚀 Build Knowledge Base";
  }
});

clearBtn.addEventListener("click", () => {
  state.sourceName = "";
  state.documentsCount = 0;
  state.chunks = [];
  state.metrics = [];
  state.analytics = [];
  state.chatHistory = [];
  chatMessages.innerHTML = "";
  buildBanner.className = "status-banner hidden";
  renderStatus();
});

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  if (state.chunks.length === 0) {
    appendMessage("error", "Build the Knowledge Base first.");
    return;
  }

  appendMessage("user", question);
  questionInput.value = "";
  askBtn.disabled = true;
  askBtn.textContent = "Thinking...";

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        chunks: state.chunks,
        source_type: state.sourceType,
        source_name: state.sourceName,
        documents_count: state.documentsCount,
      }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      appendMessage("error", data.message || data.detail || "Question answering failed.");
      return;
    }

    state.analytics = data.analytics || [];
    appendMessage("assistant", data.answer, data.sources || []);
    renderStatus();
  } catch (err) {
    appendMessage("error", `Request failed: ${err.message}`);
  } finally {
    askBtn.disabled = false;
    askBtn.textContent = "Send";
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
