(() => {
  "use strict";

  const SESSION_STORAGE_KEY = "research_agent_session_id";
  const DEFAULT_BASE_URL = "http://localhost:1234/v1";

  const state = {
    sessionId: getOrCreateSessionId(),
    maxSteps: 6,
    defaultModel: "",
    selectedModel: "",
    defaultEngine: "scratch",
    selectedEngine: "scratch",
    engines: [],
    baseUrl: DEFAULT_BASE_URL,
    llmReachable: false,
    bannerDismissed: false,
    isStreaming: false,
    abortController: null,
    workspaceOpen: false,
    activeTab: "sessions",
    notesSearchTimer: null,
  };

  // DOM references
  const dom = {
    statusBadge: document.getElementById("status-badge"),
    statusText: document.getElementById("status-text"),
    engineSelect: document.getElementById("engine-select"),
    modelSelect: document.getElementById("model-select"),
    workspaceToggleBtn: document.getElementById("workspace-toggle-btn"),
    newChatBtn: document.getElementById("new-chat-btn"),
    offlineBanner: document.getElementById("offline-banner"),
    offlineBannerDetail: document.getElementById("offline-banner-detail"),
    offlineBaseUrl: document.getElementById("offline-base-url"),
    retryConnectionBtn: document.getElementById("retry-connection-btn"),
    dismissBannerBtn: document.getElementById("dismiss-banner-btn"),
    chatContainer: document.getElementById("chat-container"),
    welcomeScreen: document.getElementById("welcome-screen"),
    starterPrompts: document.getElementById("starter-prompts"),
    toolsMeta: document.getElementById("tools-meta"),
    messages: document.getElementById("messages"),
    chatForm: document.getElementById("chat-form"),
    messageInput: document.getElementById("message-input"),
    sendBtn: document.getElementById("send-btn"),
    stopBtn: document.getElementById("stop-btn"),
    sessionIndicator: document.getElementById("session-indicator"),
    // Workspace drawer
    workspaceBackdrop: document.getElementById("workspace-backdrop"),
    workspaceDrawer: document.getElementById("workspace-drawer"),
    workspaceCloseBtn: document.getElementById("workspace-close-btn"),
    drawerTabs: document.querySelectorAll(".drawer-tab"),
    drawerPanels: document.querySelectorAll(".drawer-panel"),
    // Sessions tab
    refreshSessionsBtn: document.getElementById("refresh-sessions-btn"),
    sessionsList: document.getElementById("sessions-list"),
    // Notes tab
    refreshNotesBtn: document.getElementById("refresh-notes-btn"),
    notesSearchInput: document.getElementById("notes-search-input"),
    noteCreateForm: document.getElementById("note-create-form"),
    noteTitleInput: document.getElementById("note-title-input"),
    noteContentInput: document.getElementById("note-content-input"),
    noteTagsInput: document.getElementById("note-tags-input"),
    notesFeedback: document.getElementById("notes-feedback"),
    notesList: document.getElementById("notes-list"),
    // Knowledge (RAG) tab
    refreshRagBtn: document.getElementById("refresh-rag-btn"),
    ragDropzone: document.getElementById("rag-dropzone"),
    ragFileInput: document.getElementById("rag-file-input"),
    ragFeedback: document.getElementById("rag-feedback"),
    ragStats: document.getElementById("rag-stats"),
    ragSourcesList: document.getElementById("rag-sources-list"),
    // Traces tab
    refreshTracesBtn: document.getElementById("refresh-traces-btn"),
    kpiTotalRuns: document.getElementById("kpi-total-runs"),
    kpiAvgLatency: document.getElementById("kpi-avg-latency"),
    kpiTotalTokens: document.getElementById("kpi-total-tokens"),
    kpiErrorCount: document.getElementById("kpi-error-count"),
    tracesList: document.getElementById("traces-list"),
  };

  function generateSessionId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return `sess-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  }

  function getOrCreateSessionId() {
    try {
      const existing = window.sessionStorage.getItem(SESSION_STORAGE_KEY);
      if (existing) return existing;
      const fresh = generateSessionId();
      window.sessionStorage.setItem(SESSION_STORAGE_KEY, fresh);
      return fresh;
    } catch {
      return generateSessionId();
    }
  }

  function updateSessionIndicator() {
    const shortId = state.sessionId.slice(0, 8);
    dom.sessionIndicator.textContent = `session: ${shortId}`;
    dom.sessionIndicator.title = `Active session ID: ${state.sessionId}`;
  }

  // ---------- Safe HTML / Markdown Rendering ----------

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function sanitizeUrl(rawUrl) {
    const trimmed = String(rawUrl || "").trim();
    if (!trimmed) return null;
    try {
      const parsed = new URL(trimmed, window.location.origin);
      if (
        parsed.protocol === "http:" ||
        parsed.protocol === "https:" ||
        parsed.protocol === "mailto:"
      ) {
        return parsed.href;
      }
      return null;
    } catch {
      return null;
    }
  }

  function renderInlineFallback(escapedText) {
    // Extract inline code first so markdown chars inside code aren't parsed.
    const codeSpans = [];
    let text = escapedText.replace(/`([^`\n]+)`/g, (_, code) => {
      const idx = codeSpans.push(`<code>${code}</code>`) - 1;
      return `\u0000CODE${idx}\u0000`;
    });

    // Links: [label](url)
    text = text.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, url) => {
      const unescapedUrl = url.replace(/&amp;/g, "&");
      const safe = sanitizeUrl(unescapedUrl);
      if (!safe) return `${label} (${url})`;
      return `<a href="${escapeHtml(safe)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    });

    // Auto-link bare URLs not already inside quotes/hrefs
    text = text.replace(/(^|[\s(])(https?:\/\/[^\s<)]+)/g, (_, prefix, url) => {
      const cleanUrl = url.replace(/[.,;:!?]+$/, "");
      const trailing = url.slice(cleanUrl.length);
      const safe = sanitizeUrl(cleanUrl.replace(/&amp;/g, "&"));
      if (!safe) return `${prefix}${url}`;
      return `${prefix}<a href="${escapeHtml(safe)}" target="_blank" rel="noopener noreferrer">${cleanUrl}</a>${trailing}`;
    });

    // Bold and italic
    text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/__([^_]+)__/g, "<strong>$1</strong>");
    text = text.replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, "<em>$1</em>");
    text = text.replace(/(?<!_)_([^_\n]+)_(?!_)/g, "<em>$1</em>");

    // Restore inline code
    text = text.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeSpans[Number(idx)] || "");
    return text;
  }

  function renderMarkdownFallback(markdown) {
    const src = String(markdown ?? "").replace(/\r\n/g, "\n");
    const lines = src.split("\n");
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];

      // Fenced code block
      const fenceMatch = line.match(/^```([\w-]*)\s*$/);
      if (fenceMatch) {
        const lang = fenceMatch[1] ? ` class="language-${escapeHtml(fenceMatch[1])}"` : "";
        const buf = [];
        i += 1;
        while (i < lines.length && !/^```\s*$/.test(lines[i])) {
          buf.push(escapeHtml(lines[i]));
          i += 1;
        }
        i += 1; // skip closing fence
        out.push(`<pre><code${lang}>${buf.join("\n")}</code></pre>`);
        continue;
      }

      // Blank line
      if (!line.trim()) {
        i += 1;
        continue;
      }

      // Horizontal rule
      if (/^\s*([-*_])\1\1+\s*$/.test(line)) {
        out.push("<hr />");
        i += 1;
        continue;
      }

      // Heading
      const headingMatch = line.match(/^(#{1,4})\s+(.*)$/);
      if (headingMatch) {
        const level = headingMatch[1].length;
        out.push(`<h${level}>${renderInlineFallback(escapeHtml(headingMatch[2]))}</h${level}>`);
        i += 1;
        continue;
      }

      // Blockquote
      if (/^>\s?/.test(line)) {
        const quoteLines = [];
        while (i < lines.length && /^>\s?/.test(lines[i])) {
          quoteLines.push(renderInlineFallback(escapeHtml(lines[i].replace(/^>\s?/, ""))));
          i += 1;
        }
        out.push(`<blockquote><p>${quoteLines.join("<br />")}</p></blockquote>`);
        continue;
      }

      // Unordered list
      if (/^\s*[-*+]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push(`<li>${renderInlineFallback(escapeHtml(lines[i].replace(/^\s*[-*+]\s+/, "")))}</li>`);
          i += 1;
        }
        out.push(`<ul>${items.join("")}</ul>`);
        continue;
      }

      // Ordered list
      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(`<li>${renderInlineFallback(escapeHtml(lines[i].replace(/^\s*\d+\.\s+/, "")))}</li>`);
          i += 1;
        }
        out.push(`<ol>${items.join("")}</ol>`);
        continue;
      }

      // Paragraph
      const paraLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^```/.test(lines[i]) &&
        !/^(#{1,4})\s+/.test(lines[i]) &&
        !/^>\s?/.test(lines[i]) &&
        !/^\s*[-*+]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i]) &&
        !/^\s*([-*_])\1\1+\s*$/.test(lines[i])
      ) {
        paraLines.push(renderInlineFallback(escapeHtml(lines[i])));
        i += 1;
      }
      out.push(`<p>${paraLines.join("<br />")}</p>`);
    }

    return out.join("\n");
  }

  function renderSafeMarkdownInto(container, markdown) {
    const text = String(markdown ?? "");
    const hasMarked = typeof window.marked !== "undefined" && typeof window.marked.parse === "function";
    const hasPurify = typeof window.DOMPurify !== "undefined" && typeof window.DOMPurify.sanitize === "function";

    if (hasMarked && hasPurify) {
      const rawHtml = window.marked.parse(text, { gfm: true, breaks: true });
      const cleanHtml = window.DOMPurify.sanitize(rawHtml, { USE_PROFILES: { html: true } });
      container.innerHTML = cleanHtml;
    } else {
      container.innerHTML = renderMarkdownFallback(text);
    }

    // Ensure all links are safe and open in a new tab with rel protections.
    container.querySelectorAll("a").forEach((anchor) => {
      const rawHref = anchor.getAttribute("href");
      const safe = sanitizeUrl(rawHref);
      if (!safe) {
        anchor.replaceWith(document.createTextNode(anchor.textContent || ""));
        return;
      }
      anchor.setAttribute("href", safe);
      anchor.setAttribute("target", "_blank");
      anchor.setAttribute("rel", "noopener noreferrer");
    });
  }

  // ---------- Health & Models ----------

  function setStatusBadge(variant, label, tooltip) {
    dom.statusBadge.className = `status-badge status-${variant}`;
    dom.statusText.textContent = label;
    dom.statusBadge.title = tooltip;
  }

  function updateOfflineBanner(reachable, baseUrl, errorMessage) {
    state.baseUrl = baseUrl || DEFAULT_BASE_URL;
    dom.offlineBaseUrl.textContent = state.baseUrl;

    if (reachable) {
      dom.offlineBanner.hidden = true;
      state.bannerDismissed = false;
      return;
    }

    if (errorMessage) {
      dom.offlineBannerDetail.innerHTML =
        `Start LM Studio's Local Server on <code id="offline-base-url">${escapeHtml(state.baseUrl)}</code> and retry. ` +
        `<span style="opacity:0.82">(${escapeHtml(errorMessage)})</span>`;
    } else {
      dom.offlineBannerDetail.innerHTML =
        `Start LM Studio's Local Server on <code id="offline-base-url">${escapeHtml(state.baseUrl)}</code> and retry.`;
    }

    dom.offlineBanner.hidden = state.bannerDismissed;
  }

  function populateModelSelect(models, defaultModel, reachable) {
    const previous = state.selectedModel;
    dom.modelSelect.innerHTML = "";

    const list = Array.isArray(models) ? models.filter(Boolean) : [];
    if (list.length === 0) {
      const opt = document.createElement("option");
      opt.value = defaultModel || "";
      opt.textContent = reachable ? "No models loaded" : "LM Studio offline";
      dom.modelSelect.appendChild(opt);
      dom.modelSelect.disabled = true;
      state.selectedModel = defaultModel || "";
      return;
    }

    list.forEach((modelName) => {
      const opt = document.createElement("option");
      opt.value = modelName;
      opt.textContent = modelName;
      dom.modelSelect.appendChild(opt);
    });

    if (previous && list.includes(previous)) {
      dom.modelSelect.value = previous;
      state.selectedModel = previous;
    } else if (defaultModel && list.includes(defaultModel)) {
      dom.modelSelect.value = defaultModel;
      state.selectedModel = defaultModel;
    } else {
      dom.modelSelect.value = list[0];
      state.selectedModel = list[0];
    }

    dom.modelSelect.disabled = false;
  }

  function renderToolsMeta(tools) {
    if (!Array.isArray(tools) || tools.length === 0) {
      dom.toolsMeta.hidden = true;
      return;
    }
    dom.toolsMeta.innerHTML = "";
    const label = document.createElement("span");
    label.textContent = "Available tools:";
    dom.toolsMeta.appendChild(label);

    tools.forEach((name) => {
      const chip = document.createElement("span");
      chip.className = "tool-chip";
      chip.textContent = name;
      dom.toolsMeta.appendChild(chip);
    });
    dom.toolsMeta.hidden = false;
  }

  function populateEngineSelect(engines, defaultEngine) {
    if (!dom.engineSelect) return;
    const list = Array.isArray(engines) ? engines.filter(Boolean) : [];
    if (list.length === 0) return;

    const previous = state.selectedEngine;
    dom.engineSelect.innerHTML = "";

    const values = [];
    list.forEach((item) => {
      const id = typeof item === "string" ? item : item.id || item.name;
      if (!id) return;
      const label =
        typeof item === "string"
          ? item
          : item.label || item.name || item.id;
      const available =
        typeof item === "object" && item !== null && "available" in item
          ? Boolean(item.available)
          : true;

      const opt = document.createElement("option");
      opt.value = id;
      opt.textContent = available ? label : `${label} (unavailable)`;
      opt.disabled = !available;
      if (typeof item === "object" && item && item.description) {
        opt.title = item.description;
      }
      dom.engineSelect.appendChild(opt);
      if (available) values.push(id);
    });

    if (previous && values.includes(previous)) {
      dom.engineSelect.value = previous;
      state.selectedEngine = previous;
    } else if (defaultEngine && values.includes(defaultEngine)) {
      dom.engineSelect.value = defaultEngine;
      state.selectedEngine = defaultEngine;
    } else if (values.length > 0) {
      dom.engineSelect.value = values[0];
      state.selectedEngine = values[0];
    }
  }

  async function loadEngines() {
    if (!dom.engineSelect) return;
    try {
      const res = await fetch("/api/engines", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      state.engines = Array.isArray(data.engines) ? data.engines : [];
      state.defaultEngine = data.default_engine || "scratch";
      populateEngineSelect(state.engines, state.defaultEngine);
    } catch {
      // Keep default fallback options rendered in HTML.
    }
  }

  async function checkBackendStatus(forceShowBanner = false) {
    if (forceShowBanner) state.bannerDismissed = false;
    setStatusBadge("checking", "Checking…", "Checking LM Studio connection…");

    try {
      const [healthRes, modelsRes] = await Promise.all([
        fetch("/api/health", { cache: "no-store" }),
        fetch("/api/models", { cache: "no-store" }),
      ]);

      const health = healthRes.ok ? await healthRes.json() : null;
      const modelsData = modelsRes.ok ? await modelsRes.json() : null;

      if (health && typeof health.max_steps === "number" && health.max_steps > 0) {
        state.maxSteps = health.max_steps;
      }
      if (health && Array.isArray(health.tools)) {
        renderToolsMeta(health.tools);
      }

      const reachable = Boolean((modelsData && modelsData.reachable) || (health && health.llm && health.llm.ok));
      const baseUrl =
        (modelsData && modelsData.base_url) ||
        (health && health.llm && health.llm.base_url) ||
        DEFAULT_BASE_URL;
      const errorMsg =
        (modelsData && modelsData.error) ||
        (health && health.llm && health.llm.error) ||
        null;
      const models =
        (modelsData && Array.isArray(modelsData.models) && modelsData.models.length > 0 && modelsData.models) ||
        (health && health.llm && Array.isArray(health.llm.models) && health.llm.models) ||
        [];
      const defaultModel = (modelsData && modelsData.default_model) || "";

      state.llmReachable = reachable;
      state.defaultModel = defaultModel;

      populateModelSelect(models, defaultModel, reachable);
      updateOfflineBanner(reachable, baseUrl, errorMsg);

      if (reachable) {
        const modelCount = models.length;
        setStatusBadge(
          "online",
          "LM Studio connected",
          `Connected to ${baseUrl} (${modelCount} model${modelCount === 1 ? "" : "s"} available). Click to refresh.`
        );
      } else {
        setStatusBadge(
          "offline",
          "LM Studio offline",
          errorMsg
            ? `Unreachable at ${baseUrl}: ${errorMsg}. Click to retry.`
            : `Cannot reach LM Studio at ${baseUrl}. Click to retry.`
        );
      }
    } catch (err) {
      state.llmReachable = false;
      populateModelSelect([], "", false);
      setStatusBadge(
        "error",
        "API offline",
        `Failed to reach backend API: ${err.message || err}. Click to retry.`
      );
      updateOfflineBanner(false, state.baseUrl, err.message || "Backend API unreachable");
    }
  }

  // ---------- Composer Helpers ----------

  function autoResizeTextarea() {
    const el = dom.messageInput;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }

  function setStreamingUi(streaming) {
    state.isStreaming = streaming;
    dom.sendBtn.hidden = streaming;
    dom.stopBtn.hidden = !streaming;
    dom.newChatBtn.disabled = streaming;
  }

  function scrollToBottom(force = false) {
    const el = dom.chatContainer;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (force || distanceFromBottom < 140) {
      el.scrollTop = el.scrollHeight;
    }
  }

  function hideWelcomeScreen() {
    if (!dom.welcomeScreen.hidden) {
      dom.welcomeScreen.hidden = true;
    }
  }

  function showWelcomeScreen() {
    dom.welcomeScreen.hidden = false;
  }

  // ---------- Message & Trace Rendering ----------

  function appendUserMessage(text) {
    hideWelcomeScreen();
    const wrapper = document.createElement("div");
    wrapper.className = "message message-user";

    const bubble = document.createElement("div");
    bubble.className = "user-bubble";
    bubble.textContent = text;

    wrapper.appendChild(bubble);
    dom.messages.appendChild(wrapper);
    scrollToBottom(true);
    return wrapper;
  }

  function formatStepPlural(count) {
    return `${count} ${count === 1 ? "step" : "steps"}`;
  }

  function createAssistantTurn() {
    hideWelcomeScreen();

    const wrapper = document.createElement("article");
    wrapper.className = "message message-assistant";

    // Collapsible Agent Trace Panel
    const tracePanel = document.createElement("div");
    tracePanel.className = "trace-panel is-streaming";

    const traceToggle = document.createElement("button");
    traceToggle.type = "button";
    traceToggle.className = "trace-toggle";
    traceToggle.setAttribute("aria-expanded", "true");

    const toggleLeft = document.createElement("div");
    toggleLeft.className = "trace-toggle-left";

    const statusIcon = document.createElement("span");
    statusIcon.className = "trace-status-icon";
    statusIcon.innerHTML = `<span class="trace-spinner" aria-hidden="true"></span>`;

    const statusLabel = document.createElement("span");
    statusLabel.className = "trace-status-label";
    statusLabel.textContent = "Agent trace · Thinking…";

    toggleLeft.append(statusIcon, statusLabel);

    const toggleRight = document.createElement("div");
    toggleRight.className = "trace-toggle-right";

    const stepBadge = document.createElement("span");
    stepBadge.className = "trace-step-badge";
    stepBadge.textContent = `Step 0 / ${state.maxSteps}`;

    const chevron = document.createElement("span");
    chevron.className = "trace-chevron";
    chevron.setAttribute("aria-hidden", "true");
    chevron.innerHTML = `<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"></polyline></svg>`;

    toggleRight.append(stepBadge, chevron);
    traceToggle.append(toggleLeft, toggleRight);

    const traceBody = document.createElement("div");
    traceBody.className = "trace-body";

    traceToggle.addEventListener("click", () => {
      const expanded = traceToggle.getAttribute("aria-expanded") === "true";
      traceToggle.setAttribute("aria-expanded", String(!expanded));
      traceBody.hidden = expanded;
    });

    tracePanel.append(traceToggle, traceBody);

    // Answer Card
    const answerCard = document.createElement("div");
    answerCard.className = "assistant-answer-card";
    answerCard.hidden = true;

    const limitWarning = document.createElement("div");
    limitWarning.className = "limit-warning";
    limitWarning.hidden = true;

    const markdownEl = document.createElement("div");
    markdownEl.className = "markdown-body";

    const metaEl = document.createElement("div");
    metaEl.className = "assistant-meta";
    metaEl.hidden = true;

    answerCard.append(limitWarning, markdownEl, metaEl);

    wrapper.append(tracePanel, answerCard);
    dom.messages.appendChild(wrapper);
    scrollToBottom(true);

    let maxStepSeen = 0;
    let traceEventCount = 0;
    let finalized = false;

    const checkIconSvg = `<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="#2dd4bf" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"></polyline></svg>`;
    const errIconSvg = `<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="#f87171" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>`;
    const stopIconSvg = `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="#f59e0b" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"></rect></svg>`;

    function updateStep(step) {
      if (typeof step === "number" && step > maxStepSeen) {
        maxStepSeen = step;
      }
      if (!finalized) {
        stepBadge.textContent = `Step ${maxStepSeen} / ${state.maxSteps}`;
      }
    }

    function appendTraceItem(el) {
      traceEventCount += 1;
      traceBody.appendChild(el);
      scrollToBottom(false);
    }

    function formatAgentRoleBadge(agentName) {
      if (!agentName) return "";
      const raw = String(agentName).trim();
      if (!raw) return "";
      const lower = raw.toLowerCase();
      let roleClass = "role-default";
      if (lower.includes("plan")) roleClass = "role-planner";
      else if (lower.includes("research")) roleClass = "role-researcher";
      else if (lower.includes("write") || lower.includes("synth")) roleClass = "role-writer";
      const label = raw.charAt(0).toUpperCase() + raw.slice(1);
      return `<span class="agent-role-badge ${roleClass}">${escapeHtml(label)}</span>`;
    }

    function addThinking(step, message, agentName = null, retryMeta = null) {
      updateStep(step);
      if (retryMeta && retryMeta.retry) {
        statusLabel.textContent = agentName
          ? `Agent trace · ${agentName} processing (retry ${retryMeta.retry}/${retryMeta.maxRetries || 2})…`
          : `Agent trace · Processing (retry ${retryMeta.retry}/${retryMeta.maxRetries || 2})…`;
      } else {
        statusLabel.textContent = agentName
          ? `Agent trace · ${agentName} thinking…`
          : "Agent trace · Thinking…";
      }

      const item = document.createElement("div");
      item.className = "trace-item trace-thinking";
      item.innerHTML = `
        <div class="trace-item-header">
          <span class="trace-kind">Thinking</span>
          ${formatAgentRoleBadge(agentName)}
          <span class="trace-step-num">Step ${escapeHtml(step)}</span>
        </div>
        <div class="trace-thinking-text">${escapeHtml(message)}</div>
      `;
      appendTraceItem(item);
    }

    function addToolCall(step, payload) {
      updateStep(step);
      const toolName = payload.name || "tool";
      const agentName = payload.agent || null;
      statusLabel.textContent = `Agent trace · Calling ${toolName}…`;

      let formattedArgs = "{}";
      try {
        formattedArgs = JSON.stringify(payload.arguments ?? {}, null, 2);
      } catch {
        formattedArgs = String(payload.arguments ?? "");
      }

      const item = document.createElement("div");
      item.className = "trace-item trace-tool-call";
      item.innerHTML = `
        <div class="trace-item-header">
          <span class="trace-kind">Tool Call</span>
          ${formatAgentRoleBadge(agentName)}
          <span class="tool-name-badge">${escapeHtml(toolName)}</span>
          <span class="trace-step-num">Step ${escapeHtml(step)}</span>
        </div>
        <pre class="trace-code"><code>${escapeHtml(formattedArgs)}</code></pre>
      `;
      appendTraceItem(item);
    }

    function addToolResult(step, payload) {
      updateStep(step);
      const toolName = payload.name || "tool";
      const agentName = payload.agent || null;
      const isError = Boolean(payload.is_error);
      const durationMs =
        typeof payload.duration_ms === "number"
          ? `${payload.duration_ms.toFixed(1)} ms`
          : null;
      const previewText = String(payload.preview ?? payload.result ?? "").trim();
      const fullResult = String(payload.result ?? payload.preview ?? "").trim();

      statusLabel.textContent = isError
        ? `Agent trace · ${toolName} returned an error`
        : `Agent trace · Received result from ${toolName}`;

      const item = document.createElement("div");
      item.className = `trace-item trace-tool-result${isError ? " is-error" : ""}`;

      const header = document.createElement("div");
      header.className = "trace-item-header";
      header.innerHTML = `
        <span class="trace-kind">${isError ? "Tool Error" : "Tool Result"}</span>
        ${formatAgentRoleBadge(agentName)}
        <span class="tool-name-badge">${escapeHtml(toolName)}</span>
        ${durationMs ? `<span class="duration-badge">${escapeHtml(durationMs)}</span>` : ""}
        <span class="trace-step-num">Step ${escapeHtml(step)}</span>
      `;
      item.appendChild(header);

      if (previewText || fullResult) {
        const details = document.createElement("details");
        details.className = "result-details";

        const summary = document.createElement("summary");
        const previewSnippet =
          previewText.length > 110 ? `${previewText.slice(0, 110)}…` : previewText || "View output";
        summary.textContent = previewSnippet;

        const pre = document.createElement("pre");
        pre.className = "trace-code";
        const code = document.createElement("code");
        code.textContent = fullResult || previewText;
        pre.appendChild(code);

        details.append(summary, pre);
        item.appendChild(details);
      }

      appendTraceItem(item);
    }

    function addError(step, message, agentName = null) {
      updateStep(step);
      tracePanel.classList.add("has-error");
      statusLabel.textContent = "Agent trace · Error";

      const item = document.createElement("div");
      item.className = "trace-item trace-error";
      item.innerHTML = `
        <div class="trace-item-header">
          <span class="trace-kind">Error</span>
          ${formatAgentRoleBadge(agentName)}
          ${typeof step === "number" ? `<span class="trace-step-num">Step ${escapeHtml(step)}</span>` : ""}
        </div>
        <div class="trace-error-text">${escapeHtml(message)}</div>
      `;
      appendTraceItem(item);

      // Show a clear error banner in the answer slot too if no answer arrived yet
      if (answerCard.hidden) {
        const errDiv = document.createElement("div");
        errDiv.className = "assistant-error-banner";
        errDiv.textContent = message;
        markdownEl.innerHTML = "";
        markdownEl.appendChild(errDiv);
        answerCard.hidden = false;
      }
    }

    function setFinalAnswer(payload) {
      const content = String(payload.content ?? "");
      const model = payload.model || state.selectedModel || "";
      const stepsUsed =
        typeof payload.steps_used === "number" ? payload.steps_used : maxStepSeen;
      const limitReached = Boolean(payload.limit_reached);

      maxStepSeen = Math.max(maxStepSeen, stepsUsed);
      finalized = true;

      tracePanel.classList.remove("is-streaming");
      tracePanel.classList.add("is-complete");
      statusIcon.innerHTML = checkIconSvg;
      statusLabel.textContent = "Agent trace";
      stepBadge.textContent = `Completed in ${formatStepPlural(stepsUsed)}`;

      if (limitReached) {
        limitWarning.textContent =
          "Maximum reasoning steps reached before the agent finished naturally. Below is the best answer gathered so far.";
        limitWarning.hidden = false;
      }

      renderSafeMarkdownInto(markdownEl, content);

      metaEl.innerHTML = "";
      if (model) {
        const modelPill = document.createElement("span");
        modelPill.className = "meta-pill";
        modelPill.textContent = model;
        metaEl.appendChild(modelPill);
      }
      const stepsInfo = document.createElement("span");
      stepsInfo.textContent = formatStepPlural(stepsUsed);
      metaEl.appendChild(stepsInfo);

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "copy-btn";
      copyBtn.textContent = "Copy";
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(content);
          copyBtn.textContent = "Copied";
          setTimeout(() => {
            copyBtn.textContent = "Copy";
          }, 1500);
        } catch {
          copyBtn.textContent = "Copy failed";
          setTimeout(() => {
            copyBtn.textContent = "Copy";
          }, 1500);
        }
      });
      metaEl.appendChild(copyBtn);
      metaEl.hidden = false;

      answerCard.hidden = false;
      scrollToBottom(false);
    }

    function finalize({ stopped = false, errored = false } = {}) {
      if (finalized) return;
      finalized = true;
      tracePanel.classList.remove("is-streaming");

      if (stopped) {
        statusIcon.innerHTML = stopIconSvg;
        statusLabel.textContent = "Agent trace · Stopped";
        stepBadge.textContent = `Stopped at step ${maxStepSeen}`;
      } else if (errored || tracePanel.classList.contains("has-error")) {
        tracePanel.classList.add("has-error");
        statusIcon.innerHTML = errIconSvg;
        statusLabel.textContent = "Agent trace · Failed";
        stepBadge.textContent = `Failed at step ${maxStepSeen}`;
      } else {
        tracePanel.classList.add("is-complete");
        statusIcon.innerHTML = checkIconSvg;
        statusLabel.textContent = "Agent trace";
        stepBadge.textContent = `Completed in ${formatStepPlural(maxStepSeen)}`;
      }

      if (traceEventCount === 0 && !stopped) {
        const emptyNote = document.createElement("div");
        emptyNote.className = "trace-item trace-thinking";
        emptyNote.innerHTML = `<div class="trace-thinking-text">No intermediate trace events reported.</div>`;
        traceBody.appendChild(emptyNote);
      }
    }

    return {
      addThinking,
      addToolCall,
      addToolResult,
      addError,
      setFinalAnswer,
      finalize,
    };
  }

  // ---------- SSE Stream Parsing ----------

  async function consumeSseStream(response, onEvent) {
    if (!response.body) {
      throw new Error("Streaming response body is unavailable.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    function dispatchBlock(block) {
      if (!block.trim()) return;
      let eventType = "message";
      const dataLines = [];

      for (const rawLine of block.split("\n")) {
        const line = rawLine.trimEnd();
        if (!line || line.startsWith(":")) continue;

        if (line.startsWith("event:")) {
          eventType = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }

      if (dataLines.length === 0) return;
      const rawData = dataLines.join("\n");
      let parsed = null;
      try {
        parsed = JSON.parse(rawData);
      } catch {
        parsed = { type: eventType, step: 0, data: { message: rawData } };
      }

      onEvent(eventType, parsed);
    }

    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        break;
      }
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

      let sepIndex;
      while ((sepIndex = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, sepIndex);
        buffer = buffer.slice(sepIndex + 2);
        dispatchBlock(block);
      }
    }

    if (buffer.trim()) {
      dispatchBlock(buffer);
    }
  }

  // ---------- Chat Submission ----------

  async function sendMessage(rawText) {
    const message = String(rawText ?? "").trim();
    if (!message || state.isStreaming) return;

    dom.messageInput.value = "";
    autoResizeTextarea();

    appendUserMessage(message);
    const turn = createAssistantTurn();

    const controller = new AbortController();
    state.abortController = controller;
    setStreamingUi(true);

    let sawError = false;
    let wasStopped = false;

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify({
          message,
          session_id: state.sessionId,
          model: state.selectedModel || null,
          engine: state.selectedEngine || null,
        }),
        signal: controller.signal,
      });

      if (!response.ok) {
        let errDetail = `HTTP ${response.status} ${response.statusText}`;
        try {
          const text = await response.text();
          if (text) {
            try {
              const json = JSON.parse(text);
              errDetail = json.detail || json.error || json.message || text;
            } catch {
              errDetail = text;
            }
          }
        } catch {
          // keep default HTTP status message
        }
        sawError = true;
        turn.addError(0, errDetail);
        return;
      }

      await consumeSseStream(response, (sseEvent, envelope) => {
        const eventType = (envelope && envelope.type) || sseEvent;
        const step = envelope && typeof envelope.step === "number" ? envelope.step : 0;
        const payload = (envelope && envelope.data) || {};

        switch (eventType) {
          case "thinking":
            turn.addThinking(
              step,
              payload.message || "Thinking…",
              payload.agent || null,
              payload.retry
                ? { retry: payload.retry, maxRetries: payload.max_retries }
                : null
            );
            break;
          case "tool_call":
            turn.addToolCall(step, payload);
            break;
          case "tool_result":
            turn.addToolResult(step, payload);
            break;
          case "final_answer":
            turn.setFinalAnswer(payload);
            break;
          case "error":
            sawError = true;
            turn.addError(step, payload.message || "An unexpected error occurred.", payload.agent || null);
            break;
          case "done":
            turn.finalize({ stopped: false, errored: sawError });
            break;
          default:
            break;
        }
      });
    } catch (err) {
      if (err && err.name === "AbortError") {
        wasStopped = true;
      } else {
        sawError = true;
        turn.addError(0, `Connection error: ${err && err.message ? err.message : String(err)}`);
      }
    } finally {
      turn.finalize({ stopped: wasStopped, errored: sawError });
      state.abortController = null;
      setStreamingUi(false);
      dom.messageInput.focus();
    }
  }

  function stopStreaming() {
    if (state.abortController) {
      state.abortController.abort();
    }
  }

  async function resetSession() {
    if (state.isStreaming) {
      stopStreaming();
    }
    dom.newChatBtn.disabled = true;

    try {
      await fetch(`/api/sessions/${encodeURIComponent(state.sessionId)}/reset`, {
        method: "POST",
      });
    } catch {
      // Even if backend reset fails (e.g. offline), clear UI and issue a fresh session.
    } finally {
      dom.messages.innerHTML = "";
      showWelcomeScreen();
      dom.messageInput.value = "";
      autoResizeTextarea();
      dom.newChatBtn.disabled = false;
      dom.messageInput.focus();
    }
  }

  // ---------- Workspace Drawer ----------

  function setActiveSessionId(nextId) {
    state.sessionId = nextId;
    try {
      window.sessionStorage.setItem(SESSION_STORAGE_KEY, nextId);
    } catch {
      // Ignore storage errors in private browsing.
    }
    updateSessionIndicator();
  }

  function showFeedback(el, message, isError = false) {
    if (!el) return;
    if (!message) {
      el.hidden = true;
      el.textContent = "";
      el.className = "drawer-feedback";
      return;
    }
    el.textContent = message;
    el.className = `drawer-feedback ${isError ? "is-error" : "is-ok"}`;
    el.hidden = false;
  }

  function formatTimestamp(ts) {
    if (!ts) return "";
    const date = typeof ts === "number" ? new Date(ts < 1e12 ? ts * 1000 : ts) : new Date(ts);
    if (Number.isNaN(date.getTime())) return String(ts);
    return date.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function openWorkspaceDrawer(tabName) {
    state.workspaceOpen = true;
    dom.workspaceBackdrop.hidden = false;
    dom.workspaceDrawer.hidden = false;
    dom.workspaceDrawer.setAttribute("aria-hidden", "false");
    dom.workspaceToggleBtn.setAttribute("aria-expanded", "true");
    switchWorkspaceTab(tabName || state.activeTab);
  }

  function closeWorkspaceDrawer() {
    state.workspaceOpen = false;
    dom.workspaceBackdrop.hidden = true;
    dom.workspaceDrawer.hidden = true;
    dom.workspaceDrawer.setAttribute("aria-hidden", "true");
    dom.workspaceToggleBtn.setAttribute("aria-expanded", "false");
  }

  function switchWorkspaceTab(tabName) {
    state.activeTab = tabName;
    dom.drawerTabs.forEach((btn) => {
      const active = btn.getAttribute("data-tab") === tabName;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    dom.drawerPanels.forEach((panel) => {
      panel.hidden = panel.getAttribute("data-panel") !== tabName;
    });

    if (tabName === "sessions") loadSessions();
    else if (tabName === "notes") loadNotes(dom.notesSearchInput.value.trim());
    else if (tabName === "knowledge") loadRagSources();
    else if (tabName === "traces") loadTraces();
  }

  function renderHistoryMessages(messages) {
    dom.messages.innerHTML = "";
    const list = Array.isArray(messages) ? messages : [];
    const visible = list.filter((m) => m && (m.role === "user" || m.role === "assistant") && m.content);
    if (visible.length === 0) {
      showWelcomeScreen();
      return;
    }
    hideWelcomeScreen();
    visible.forEach((msg) => {
      if (msg.role === "user") {
        appendUserMessage(String(msg.content));
      } else {
        const wrapper = document.createElement("article");
        wrapper.className = "message message-assistant";
        const card = document.createElement("div");
        card.className = "assistant-answer-card";
        const md = document.createElement("div");
        md.className = "markdown-body";
        renderSafeMarkdownInto(md, String(msg.content));
        card.appendChild(md);
        wrapper.appendChild(card);
        dom.messages.appendChild(wrapper);
      }
    });
    scrollToBottom(true);
  }

  // Tab 1: Sessions
  async function loadSessions() {
    dom.sessionsList.innerHTML = `<div class="drawer-empty">Loading sessions…</div>`;
    try {
      const res = await fetch("/api/sessions", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const sessions = Array.isArray(data.sessions) ? data.sessions : [];

      if (sessions.length === 0) {
        dom.sessionsList.innerHTML = `<div class="drawer-empty">No saved sessions yet.</div>`;
        return;
      }

      dom.sessionsList.innerHTML = "";
      sessions.forEach((sess) => {
        const id = sess.session_id || sess.id;
        if (!id) return;
        const card = document.createElement("div");
        card.className = `drawer-card${id === state.sessionId ? " is-active" : ""}`;

        const count = sess.message_count ?? sess.count ?? 0;
        const updated = formatTimestamp(sess.updated_at || sess.last_message_at || sess.created_at);
        const preview = sess.preview || sess.last_message || "";

        const row = document.createElement("div");
        row.className = "drawer-card-row";
        const title = document.createElement("span");
        title.className = "drawer-card-title";
        title.textContent = id.length > 22 ? `${id.slice(0, 12)}…${id.slice(-6)}` : id;
        title.title = id;

        const actions = document.createElement("div");
        actions.className = "drawer-card-actions";

        const loadBtn = document.createElement("button");
        loadBtn.type = "button";
        loadBtn.className = "btn btn-secondary btn-xs";
        loadBtn.textContent = id === state.sessionId ? "Active" : "Load";
        loadBtn.addEventListener("click", () => switchToSession(id));

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn-danger-ghost";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", () => deleteSession(id));

        actions.append(loadBtn, delBtn);
        row.append(title, actions);
        card.appendChild(row);

        const meta = document.createElement("div");
        meta.className = "drawer-card-meta";
        meta.textContent = `${count} msg${count === 1 ? "" : "s"}${updated ? ` · ${updated}` : ""}`;
        card.appendChild(meta);

        if (preview) {
          const body = document.createElement("div");
          body.className = "drawer-card-body";
          body.textContent = String(preview).slice(0, 120);
          card.appendChild(body);
        }

        dom.sessionsList.appendChild(card);
      });
    } catch (err) {
      dom.sessionsList.innerHTML = `<div class="drawer-empty">Failed to load sessions: ${escapeHtml(err.message || err)}</div>`;
    }
  }

  async function switchToSession(sessionId) {
    if (state.isStreaming) stopStreaming();
    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/messages`, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setActiveSessionId(sessionId);
      renderHistoryMessages(data.messages || []);
      loadSessions();
    } catch (err) {
      dom.sessionsList.insertAdjacentHTML(
        "afterbegin",
        `<div class="drawer-feedback is-error">Could not load session: ${escapeHtml(err.message || err)}</div>`
      );
    }
  }

  async function deleteSession(sessionId) {
    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      if (sessionId === state.sessionId) {
        setActiveSessionId(generateSessionId());
        dom.messages.innerHTML = "";
        showWelcomeScreen();
      }
      loadSessions();
    } catch (err) {
      dom.sessionsList.insertAdjacentHTML(
        "afterbegin",
        `<div class="drawer-feedback is-error">Could not delete session: ${escapeHtml(err.message || err)}</div>`
      );
    }
  }

  // Tab 2: Notes
  async function loadNotes(query = "") {
    dom.notesList.innerHTML = `<div class="drawer-empty">Loading notes…</div>`;
    try {
      const url = query ? `/api/notes?q=${encodeURIComponent(query)}` : "/api/notes";
      const res = await fetch(url, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const notes = Array.isArray(data.notes) ? data.notes : [];

      if (notes.length === 0) {
        dom.notesList.innerHTML = `<div class="drawer-empty">${query ? "No matching notes." : "No notes saved yet."}</div>`;
        return;
      }

      dom.notesList.innerHTML = "";
      notes.forEach((note) => {
        const noteId = note.id ?? note.note_id;
        const card = document.createElement("div");
        card.className = "drawer-card";

        const row = document.createElement("div");
        row.className = "drawer-card-row";
        const title = document.createElement("span");
        title.className = "drawer-card-title";
        title.textContent = note.title || "Untitled note";

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn-danger-ghost";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", () => deleteNote(noteId));

        row.append(title, delBtn);
        card.appendChild(row);

        if (note.content) {
          const body = document.createElement("div");
          body.className = "drawer-card-body";
          body.textContent = note.content;
          card.appendChild(body);
        }

        const tags = Array.isArray(note.tags)
          ? note.tags
          : typeof note.tags === "string" && note.tags.trim()
            ? note.tags.split(",").map((t) => t.trim()).filter(Boolean)
            : [];
        if (tags.length > 0) {
          const tagRow = document.createElement("div");
          tagRow.className = "tag-row";
          tags.forEach((tag) => {
            const pill = document.createElement("span");
            pill.className = "tag-pill";
            pill.textContent = tag;
            tagRow.appendChild(pill);
          });
          card.appendChild(tagRow);
        }

        const ts = formatTimestamp(note.updated_at || note.created_at);
        if (ts) {
          const meta = document.createElement("div");
          meta.className = "drawer-card-meta";
          meta.textContent = ts;
          card.appendChild(meta);
        }

        dom.notesList.appendChild(card);
      });
    } catch (err) {
      dom.notesList.innerHTML = `<div class="drawer-empty">Failed to load notes: ${escapeHtml(err.message || err)}</div>`;
    }
  }

  async function handleCreateNote(event) {
    event.preventDefault();
    const title = dom.noteTitleInput.value.trim();
    const content = dom.noteContentInput.value.trim();
    const rawTags = dom.noteTagsInput.value.trim();
    const tags = rawTags
      ? rawTags.split(",").map((t) => t.trim()).filter(Boolean)
      : [];

    if (!title || !content) {
      showFeedback(dom.notesFeedback, "Please enter both a title and content.", true);
      return;
    }

    try {
      const res = await fetch("/api/notes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title, content, tags }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      dom.noteCreateForm.reset();
      showFeedback(dom.notesFeedback, "Note saved.", false);
      loadNotes(dom.notesSearchInput.value.trim());
    } catch (err) {
      showFeedback(dom.notesFeedback, `Failed to save note: ${err.message || err}`, true);
    }
  }

  async function deleteNote(noteId) {
    if (noteId === undefined || noteId === null) return;
    try {
      const res = await fetch(`/api/notes/${encodeURIComponent(noteId)}`, { method: "DELETE" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      showFeedback(dom.notesFeedback, "Note deleted.", false);
      loadNotes(dom.notesSearchInput.value.trim());
    } catch (err) {
      showFeedback(dom.notesFeedback, `Failed to delete note: ${err.message || err}`, true);
    }
  }

  // Tab 3: Knowledge (RAG)
  async function loadRagSources() {
    dom.ragSourcesList.innerHTML = `<div class="drawer-empty">Loading knowledge sources…</div>`;
    try {
      const res = await fetch("/api/rag/sources", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const sources = Array.isArray(data.sources) ? data.sources : [];
      const stats = data.stats || {};

      if (typeof stats.total_chunks === "number" || typeof stats.total_sources === "number") {
        const sCount = stats.total_sources ?? sources.length;
        const cCount = stats.total_chunks ?? 0;
        dom.ragStats.textContent = `${sCount} source${sCount === 1 ? "" : "s"} · ${cCount} chunk${cCount === 1 ? "" : "s"}`;
        dom.ragStats.hidden = false;
      } else {
        dom.ragStats.hidden = true;
      }

      if (sources.length === 0) {
        dom.ragSourcesList.innerHTML = `<div class="drawer-empty">No documents indexed yet.</div>`;
        return;
      }

      dom.ragSourcesList.innerHTML = "";
      sources.forEach((src) => {
        const name = typeof src === "string" ? src : src.source || src.name || "unknown";
        const chunks = typeof src === "object" && src ? (src.chunk_count ?? src.chunks ?? null) : null;

        const card = document.createElement("div");
        card.className = "drawer-card";
        const row = document.createElement("div");
        row.className = "drawer-card-row";

        const title = document.createElement("span");
        title.className = "drawer-card-title";
        title.textContent = name;

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn-danger-ghost";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", () => deleteRagSource(name));

        row.append(title, delBtn);
        card.appendChild(row);

        if (chunks !== null) {
          const meta = document.createElement("div");
          meta.className = "drawer-card-meta";
          meta.textContent = `${chunks} chunk${chunks === 1 ? "" : "s"}`;
          card.appendChild(meta);
        }

        dom.ragSourcesList.appendChild(card);
      });
    } catch (err) {
      dom.ragStats.hidden = true;
      dom.ragSourcesList.innerHTML = `<div class="drawer-empty">Failed to load sources: ${escapeHtml(err.message || err)}</div>`;
    }
  }

  async function uploadRagFile(file) {
    if (!file) return;
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    if (!["pdf", "md", "txt"].includes(ext)) {
      showFeedback(dom.ragFeedback, `Unsupported file type ".${ext}". Use .pdf, .md, or .txt.`, true);
      return;
    }

    showFeedback(dom.ragFeedback, `Indexing "${file.name}"…`, false);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/api/rag/upload", {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      const chunks = data.chunks_indexed ?? data.chunk_count ?? data.chunks ?? "";
      showFeedback(
        dom.ragFeedback,
        `Indexed "${file.name}"${chunks !== "" ? ` (${chunks} chunks)` : ""}.`,
        false
      );
      loadRagSources();
    } catch (err) {
      showFeedback(dom.ragFeedback, `Upload failed: ${err.message || err}`, true);
    } finally {
      dom.ragFileInput.value = "";
    }
  }

  async function deleteRagSource(sourceName) {
    try {
      const res = await fetch(`/api/rag/sources/${encodeURIComponent(sourceName)}`, { method: "DELETE" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      showFeedback(dom.ragFeedback, `Removed "${sourceName}".`, false);
      loadRagSources();
    } catch (err) {
      showFeedback(dom.ragFeedback, `Delete failed: ${err.message || err}`, true);
    }
  }

  // Tab 4: Traces
  async function loadTraces() {
    dom.tracesList.innerHTML = `<div class="drawer-empty">Loading traces…</div>`;
    try {
      const res = await fetch("/api/traces?limit=50", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const traces = Array.isArray(data.traces) ? data.traces : [];
      const stats = data.stats || {};

      dom.kpiTotalRuns.textContent = String(stats.total_runs ?? traces.length);
      const avgLat = stats.avg_latency_ms ?? stats.avg_duration_ms ?? 0;
      dom.kpiAvgLatency.textContent = `${Math.round(Number(avgLat) || 0)} ms`;
      dom.kpiTotalTokens.textContent = String(stats.total_tokens ?? 0);
      dom.kpiErrorCount.textContent = String(stats.error_count ?? stats.errors ?? 0);

      if (traces.length === 0) {
        dom.tracesList.innerHTML = `<div class="drawer-empty">No traces recorded yet.</div>`;
        return;
      }

      dom.tracesList.innerHTML = "";
      traces.forEach((trace) => {
        const traceId = trace.trace_id || trace.id;
        const status = trace.status
          ? String(trace.status).toLowerCase()
          : trace.error
            ? "error"
            : "completed";
        const statusClass =
          status.includes("err") || status.includes("fail")
            ? "is-error"
            : status.includes("run")
              ? "is-running"
              : "is-completed";
        const engine = trace.engine || "scratch";
        const latency = trace.duration_ms ?? trace.latency_ms ?? null;
        const tokens = trace.total_tokens ?? null;
        const query = trace.user_message || trace.prompt || trace.input || traceId;

        const card = document.createElement("div");
        card.className = "drawer-card trace-row-card";
        card.setAttribute("role", "button");
        card.setAttribute("tabindex", "0");

        const row = document.createElement("div");
        row.className = "drawer-card-row";
        const title = document.createElement("span");
        title.className = "drawer-card-title";
        title.textContent = String(query).slice(0, 72) || traceId;

        const badge = document.createElement("span");
        badge.className = `trace-row-status ${statusClass}`;
        badge.textContent = status;
        row.append(title, badge);
        card.appendChild(row);

        const metaParts = [engine];
        if (latency !== null && latency !== undefined) metaParts.push(`${Math.round(Number(latency))} ms`);
        if (tokens !== null && tokens !== undefined) metaParts.push(`${tokens} tok`);
        const ts = formatTimestamp(trace.started_at || trace.created_at);
        if (ts) metaParts.push(ts);

        const meta = document.createElement("div");
        meta.className = "drawer-card-meta";
        meta.textContent = metaParts.join(" · ");
        card.appendChild(meta);

        const timeline = document.createElement("div");
        timeline.className = "trace-events-timeline";
        timeline.hidden = true;
        card.appendChild(timeline);

        let loaded = false;
        async function toggleDetails() {
          if (!timeline.hidden) {
            timeline.hidden = true;
            return;
          }
          timeline.hidden = false;
          if (loaded || !traceId) return;
          timeline.innerHTML = `<div class="drawer-card-meta">Loading events…</div>`;
          try {
            const detailRes = await fetch(`/api/traces/${encodeURIComponent(traceId)}`, { cache: "no-store" });
            if (!detailRes.ok) throw new Error(`HTTP ${detailRes.status}`);
            const detail = await detailRes.json();
            const events = Array.isArray(detail.events) ? detail.events : [];
            loaded = true;
            if (events.length === 0) {
              timeline.innerHTML = `<div class="drawer-card-meta">No events recorded.</div>`;
              return;
            }
            timeline.innerHTML = "";
            events.forEach((evt) => {
              const entry = document.createElement("div");
              entry.className = "trace-event-entry";
              const head = document.createElement("div");
              head.className = "trace-event-head";
              const evtType = evt.event_type || evt.type || "event";
              const stepNum = evt.step ?? 0;
              const payload = evt.data || evt.payload || {};
              const agentName = typeof payload === "object" && payload ? payload.agent : null;

              head.innerHTML = `<span class="trace-event-type">${escapeHtml(evtType)}</span><span class="drawer-card-meta">step ${escapeHtml(stepNum)}</span>${agentName ? `<span class="agent-role-badge">${escapeHtml(agentName)}</span>` : ""}`;
              entry.appendChild(head);

              const pre = document.createElement("pre");
              pre.className = "trace-event-payload";
              pre.textContent =
                typeof payload === "string" ? payload : JSON.stringify(payload, null, 2);
              entry.appendChild(pre);
              timeline.appendChild(entry);
            });
          } catch (err) {
            timeline.innerHTML = `<div class="drawer-feedback is-error">Failed to load events: ${escapeHtml(err.message || err)}</div>`;
          }
        }

        card.addEventListener("click", toggleDetails);
        card.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            toggleDetails();
          }
        });

        dom.tracesList.appendChild(card);
      });
    } catch (err) {
      dom.tracesList.innerHTML = `<div class="drawer-empty">Failed to load traces: ${escapeHtml(err.message || err)}</div>`;
    }
  }

  // ---------- Event Wiring ----------

  function bindEvents() {
    dom.chatForm.addEventListener("submit", (event) => {
      event.preventDefault();
      if (state.isStreaming) return;
      sendMessage(dom.messageInput.value);
    });

    dom.messageInput.addEventListener("input", autoResizeTextarea);

    dom.messageInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        if (!state.isStreaming) {
          sendMessage(dom.messageInput.value);
        }
      }
    });

    dom.stopBtn.addEventListener("click", stopStreaming);
    dom.newChatBtn.addEventListener("click", resetSession);

    if (dom.engineSelect) {
      dom.engineSelect.addEventListener("change", () => {
        state.selectedEngine = dom.engineSelect.value;
      });
    }

    dom.modelSelect.addEventListener("change", () => {
      state.selectedModel = dom.modelSelect.value;
    });

    dom.statusBadge.addEventListener("click", () => checkBackendStatus(true));
    dom.retryConnectionBtn.addEventListener("click", () => checkBackendStatus(true));
    dom.dismissBannerBtn.addEventListener("click", () => {
      state.bannerDismissed = true;
      dom.offlineBanner.hidden = true;
    });

    dom.starterPrompts.addEventListener("click", (event) => {
      const card = event.target.closest("[data-prompt]");
      if (!card || state.isStreaming) return;
      const prompt = card.getAttribute("data-prompt");
      if (prompt) {
        sendMessage(prompt);
      }
    });

    // Workspace drawer events
    dom.workspaceToggleBtn.addEventListener("click", () => {
      if (state.workspaceOpen) closeWorkspaceDrawer();
      else openWorkspaceDrawer(state.activeTab);
    });
    dom.workspaceCloseBtn.addEventListener("click", closeWorkspaceDrawer);
    dom.workspaceBackdrop.addEventListener("click", closeWorkspaceDrawer);

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && state.workspaceOpen) {
        closeWorkspaceDrawer();
      }
    });

    dom.drawerTabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.getAttribute("data-tab");
        if (tab) switchWorkspaceTab(tab);
      });
    });

    // Sessions tab
    dom.refreshSessionsBtn.addEventListener("click", loadSessions);

    // Notes tab
    dom.refreshNotesBtn.addEventListener("click", () => loadNotes(dom.notesSearchInput.value.trim()));
    dom.noteCreateForm.addEventListener("submit", handleCreateNote);
    dom.notesSearchInput.addEventListener("input", () => {
      if (state.notesSearchTimer) clearTimeout(state.notesSearchTimer);
      state.notesSearchTimer = setTimeout(() => {
        loadNotes(dom.notesSearchInput.value.trim());
      }, 220);
    });

    // Knowledge (RAG) tab
    dom.refreshRagBtn.addEventListener("click", loadRagSources);
    dom.ragDropzone.addEventListener("click", () => dom.ragFileInput.click());
    dom.ragDropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        dom.ragFileInput.click();
      }
    });
    dom.ragFileInput.addEventListener("change", () => {
      const file = dom.ragFileInput.files && dom.ragFileInput.files[0];
      if (file) uploadRagFile(file);
    });
    ["dragenter", "dragover"].forEach((evtName) => {
      dom.ragDropzone.addEventListener(evtName, (e) => {
        e.preventDefault();
        dom.ragDropzone.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((evtName) => {
      dom.ragDropzone.addEventListener(evtName, (e) => {
        e.preventDefault();
        dom.ragDropzone.classList.remove("is-dragover");
      });
    });
    dom.ragDropzone.addEventListener("drop", (e) => {
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) uploadRagFile(file);
    });

    // Traces tab
    dom.refreshTracesBtn.addEventListener("click", loadTraces);
  }

  // ---------- Init ----------

  function init() {
    updateSessionIndicator();
    bindEvents();
    autoResizeTextarea();
    loadEngines();
    checkBackendStatus(false);
    dom.messageInput.focus();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
