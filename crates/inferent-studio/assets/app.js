(() => {
  "use strict";

  const NOTIF_STORAGE_KEY = "inferent_notifications_v1";
  const MAX_STORED_NOTIFS = 50;
  const MAX_VISIBLE_TOASTS = 3;

  const state = {
    conversations: [],
    activeConvId: null,
    activeMessages: [],
    models: [],
    inventory: null,
    catalog: [],
    jobs: [],
    activeModelId: null,
    systemInfo: null,
    streaming: false,
    activeJobId: null,
    bannerJobId: null,
    bannerHideTimer: null,
    jobsEventSource: null,
    jobsReconnectTimer: null,
    jobsPollTimer: null,
    lastJobStatuses: new Map(),
    lastAndroidNotifyTs: new Map(),
    rasterCols: [],
    editingIndex: null,
    notifications: [],
    notifFilter: "all",
    notifPanelOpen: false,
    activeHubTab: "all",
  };

  const $ = (id) => document.getElementById(id);

  // ---- Vendored Google Material Icons Round helper (zero CDN / zero inline SVG buttons) ----
  function mi(name, sizeCls = "mi-sm") {
    const alias = {
      success: "check_circle",
      trash: "delete",
      shield: "verified_user",
      copy: "content_copy",
      play: "play_arrow",
    };
    const key = alias[name] || name || "info";
    return `<span class="mi ${sizeCls} mi-${escapeHtml(key)}" aria-hidden="true"></span>`;
  }

  function sanitizeDisplayText(raw) {
    // Strip C0 control characters (except \t, \n, \r) that synthetic micro-models may emit.
    return String(raw ?? "").replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g, "");
  }

  function formatTransferMessage(raw) {
    const text = String(raw ?? "");
    // Compact 64-character SHA-256 hex strings into readable 8…4 digests so cards never break into 5-line hex walls.
    return text.replace(/\b([0-9a-f]{8})[0-9a-f]{52}([0-9a-f]{4})\b/gi, "$1…$2");
  }

  function fmtBytes(n) {
    if (n == null || Number.isNaN(Number(n))) return "--";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let v = Number(n);
    let u = 0;
    while (v >= 1024 && u < units.length - 1) {
      v /= 1024;
      u += 1;
    }
    return `${v.toFixed(u === 0 ? 0 : 1)} ${units[u]}`;
  }

  function fmtRate(bps) {
    if (bps == null || !Number.isFinite(bps) || bps <= 0) return "--";
    return `${fmtBytes(bps)}/s`;
  }

  function fmtEta(sec) {
    if (sec == null || !Number.isFinite(sec) || sec < 0) return "--";
    const s = Math.round(sec);
    if (s < 1) return "< 1s";
    if (s < 60) return `${s}s`;
    const m = Math.floor(s / 60);
    const rem = s % 60;
    if (m < 60) return `${m}m ${rem}s`;
    const h = Math.floor(m / 60);
    return `${h}h ${m % 60}m`;
  }

  function fmtRelativeTime(tsMs) {
    const diffS = Math.max(0, Math.floor((Date.now() - (tsMs || Date.now())) / 1000));
    if (diffS < 15) return "Just now";
    if (diffS < 60) return `${diffS}s ago`;
    const m = Math.floor(diffS / 60);
    if (m < 60) return `${m}m ago`;
    const h = Math.floor(m / 60);
    if (h < 24) return `${h}h ago`;
    return `${Math.floor(h / 24)}d ago`;
  }

  function escapeHtml(raw) {
    return String(raw ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeUrl(href) {
    const trimmed = String(href || "").trim();
    if (/^https?:\/\//i.test(trimmed)) return escapeHtml(trimmed);
    return "#";
  }

  // ---- Native Googlebook OS (Android) Notification Bridge ----
  function bridgeAndroidProgress(snap) {
    if (!window.InferentAndroid || typeof window.InferentAndroid.notifyProgress !== "function") return;
    const now = Date.now();
    const last = state.lastAndroidNotifyTs.get(snap.id) || 0;
    if (now - last < 250 && snap.progress < 0.99) return;
    state.lastAndroidNotifyTs.set(snap.id, now);
    const pct = Math.max(0, Math.min(100, Math.round((snap.progress || 0) * 100)));
    const title = snap.source_model_id || snap.result_model_id || "Model transfer";
    const rate = snap.speed_bps ? ` (${fmtRate(snap.speed_bps)})` : "";
    const detail = `${stageDisplayLabel(snap.stage)}${rate}`;
    try {
      window.InferentAndroid.notifyProgress(snap.id, title, detail, pct, snap.stage === "verifying");
    } catch (_) {}
  }

  function bridgeAndroidComplete(snap) {
    if (!window.InferentAndroid || typeof window.InferentAndroid.notifyComplete !== "function") return;
    state.lastAndroidNotifyTs.delete(snap.id);
    const isErr = snap.status === "failed";
    const title = snap.status === "completed"
      ? `Installed ${snap.result_model_id || snap.source_model_id || "model"}`
      : snap.status === "cancelled"
        ? "Transfer cancelled"
        : `Transfer failed: ${snap.source_model_id || "model"}`;
    const detail = snap.error || snap.message || "";
    try {
      window.InferentAndroid.notifyComplete(snap.id, title, detail, isErr);
    } catch (_) {}
  }

  function bridgeAndroidDismiss(jobId) {
    if (!window.InferentAndroid || typeof window.InferentAndroid.dismissNotification !== "function") return;
    state.lastAndroidNotifyTs.delete(jobId);
    try {
      window.InferentAndroid.dismissNotification(jobId);
    } catch (_) {}
  }

  // ---- Proper Notification Center + Bounded Live Alert Stack ----
  const liveToastTimers = new WeakMap();

  function loadStoredNotifications() {
    try {
      const raw = localStorage.getItem(NOTIF_STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      if (Array.isArray(parsed)) {
        state.notifications = parsed.slice(0, MAX_STORED_NOTIFS);
      }
    } catch (_) {
      state.notifications = [];
    }
  }

  function saveStoredNotifications() {
    try {
      const serializable = state.notifications.slice(0, MAX_STORED_NOTIFS).map((n) => ({
        id: n.id,
        severity: n.severity,
        title: n.title,
        detail: n.detail,
        ts: n.ts,
        read: !!n.read,
        actionLabel: n.actionLabel || null,
        actionType: n.actionType || null,
        actionTarget: n.actionTarget || null,
      }));
      localStorage.setItem(NOTIF_STORAGE_KEY, JSON.stringify(serializable));
    } catch (_) {}
  }

  function executeNotificationAction(actionType, actionTarget) {
    if (actionType === "open-transfers") {
      setNotifPanelOpen(false);
      openHubModal("transfers");
    } else if (actionType === "open-hub") {
      setNotifPanelOpen(false);
      openHubModal(actionTarget || "all");
    } else if (actionType === "retry-job" && actionTarget) {
      setNotifPanelOpen(false);
      retryJob(actionTarget);
    } else if (actionType === "load-model" && actionTarget) {
      setNotifPanelOpen(false);
      loadModel(actionTarget);
    } else if (actionType === "upgrade-model" && actionTarget) {
      setNotifPanelOpen(false);
      upgradeModelTo5Plane(actionTarget);
    }
  }

  function updateNotificationBadge() {
    const badge = $("notif-count");
    if (!badge) return;
    const unread = state.notifications.filter((n) => !n.read);
    const hasErr = unread.some((n) => n.severity === "error");
    if (unread.length === 0) {
      badge.classList.add("hidden");
      badge.classList.remove("has-error");
      badge.textContent = "0";
    } else {
      badge.classList.remove("hidden");
      badge.classList.toggle("has-error", hasErr);
      badge.textContent = unread.length > 99 ? "99+" : String(unread.length);
    }
  }

  function renderNotificationCenter() {
    updateNotificationBadge();
    const list = $("notif-list");
    if (!list) return;

    const filtered = state.notifications.filter((n) => {
      if (state.notifFilter === "unread") return !n.read;
      if (state.notifFilter === "error") return n.severity === "error" || n.severity === "warning";
      return true;
    });

    if (filtered.length === 0) {
      const msg = state.notifFilter === "unread"
        ? "All caught up. No unread notifications."
        : state.notifFilter === "error"
          ? "No warnings or errors recorded."
          : "No notifications yet. Downloads, integrity checks, and runtime events appear here.";
      list.innerHTML = `<div class="notif-empty">${escapeHtml(msg)}</div>`;
      return;
    }

    list.innerHTML = "";
    for (const n of filtered) {
      const item = document.createElement("div");
      item.className = `notif-item${n.read ? "" : " unread"}`;
      const actionBtnHtml = n.actionLabel && n.actionType
        ? `<div class="notif-item-footer"><button type="button" class="btn btn-secondary btn-sm" data-nact="run">${escapeHtml(n.actionLabel)}</button></div>`
        : "";
      item.innerHTML = `
        <span class="notif-sev-icon notif-sev-${escapeHtml(n.severity)}">${mi(n.severity)}</span>
        <div class="notif-item-body">
          <div class="notif-item-top">
            <span class="notif-item-title">${escapeHtml(n.title)}</span>
            <span class="notif-item-time">${escapeHtml(fmtRelativeTime(n.ts))}</span>
          </div>
          ${n.detail ? `<div class="notif-item-detail">${escapeHtml(formatTransferMessage(n.detail))}</div>` : ""}
          ${actionBtnHtml}
        </div>
        <button type="button" class="btn btn-icon-sm btn-ghost" data-nact="dismiss" aria-label="Remove notification" title="Remove">${mi("close")}</button>
      `;

      const runBtn = item.querySelector('[data-nact="run"]');
      if (runBtn) {
        runBtn.addEventListener("click", () => {
          n.read = true;
          saveStoredNotifications();
          renderNotificationCenter();
          executeNotificationAction(n.actionType, n.actionTarget);
        });
      }
      item.querySelector('[data-nact="dismiss"]').addEventListener("click", () => {
        state.notifications = state.notifications.filter((x) => x.id !== n.id);
        saveStoredNotifications();
        renderNotificationCenter();
      });
      list.appendChild(item);
    }
  }

  function setNotifPanelOpen(open) {
    state.notifPanelOpen = !!open;
    const panel = $("notifications-panel");
    const btn = $("btn-notifications");
    if (panel) panel.classList.toggle("hidden", !state.notifPanelOpen);
    if (btn) btn.setAttribute("aria-expanded", String(state.notifPanelOpen));
    if (state.notifPanelOpen) {
      renderNotificationCenter();
    }
  }

  function spawnLiveAlert(entry) {
    const root = $("toast-root");
    if (!root) return;

    while (root.children.length >= MAX_VISIBLE_TOASTS) {
      root.firstElementChild.remove();
    }

    const sev = entry.severity || "info";
    const isAssertive = sev === "error" || sev === "warning";
    const el = document.createElement("div");
    el.className = `alert-toast sev-${sev}`;
    el.setAttribute("role", isAssertive ? "alert" : "status");
    el.setAttribute("aria-live", isAssertive ? "assertive" : "polite");
    el.setAttribute("data-testid", "live-alert");

    const actionHtml = entry.actionLabel && entry.actionType
      ? `<div class="alert-toast-actions"><button type="button" class="btn btn-secondary btn-sm" data-tact="run">${escapeHtml(entry.actionLabel)}</button></div>`
      : "";

    el.innerHTML = `
      <span class="notif-sev-icon notif-sev-${escapeHtml(sev)}">${mi(sev)}</span>
      <div class="alert-toast-body">
        <div class="alert-toast-title">${escapeHtml(entry.title)}</div>
        ${entry.detail ? `<div class="alert-toast-detail">${escapeHtml(formatTransferMessage(entry.detail))}</div>` : ""}
        ${actionHtml}
      </div>
      <button type="button" class="btn btn-icon-sm btn-ghost" data-tact="dismiss" aria-label="Dismiss notification" title="Dismiss">${mi("close")}</button>
    `;

    const dismiss = () => {
      const t = liveToastTimers.get(el);
      if (t) clearTimeout(t);
      el.remove();
    };

    const runBtn = el.querySelector('[data-tact="run"]');
    if (runBtn) {
      runBtn.addEventListener("click", () => {
        entry.read = true;
        saveStoredNotifications();
        renderNotificationCenter();
        dismiss();
        executeNotificationAction(entry.actionType, entry.actionTarget);
      });
    }
    el.querySelector('[data-tact="dismiss"]').addEventListener("click", dismiss);

    // Errors persist until explicitly dismissed; warnings stay 8s; info/success stay 5s.
    // Hover or keyboard focus pauses auto-dismiss.
    const durationMs = sev === "error" || entry.persistent ? 0 : sev === "warning" ? 8000 : 5000;
    const armTimer = () => {
      if (durationMs <= 0) return;
      const existing = liveToastTimers.get(el);
      if (existing) clearTimeout(existing);
      liveToastTimers.set(el, setTimeout(dismiss, durationMs));
    };
    const pauseTimer = () => {
      const existing = liveToastTimers.get(el);
      if (existing) clearTimeout(existing);
    };
    el.addEventListener("mouseenter", pauseTimer);
    el.addEventListener("mouseleave", armTimer);
    el.addEventListener("focusin", pauseTimer);
    el.addEventListener("focusout", armTimer);

    root.appendChild(el);
    armTimer();
  }

  function notify({
    severity = "info",
    title,
    detail = "",
    actionLabel = null,
    actionType = null,
    actionTarget = null,
    persistent = false,
    silent = false,
  }) {
    const entry = {
      id: `n-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
      severity,
      title: String(title || "Notification"),
      detail: String(detail || ""),
      ts: Date.now(),
      read: false,
      actionLabel,
      actionType,
      actionTarget,
      persistent,
    };
    state.notifications.unshift(entry);
    if (state.notifications.length > MAX_STORED_NOTIFS) {
      state.notifications.length = MAX_STORED_NOTIFS;
    }
    saveStoredNotifications();
    renderNotificationCenter();
    if (!silent) {
      spawnLiveAlert(entry);
    }
    return entry;
  }

  function toast(msg, isError = false) {
    notify({
      severity: isError ? "error" : "info",
      title: isError ? "Action failed" : String(msg),
      detail: isError ? String(msg) : "",
    });
  }

  // ---- Strictly XSS-safe Markdown renderer ----
  function renderMarkdown(raw) {
    const text = sanitizeDisplayText(raw);
    const parts = [];
    const fenceRe = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g;
    let lastIdx = 0;
    let match;
    while ((match = fenceRe.exec(text)) !== null) {
      if (match.index > lastIdx) {
        parts.push({ type: "text", content: text.slice(lastIdx, match.index) });
      }
      parts.push({ type: "code", lang: match[1] || "code", content: match[2] });
      lastIdx = fenceRe.lastIndex;
    }
    if (lastIdx < text.length) {
      parts.push({ type: "text", content: text.slice(lastIdx) });
    }

    return parts
      .map((p) => {
        if (p.type === "code") {
          const escaped = escapeHtml(p.content);
          const lang = escapeHtml(p.lang);
          return `<div class="code-block"><div class="code-block-head"><span>${lang}</span><button type="button" class="btn btn-ghost btn-sm code-copy-btn" aria-label="Copy code">${mi("copy", "mi-xs")}<span>Copy</span></button></div><pre><code>${escaped}</code></pre></div>`;
        }
        return renderInlineBlocks(p.content);
      })
      .join("");
  }

  function renderInlineFormatting(line) {
    let s = escapeHtml(line);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_m, label, url) => {
      const safe = safeUrl(url);
      if (safe === "#") return label;
      return `<a href="${safe}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    });
    return s;
  }

  function renderInlineBlocks(block) {
    const lines = block.split("\n");
    const out = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (inOl) { out.push("</ol>"); inOl = false; }
    };

    for (const rawLine of lines) {
      const line = rawLine.trimEnd();
      if (!line.trim()) {
        closeLists();
        continue;
      }
      const h3 = line.match(/^###\s+(.+)/);
      const h2 = line.match(/^##\s+(.+)/);
      const h1 = line.match(/^#\s+(.+)/);
      const ul = line.match(/^[-*]\s+(.+)/);
      const ol = line.match(/^\d+\.\s+(.+)/);

      if (h3) {
        closeLists();
        out.push(`<h3>${renderInlineFormatting(h3[1])}</h3>`);
      } else if (h2) {
        closeLists();
        out.push(`<h2>${renderInlineFormatting(h2[1])}</h2>`);
      } else if (h1) {
        closeLists();
        out.push(`<h1>${renderInlineFormatting(h1[1])}</h1>`);
      } else if (ul) {
        if (inOl) { out.push("</ol>"); inOl = false; }
        if (!inUl) { out.push("<ul>"); inUl = true; }
        out.push(`<li>${renderInlineFormatting(ul[1])}</li>`);
      } else if (ol) {
        if (inUl) { out.push("</ul>"); inUl = false; }
        if (!inOl) { out.push("<ol>"); inOl = true; }
        out.push(`<li>${renderInlineFormatting(ol[1])}</li>`);
      } else {
        closeLists();
        out.push(`<p>${renderInlineFormatting(line)}</p>`);
      }
    }
    closeLists();
    return out.join("");
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, opts);
    const text = await res.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch (_) { data = { raw: text }; }
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  // ---- Theme Persistence (Console graphite dark + paper light) ----
  function syncThemeButton(theme) {
    const icon = $("theme-icon");
    const btn = $("btn-theme");
    const isDark = theme === "dark";
    if (icon) {
      icon.className = `mi ${isDark ? "mi-light_mode" : "mi-dark_mode"}`;
    }
    if (btn) {
      btn.title = isDark ? "Switch to Light theme" : "Switch to Dark theme";
      btn.setAttribute("aria-label", isDark ? "Switch to Light theme" : "Switch to Dark theme");
    }
  }

  function initTheme() {
    const saved = localStorage.getItem("inferent_theme") || "light";
    document.documentElement.setAttribute("data-theme", saved);
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) metaTheme.setAttribute("content", saved === "dark" ? "#2b3038" : "#C6CCD4");
    syncThemeButton(saved);
  }

  function toggleTheme() {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("inferent_theme", next);
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) metaTheme.setAttribute("content", next === "dark" ? "#2b3038" : "#C6CCD4");
    syncThemeButton(next);
    drawRaster();
  }

  // ---- Hardware, Models, Storage Quota & Catalog ----
  async function refreshHealthAndSystem() {
    try {
      const [health, sys] = await Promise.all([
        apiJson("/api/health"),
        apiJson("/api/system/info"),
      ]);
      state.activeModelId = health.active_model_id || null;
      state.systemInfo = sys;
      const simdUpper = String(health.simd_backend || sys.simd_backend || "scalar").toUpperCase();
      $("active-simd-pill").textContent = `SIMD: ${simdUpper}`;

      const ramGb = sys.total_ram_bytes ? `${(sys.total_ram_bytes / 1073741824).toFixed(1)} GB` : "--";
      const osTag = sys.googlebook_os
        ? "Googlebook OS"
        : sys.android
          ? "Android"
          : sys.crostini_detected
            ? "Linux (Crostini)"
            : String(sys.os || "Linux");

      $("hw-badge").innerHTML = `
        <div class="hw-kv"><span>Host</span><strong>${escapeHtml(osTag)}</strong></div>
        <div class="hw-kv"><span>SIMD</span><strong>${escapeHtml(simdUpper)}</strong></div>
        <div class="hw-kv"><span>CPU</span><strong>${escapeHtml(`${sys.arch} ${sys.cpu_cores}c`)}</strong></div>
        <div class="hw-kv"><span>RAM</span><strong>${escapeHtml(ramGb)}</strong></div>
      `;

      const rtEl = $("spec-runtime");
      const cmpEl = $("spec-compute");
      const stEl = $("spec-storage");
      if (rtEl) rtEl.textContent = `${osTag} (${sys.arch})`;
      if (cmpEl) cmpEl.textContent = `${simdUpper}, ${sys.cpu_cores} cores, ${ramGb} RAM`;
      if (stEl) stEl.textContent = `${fmtBytes(sys.free_disk_bytes)} free disk`;
    } catch (e) {
      $("status-line").textContent = `Backend error: ${e.message}`;
    }
  }

  function renderStorageQuota(inv) {
    if (!inv) return;
    const models = inv.models || [];
    let infbBytes = 0;
    let ggufBytes = 0;
    for (const m of models) {
      if (m.format === "infb") infbBytes += Number(m.size_bytes || 0);
      else ggufBytes += Number(m.size_bytes || 0);
    }
    const freeBytes = Number(inv.free_disk_bytes || 0);
    const total = Math.max(1, infbBytes + ggufBytes + freeBytes);
    const infbPct = Math.min(100, (infbBytes / total) * 100);
    const ggufPct = Math.min(100 - infbPct, (ggufBytes / total) * 100);

    $("hub-disk-info").textContent = `${inv.models_dir} (${models.length} local archives, ${fmtBytes(inv.used_bytes)} used, ${fmtBytes(freeBytes)} free)`;
    const infbEl = $("storage-infb-val");
    const ggufEl = $("storage-gguf-val");
    const freeEl = $("storage-free-val");
    if (infbEl) infbEl.textContent = fmtBytes(infbBytes);
    if (ggufEl) ggufEl.textContent = fmtBytes(ggufBytes);
    if (freeEl) freeEl.textContent = fmtBytes(freeBytes);

    const segInfb = $("storage-seg-infb");
    const segGguf = $("storage-seg-gguf");
    if (segInfb) segInfb.style.flex = `0 0 ${infbBytes > 0 ? Math.max(1.5, infbPct) : 0}%`;
    if (segGguf) segGguf.style.flex = `0 0 ${ggufBytes > 0 ? Math.max(1.5, ggufPct) : 0}%`;

    const localCount = $("hub-local-count");
    if (localCount) localCount.textContent = String(models.length);
  }

  async function refreshModelsAndCatalog() {
    try {
      const [inv, cat] = await Promise.all([
        apiJson("/api/models"),
        apiJson("/api/catalog"),
      ]);
      state.inventory = inv;
      state.models = inv.models || [];
      state.activeModelId = inv.active_model_id || state.activeModelId;
      state.catalog = cat.catalog || [];

      renderStorageQuota(inv);
      renderModelSwitcher();
      renderCatalog();
      renderLocalModels();
      updateOnboardingVisibility();
    } catch (e) {
      notify({ severity: "error", title: "Model inventory failed", detail: e.message });
    }
  }

  function renderModelSwitcher() {
    const sel = $("model-switcher");
    const infbs = state.models.filter((m) => m.format === "infb");
    sel.innerHTML = "";
    if (infbs.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No SNN (.infb) model ready";
      sel.appendChild(opt);
      return;
    }
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = state.activeModelId ? "Switch SNN model..." : "Select SNN model to load...";
    sel.appendChild(placeholder);
    for (const m of infbs) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.id} (${fmtBytes(m.size_bytes)})`;
      if (m.id === state.activeModelId) opt.selected = true;
      sel.appendChild(opt);
    }
  }

  function isModelLowSnr(m) {
    if (!m || m.format !== "infb") return false;
    if (m.low_snr_1plane || m.needs_upgrade) return true;
    if (m.arch?.synthetic_micro_model || m.arch?.architecture === "bitnet-b1.58") return false;
    const planes = m.arch?.ternary_planes || 1;
    return planes <= 1 && m.conversion && m.conversion.mean_snr_db != null && m.conversion.mean_snr_db < 12.0;
  }

  function findMatchingCatalogForModel(mOrId) {
    const m = typeof mOrId === "string"
      ? state.models.find((x) => x.id === mOrId) || { id: mOrId }
      : (mOrId || {});
    if (m.matching_catalog_id) {
      const direct = state.catalog.find((c) => c.id === m.matching_catalog_id);
      if (direct) return direct;
    }
    const mid = String(m.id || "");
    const matchingGgufId = m.conversion?.source_file
      ? String(m.conversion.source_file).split(/[\\/]/).pop()
      : mid.replace(/\.infb$/i, ".gguf");
    const stem = mid.replace(/\.(infb|gguf)$/i, "").toLowerCase();
    const srcStem = String(matchingGgufId || "").replace(/\.(infb|gguf)$/i, "").toLowerCase();
    return state.catalog.find((c) => {
      const catFile = String(c.local_filename || c.filename || "").split(/[\\/]/).pop();
      const catStem = catFile.replace(/\.(infb|gguf)$/i, "").toLowerCase();
      return (
        c.converted_model_id === mid ||
        catFile.toLowerCase() === String(matchingGgufId || "").toLowerCase() ||
        catStem === stem ||
        catStem === srcStem ||
        String(c.id || "").toLowerCase() === stem
      );
    }) || null;
  }

  async function upgradeModelTo5Plane(modelId) {
    const m = state.models.find((x) => x.id === modelId) || { id: modelId };
    const matchingGgufId = m.conversion?.source_file
      ? String(m.conversion.source_file).split(/[\\/]/).pop()
      : String(modelId || "").replace(/\.infb$/i, ".gguf");
    const hasMatchingGguf = matchingGgufId
      ? state.models.some((x) => x.format === "gguf" && x.id === matchingGgufId)
      : false;
    if (hasMatchingGguf) {
      await startConvertJob(matchingGgufId, 5);
      return;
    }
    const cat = findMatchingCatalogForModel(m);
    if (cat) {
      await startDownloadJob({
        catalog_id: cat.id,
        auto_convert: true,
        auto_load: true,
        convert_opts: readConvertOptionsFromUi(5),
      });
      return;
    }
    notify({
      severity: "warning",
      title: "Source GGUF not on disk",
      detail: `Re-download or import the GGUF for ${modelId} from the Catalog tab to upgrade it to 5-plane HD SNN.`,
      actionLabel: "Open Catalog",
      actionType: "open-hub",
      actionTarget: "catalog",
    });
  }

  function findActiveJobForCatalog(c) {
    return state.jobs.find(
      (j) =>
        (j.status === "running" || j.status === "queued") &&
        (j.catalog_id === c.id || (c.filename && j.source_model_id === c.filename))
    );
  }

  function renderCatalog() {
    const wrap = $("catalog-grid");
    if (!wrap) return;
    wrap.innerHTML = "";

    const table = document.createElement("table");
    table.className = "console-table";
    table.innerHTML = `
      <thead>
        <tr>
          <th>Model</th>
          <th>Spec</th>
          <th>Size (GGUF → SNN)</th>
          <th>RAM Fit</th>
          <th>Pin</th>
          <th style="text-align:right">Actions</th>
        </tr>
      </thead>
      <tbody></tbody>
    `;
    const tbody = table.querySelector("tbody");

    for (const c of state.catalog) {
      const tr = document.createElement("tr");
      const fitCls = c.ram_fit === "recommended" ? "badge-ok" : c.ram_fit === "tight" ? "badge-warn" : "badge-danger";
      const fitLabel = c.ram_fit === "recommended" ? "Fits RAM" : c.ram_fit === "tight" ? "Tight RAM" : "Too Large";
      const pinBadge = c.expected_sha256
        ? `<span class="badge badge-ok" title="SHA-256: ${escapeHtml(c.expected_sha256)}">${mi("verified_user", "mi-xs")}<span>Pinned</span></span>`
        : `<span class="badge">Unpinned</span>`;
      const needsUpgrade = !!(c.needs_upgrade || c.low_snr_1plane);
      const installedTag = c.converted
        ? (needsUpgrade
            ? `<span class="badge badge-warn" title="Legacy 1-plane checkpoint on disk — click Upgrade (5-plane) for coherent output">Low SNR (1-plane)</span>`
            : `<span class="badge badge-accent">Installed</span>`)
        : c.downloaded
          ? `<span class="badge badge-cool">GGUF Local</span>`
          : "";

      const activeJob = findActiveJobForCatalog(c);
      let actionsHtml;
      if (activeJob) {
        const pct = Math.max(0, Math.min(100, Math.round((activeJob.progress || 0) * 100)));
        const isCancelling = activeJob.stage === "cancelling";
        const statusText = isCancelling
          ? "Cancelling…"
          : activeJob.status === "queued" && activeJob.queue_position != null
            ? `Queued #${activeJob.queue_position}`
            : `${stageDisplayLabel(activeJob.stage)} ${pct}%`;
        const badgeCls = isCancelling ? "badge-warn" : activeJob.status === "queued" ? "badge-accent" : "badge-cool";
        actionsHtml = `
          <span class="badge ${badgeCls}">${escapeHtml(statusText)}</span>
          <button class="btn btn-icon-sm btn-danger" data-act="cancel-job" data-jid="${escapeHtml(activeJob.id)}" type="button" aria-label="Cancel transfer" title="Cancel transfer"${isCancelling ? " disabled" : ""}>${mi("close")}</button>
        `;
      } else if (needsUpgrade) {
        actionsHtml = `
          <button class="btn btn-secondary btn-sm" data-act="upgrade-cat" data-cid="${escapeHtml(c.id)}" data-mid="${escapeHtml(c.converted_model_id || "")}" type="button" title="Upgrade legacy 1-plane model to 5-plane Balanced-Ternary HD SNN">${mi("transform")}<span>Upgrade (5-plane)</span></button>
          <button class="btn btn-icon-sm btn-ghost" data-act="dl-only" data-cid="${escapeHtml(c.id)}" type="button" aria-label="Download GGUF Only" title="Download GGUF only">${mi("file_download")}</button>
        `;
      } else {
        actionsHtml = `
          <button class="btn btn-secondary btn-sm" data-act="dl-conv" data-cid="${escapeHtml(c.id)}" type="button" title="Download GGUF and convert to 1.58-bit SNN">${mi("download")}<span>Download &amp; Convert</span></button>
          <button class="btn btn-icon-sm btn-ghost" data-act="dl-only" data-cid="${escapeHtml(c.id)}" type="button" aria-label="Download GGUF Only" title="Download GGUF only">${mi("file_download")}</button>
        `;
      }

      tr.innerHTML = `
        <td>
          <div class="cell-model-name">${escapeHtml(c.name)} ${installedTag}</div>
          <div class="cell-model-desc">${escapeHtml(c.description)}</div>
        </td>
        <td class="mono tiny col-nowrap">
          <div>${escapeHtml(c.params)} (${escapeHtml(c.quantization)})</div>
          <div class="muted">${escapeHtml(c.license)}</div>
        </td>
        <td class="mono tiny col-nowrap">
          <div>${fmtBytes(c.gguf_size_bytes)}</div>
          <div class="muted">→ ~${fmtBytes(c.est_snn_size_bytes)}</div>
        </td>
        <td class="col-nowrap"><span class="badge ${fitCls}">${fitLabel}</span></td>
        <td class="col-nowrap">${pinBadge}</td>
        <td class="col-nowrap">
          <div class="cell-actions">${actionsHtml}</div>
        </td>
      `;
      tbody.appendChild(tr);
    }

    wrap.appendChild(table);
    wrap.querySelectorAll("button[data-act]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const act = btn.getAttribute("data-act");
        if (act === "cancel-job") {
          const jid = btn.getAttribute("data-jid");
          if (jid) cancelJob(jid);
          return;
        }
        if (act === "upgrade-cat") {
          const mid = btn.getAttribute("data-mid");
          const cid = btn.getAttribute("data-cid");
          if (mid) {
            upgradeModelTo5Plane(mid);
          } else if (cid) {
            startDownloadJob({
              catalog_id: cid,
              auto_convert: true,
              auto_load: true,
              convert_opts: readConvertOptionsFromUi(5),
            });
          }
          return;
        }
        const cid = btn.getAttribute("data-cid");
        const autoConvert = act === "dl-conv";
        startDownloadJob({
          catalog_id: cid,
          auto_convert: autoConvert,
          auto_load: autoConvert,
          convert_opts: autoConvert ? readConvertOptionsFromUi() : undefined,
        });
      });
    });
  }

  function integrityBadgeHtml(status, sha) {
    const s = String(status || "local_file");
    const titleAttr = sha ? ` title="SHA-256: ${escapeHtml(sha)}"` : "";
    if (s === "verified_sha256") {
      return `<span class="badge badge-ok"${titleAttr}>Certified SHA-256</span>`;
    }
    if (s === "verified_local_sha256") {
      return `<span class="badge badge-cool"${titleAttr}>Local SHA-256</span>`;
    }
    if (s === "checksum_mismatch" || s === "corrupt_archive") {
      return `<span class="badge badge-danger"${titleAttr}>Checksum mismatch</span>`;
    }
    if (s === "unverified_no_upstream_hash") {
      return `<span class="badge badge-warn"${titleAttr}>No upstream hash</span>`;
    }
    if (s === "synthetic_micro") {
      return `<span class="badge"${titleAttr}>Synthetic micro</span>`;
    }
    if (s === "converted_local") {
      return `<span class="badge badge-cool"${titleAttr}>Converted local</span>`;
    }
    return `<span class="badge"${titleAttr}>${escapeHtml(s.replace(/_/g, " "))}</span>`;
  }

  function renderLocalModels() {
    const list = $("local-models-list");
    if (!list) return;
    list.innerHTML = "";
    if (state.models.length === 0) {
      list.innerHTML = `<div class="local-empty">No local models yet. Download from the Curated Catalog, resolve a Hugging Face repository, import a local .gguf, or generate an Instant Offline Micro-LLM.</div>`;
      return;
    }

    for (const m of state.models) {
      const row = document.createElement("div");
      row.className = "local-row";
      const isActive = m.id === state.activeModelId;
      const fmtBadge = m.format === "infb"
        ? `<span class="badge badge-ok">1.58-bit SNN (.infb)</span>`
        : `<span class="badge badge-cool">Source GGUF</span>`;
      const activeBadge = isActive ? `<span class="badge badge-accent">Active</span>` : "";
      const alignBadge = m.cache_aligned ? `<span class="badge">64B Aligned</span>` : "";
      const intBadge = integrityBadgeHtml(m.integrity_status, m.sha256);
      const isLowSnr = isModelLowSnr(m);
      const snrText = m.conversion?.mean_snr_db != null ? `${m.conversion.mean_snr_db.toFixed(1)} dB SNR` : "< 12 dB SNR";
      const snrWarnBadge = isLowSnr
        ? `<span class="badge badge-warn" title="Legacy 1-plane quantization (${snrText}). Re-convert to 5-plane HD for coherent output.">Low SNR (1-plane)</span>`
        : "";
      const matchingGgufId = m.format === "infb"
        ? (m.conversion?.source_file ? String(m.conversion.source_file).split(/[\\/]/).pop() : m.id.replace(/\.infb$/i, ".gguf"))
        : null;
      const hasMatchingGguf = matchingGgufId
        ? state.models.some((x) => x.format === "gguf" && x.id === matchingGgufId)
        : false;
      const upgradeBtn = isLowSnr
        ? `<button class="btn btn-secondary btn-sm" data-act="upgrade" data-mid="${escapeHtml(m.id)}" data-src="${escapeHtml(hasMatchingGguf ? matchingGgufId : "")}" type="button" title="Upgrade to 5-plane Balanced-Ternary HD SNN">${mi("transform")}<span>Upgrade SNN (5-plane)</span></button>`
        : "";

      let analyticsHtml = "";
      if (m.conversion) {
        const cr = m.conversion;
        const spar = ((cr.weight_sparsity || 0) * 100).toFixed(1);
        const ratio = (cr.compression_ratio || 1).toFixed(2);
        const cos = (cr.mean_cosine_similarity || 0).toFixed(4);
        const snr = cr.mean_snr_db != null ? `${cr.mean_snr_db.toFixed(1)} dB` : "N/A";
        const planesLabel = m.arch?.ternary_planes ? `<span>Planes: ${m.arch.ternary_planes}</span>` : "";
        analyticsHtml = `
          <div class="analytics-strip mono">
            ${planesLabel}
            <span>Compression: ${ratio}x</span>
            <span>Sparsity: ${spar}%</span>
            <span>Cosine: ${cos}</span>
            <span>SNR: ${snr}</span>
            <span>Ternary -1:${cr.neg_one} / 0:${cr.zero} / +1:${cr.pos_one}</span>
          </div>`;
      }

      const primaryActBtn = m.format === "infb"
        ? `<button class="btn btn-secondary btn-sm" data-act="load" data-mid="${escapeHtml(m.id)}" type="button">${mi("play")}<span>${isActive ? "Reload" : "Load in Chat"}</span></button>`
        : `<button class="btn btn-secondary btn-sm" data-act="convert" data-mid="${escapeHtml(m.id)}" type="button">${mi("transform")}<span>Convert to 1.58-bit SNN</span></button>`;

      const shaShort = m.sha256 ? `SHA-256 ${escapeHtml(m.sha256.slice(0, 12))}…` : "Unverified on disk";

      row.innerHTML = `
        <div class="local-row-head">
          <div>
            <strong>${escapeHtml(m.id)}</strong>
            <div class="local-meta-row">
              <span>${fmtBytes(m.size_bytes)}</span>
              <span>${shaShort}</span>
            </div>
          </div>
          <div class="local-badges">${fmtBadge}${snrWarnBadge}${alignBadge}${intBadge}${activeBadge}</div>
        </div>
        ${analyticsHtml}
        <div class="local-row-actions">
          ${primaryActBtn}
          ${upgradeBtn}
          <button class="btn btn-ghost btn-sm" data-act="verify" data-mid="${escapeHtml(m.id)}" type="button" title="Verify SHA-256 and archive structure">${mi("shield")}<span>Verify SHA-256</span></button>
          <button class="btn btn-ghost btn-sm" data-act="delete" data-mid="${escapeHtml(m.id)}" type="button" aria-label="Remove ${escapeHtml(m.id)}" title="Remove model">${mi("trash")}<span>Remove</span></button>
        </div>
      `;
      list.appendChild(row);
    }

    list.querySelectorAll("button[data-act]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const act = btn.getAttribute("data-act");
        const mid = btn.getAttribute("data-mid");
        if (act === "load") {
          await loadModel(mid);
          closeModals();
        } else if (act === "convert") {
          await startConvertJob(mid);
        } else if (act === "upgrade") {
          await upgradeModelTo5Plane(mid);
        } else if (act === "verify") {
          await verifyModelIntegrity(mid, btn);
        } else if (act === "delete") {
          try {
            await apiJson(`/api/models/${encodeURIComponent(mid)}`, { method: "DELETE" });
            notify({ severity: "info", title: "Model removed", detail: mid });
            await refreshModelsAndCatalog();
          } catch (e) {
            notify({ severity: "error", title: "Remove failed", detail: e.message });
          }
        }
      });
    });
  }

  async function verifyModelIntegrity(modelId, triggerBtn = null) {
    if (triggerBtn) {
      triggerBtn.disabled = true;
      triggerBtn.setAttribute("aria-busy", "true");
    }
    try {
      const cert = await apiJson(`/api/models/${encodeURIComponent(modelId)}/verify`, {
        method: "POST",
      });
      const prefix = String(cert.sha256 || "").slice(0, 16);
      if (cert.certified) {
        notify({
          severity: "success",
          title: `Integrity certified: ${modelId}`,
          detail: `SHA-256 ${prefix}... (${cert.cache_aligned ? "64B aligned" : "unaligned"})`,
        });
      } else {
        notify({
          severity: "error",
          title: `Integrity check failed: ${modelId}`,
          detail: cert.structure_error || `Status: ${cert.integrity_status} (SHA-256 ${prefix}...)`,
          persistent: true,
        });
      }
      await refreshModelsAndCatalog();
      return cert;
    } catch (e) {
      notify({ severity: "error", title: `Verification error: ${modelId}`, detail: e.message });
      return null;
    } finally {
      if (triggerBtn) {
        triggerBtn.disabled = false;
        triggerBtn.removeAttribute("aria-busy");
      }
    }
  }

  async function verifyAllInstalledModels() {
    const btn = $("btn-verify-all");
    if (state.models.length === 0) {
      notify({ severity: "info", title: "No models to verify", detail: "Download or generate a model first." });
      return;
    }
    if (btn) {
      btn.disabled = true;
      btn.setAttribute("aria-busy", "true");
    }
    let okCount = 0;
    let failCount = 0;
    try {
      for (const m of state.models) {
        const res = await apiJson(`/api/models/${encodeURIComponent(m.id)}/verify`, { method: "POST" }).catch(() => null);
        if (res && res.certified) okCount += 1;
        else failCount += 1;
      }
      notify({
        severity: failCount > 0 ? "error" : "success",
        title: failCount > 0 ? "Integrity audit found issues" : "All installed models certified",
        detail: `${okCount} certified, ${failCount} failed across ${state.models.length} local archives.`,
      });
      await refreshModelsAndCatalog();
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.removeAttribute("aria-busy");
      }
    }
  }

  async function loadModel(modelId) {
    if (!modelId) return;
    try {
      $("status-line").textContent = `Loading ${modelId}...`;
      const res = await apiJson("/api/models/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_id: modelId,
          snn_mode: $("param-snn-mode").value,
          lif_beta: parseFloat($("param-beta").value),
          lif_threshold: parseFloat($("param-vth").value),
          auto_upgrade: true,
        }),
      });
      state.activeModelId = res.model_id;
      if (res.telemetry) {
        $("m-mmap").textContent = fmtBytes(res.telemetry.mmap_bytes);
        $("m-kv").textContent = fmtBytes(res.telemetry.kv_cache_bytes);
      }
      $("status-line").textContent = `Loaded ${res.model_id} (${res.arch.architecture}, ${res.arch.num_layers}L)`;
      notify({
        severity: "success",
        title: `Loaded ${res.model_id}`,
        detail: `${res.arch.architecture}, ${res.arch.num_layers} layers, zero-copy mmap ready`,
      });
      await refreshModelsAndCatalog();
    } catch (e) {
      notify({ severity: "error", title: "Failed to load model", detail: e.message });
      $("status-line").textContent = "Load failed";
    }
  }

  // ---- Certifiable Background Transfers & Install Queue ----
  function stageDisplayLabel(stage) {
    const map = {
      queued: "Queued",
      downloading: "Downloading",
      verifying: "Verifying SHA-256",
      converting: "Quantizing SNN",
      cancelling: "Cancelling",
      completed: "Installed",
      failed: "Failed",
      cancelled: "Cancelled",
    };
    return map[String(stage || "").toLowerCase()] || String(stage || "Running");
  }

  function certDisplayMeta(snap) {
    const cs = String(snap.certification_state || "");
    if (cs === "certified_sha256" || snap.sha256_verified) {
      return { cls: "badge-ok", label: "Certified SHA-256" };
    }
    if (cs === "checksum_mismatch") {
      return { cls: "badge-danger", label: "Checksum mismatch" };
    }
    if (cs === "verifying") {
      return { cls: "badge-cool", label: "Verifying SHA-256" };
    }
    if (cs === "unverified_no_upstream_hash") {
      return { cls: "badge-warn", label: "No upstream hash" };
    }
    if (cs === "installed") {
      return { cls: "badge-ok", label: "Installed locally" };
    }
    if (cs === "failed") {
      return { cls: "badge-danger", label: "Failed" };
    }
    if (cs === "cancelled") {
      return { cls: "badge", label: "Cancelled" };
    }
    return { cls: "badge", label: snap.expected_sha256 ? "SHA-256 pinned" : "Pending check" };
  }

  function isJobTerminal(status) {
    return status === "completed" || status === "failed" || status === "cancelled";
  }

  function handleJobTransition(snap, prevStatus) {
    if (!snap || !snap.id) return;
    if (!isJobTerminal(snap.status)) {
      if (snap.status === "running") {
        bridgeAndroidProgress(snap);
      }
      return;
    }
    if (prevStatus && isJobTerminal(prevStatus)) {
      return;
    }
    // Only notify on genuine runtime transitions (not already-terminal jobs loaded at initial boot).
    if (!prevStatus) return;

    bridgeAndroidComplete(snap);
    if (snap.status === "completed") {
      const target = snap.result_model_id || snap.source_model_id || "Model";
      const isInfb = String(target).endsWith(".infb");
      const cert = certDisplayMeta(snap);
      notify({
        severity: "success",
        title: `Installed ${target}`,
        detail: `${cert.label} — ${formatTransferMessage(snap.message || "Ready")}`,
        actionLabel: isInfb ? "Load in Chat" : "View in Hub",
        actionType: isInfb ? "load-model" : "open-hub",
        actionTarget: isInfb ? target : "local",
      });
      const completedId = snap.id;
      state.bannerHideTimer = setTimeout(() => {
        if (state.bannerJobId === completedId && !state.activeJobId) {
          state.bannerJobId = null;
          $("job-banner").classList.add("hidden");
        }
      }, 4500);
    } else if (snap.status === "failed") {
      notify({
        severity: "error",
        title: snap.certification_state === "checksum_mismatch"
          ? "SHA-256 verification rejected file"
          : `Transfer failed: ${snap.source_model_id || "model"}`,
        detail: formatTransferMessage(snap.error || snap.message || "Unknown transfer error"),
        actionLabel: "Retry",
        actionType: "retry-job",
        actionTarget: snap.id,
        persistent: true,
      });
    } else if (snap.status === "cancelled") {
      notify({
        severity: "warning",
        title: "Transfer cancelled",
        detail: snap.source_model_id || snap.id,
        actionLabel: "Retry",
        actionType: "retry-job",
        actionTarget: snap.id,
      });
    }
  }

  function applyJobsList(jobs, isInitialSeed = false) {
    const incoming = Array.isArray(jobs) ? jobs : [];
    let anyBecameTerminal = false;
    for (const snap of incoming) {
      const prevStatus = state.lastJobStatuses.get(snap.id);
      if (!isInitialSeed) {
        if (isJobTerminal(snap.status) && prevStatus && !isJobTerminal(prevStatus)) {
          anyBecameTerminal = true;
        }
        handleJobTransition(snap, prevStatus);
      }
      state.lastJobStatuses.set(snap.id, snap.status);
    }
    state.jobs = incoming;
    renderTransferBanner();
    renderTransfersPane();
    renderCatalog();
    syncJobsPollTimer();
    if (anyBecameTerminal) {
      refreshHealthAndSystem();
      refreshModelsAndCatalog();
    }
  }

  function upsertJobSnapshot(snap) {
    if (!snap || !snap.id) return;
    const prevStatus = state.lastJobStatuses.get(snap.id);
    const idx = state.jobs.findIndex((j) => j.id === snap.id);
    if (idx >= 0) state.jobs[idx] = snap;
    else state.jobs.unshift(snap);
    if (isJobTerminal(snap.status) && prevStatus && !isJobTerminal(prevStatus)) {
      handleJobTransition(snap, prevStatus);
      refreshHealthAndSystem();
      refreshModelsAndCatalog();
    } else if (!isJobTerminal(snap.status) && snap.status === "running") {
      bridgeAndroidProgress(snap);
    }
    state.lastJobStatuses.set(snap.id, snap.status);
    renderTransferBanner();
    renderTransfersPane();
    renderCatalog();
    syncJobsPollTimer();
  }

  function updateBannerFromSnapshot(snap, queuedCount = 0) {
    const banner = $("job-banner");
    if (!banner || !snap) return;
    banner.classList.remove("hidden");

    const pct = Math.max(0, Math.min(100, Math.round((snap.progress || 0) * 100)));
    const frac = Math.max(0, Math.min(1, Number(snap.progress || 0)));
    const isTerminal = isJobTerminal(snap.status);
    const isCancelling = snap.stage === "cancelling";

    const stageEl = $("job-banner-stage");
    stageEl.textContent = snap.status === "queued" && snap.queue_position != null
      ? `Queued #${snap.queue_position}`
      : stageDisplayLabel(snap.stage || snap.status);
    stageEl.className = "badge " + (
      snap.status === "completed" ? "badge-ok" :
      snap.status === "failed" ? "badge-danger" :
      snap.status === "cancelled" || isCancelling ? "badge-warn" :
      snap.status === "queued" ? "badge-accent" : "badge-cool"
    );

    const queueEl = $("job-banner-queue");
    if (queueEl) {
      if (queuedCount > 0) {
        queueEl.textContent = `+${queuedCount} queued`;
        queueEl.classList.remove("hidden");
      } else {
        queueEl.classList.add("hidden");
      }
    }

    $("job-banner-text").textContent = formatTransferMessage(snap.message || snap.source_model_id || "Transfer active");

    const cert = certDisplayMeta(snap);
    const certEl = $("job-banner-cert");
    certEl.textContent = cert.label;
    certEl.className = `badge ${cert.cls}`;

    const httpEl = $("job-banner-http");
    if (snap.resumed) {
      httpEl.textContent = `HTTP 206 Resumed (${fmtBytes(snap.resumed_from_bytes || 0)})`;
      httpEl.className = "badge badge-cool";
    } else if (snap.http_status) {
      httpEl.textContent = `HTTP ${snap.http_status}`;
      httpEl.className = "badge";
    } else {
      httpEl.className = "badge hidden";
    }

    // GPU-composited scaleX progress bar transitioning smoothly from Aqua candy-cane indeterminate to determinate
    const bar = $("job-banner-bar");
    const isIndeterminate = !isTerminal && (
      snap.status === "queued" ||
      snap.stage === "verifying" ||
      (snap.stage === "downloading" && frac < 0.015)
    );
    bar.style.setProperty("--p", (isTerminal && snap.status === "completed" ? 1 : frac).toFixed(4));
    bar.className = "meter-fill aqua-bar-fill " + (
      snap.status === "completed" ? "state-ok" :
      snap.status === "failed" ? "state-bad" :
      snap.status === "cancelled" || isCancelling ? "state-warn" :
      isIndeterminate ? "indeterminate" : ""
    );
    $("job-banner-progressbar").setAttribute("aria-valuenow", String(snap.status === "completed" ? 100 : pct));
    $("job-banner-pct").textContent = isIndeterminate ? "..." : `${snap.status === "completed" ? 100 : pct}%`;

    // Inline 4-stage pipeline rail
    const pipe = $("job-banner-pipeline");
    const stages = Array.isArray(snap.stages) ? snap.stages : [];
    pipe.innerHTML = stages.map((st) => `
      <span class="pipeline-step ${escapeHtml(st.status || "pending")}">
        <span class="pipeline-step-dot" aria-hidden="true"></span>
        <span>${escapeHtml(st.label)}</span>
      </span>
    `).join("");

    // Tabular informative HIG telemetry readout ("X of Y — About N remain...")
    const metrics = [];
    if (snap.bytes_done != null && snap.bytes_total != null) {
      metrics.push(`<span>${fmtBytes(snap.bytes_done)} of ${fmtBytes(snap.bytes_total)}</span>`);
    } else if (snap.bytes_done != null) {
      metrics.push(`<span>${fmtBytes(snap.bytes_done)}</span>`);
    }
    if (snap.stage === "downloading" && snap.speed_bps) {
      metrics.push(`<span>${fmtRate(snap.speed_bps)}</span>`);
    }
    if (snap.stage === "downloading" && snap.eta_seconds != null) {
      metrics.push(`<span>About ${fmtEta(snap.eta_seconds)} remain...</span>`);
    }
    if (snap.stage === "converting" && snap.total_tensors) {
      metrics.push(`<span>Quantizing tensor ${(snap.tensor_index || 0) + 1} of ${snap.total_tensors}...</span>`);
    }
    $("job-banner-metrics").innerHTML = metrics.join("");

    const cancelBtn = $("btn-cancel-job");
    cancelBtn.classList.toggle("hidden", isTerminal);
    cancelBtn.disabled = isCancelling;
    $("btn-retry-job").classList.toggle("hidden", !(snap.status === "failed" || snap.status === "cancelled"));
    $("btn-dismiss-job").classList.toggle("hidden", !isTerminal);
  }

  function renderTransferBanner() {
    const running = state.jobs.find((j) => j.status === "running");
    const queued = state.jobs.filter((j) => j.status === "queued");
    const active = running || queued[0] || null;
    const otherQueuedCount = running ? queued.length : Math.max(0, queued.length - 1);
    if (active) {
      state.activeJobId = active.id;
      state.bannerJobId = active.id;
      if (state.bannerHideTimer) {
        clearTimeout(state.bannerHideTimer);
        state.bannerHideTimer = null;
      }
      updateBannerFromSnapshot(active, otherQueuedCount);
      return;
    }
    state.activeJobId = null;
    if (state.bannerJobId) {
      const snap = state.jobs.find((j) => j.id === state.bannerJobId);
      if (snap) {
        updateBannerFromSnapshot(snap, 0);
        return;
      }
    }
    $("job-banner").classList.add("hidden");
  }

  function renderTransfersPane() {
    const countEl = $("hub-transfers-count");
    const activeCount = state.jobs.filter((j) => j.status === "running" || j.status === "queued").length;
    if (countEl) {
      countEl.textContent = String(activeCount > 0 ? activeCount : state.jobs.length);
    }

    const list = $("transfers-list");
    if (!list) return;
    if (state.jobs.length === 0) {
      list.innerHTML = `<div class="transfer-empty">No transfers recorded in this session yet. Start a download from the Curated Catalog or Hugging Face resolver below.</div>`;
      return;
    }

    list.innerHTML = "";
    for (const snap of state.jobs) {
      const row = document.createElement("div");
      row.className = "transfer-row";
      const pct = Math.max(0, Math.min(100, Math.round((snap.progress || 0) * 100)));
      const frac = Math.max(0, Math.min(1, Number(snap.progress || 0)));
      const isRunning = snap.status === "running" || snap.status === "queued";
      const isCancelling = snap.stage === "cancelling";
      const cert = certDisplayMeta(snap);
      const targetName = snap.result_model_id || snap.source_model_id || snap.id;

      const stageLabel = snap.status === "queued" && snap.queue_position != null
        ? `Queued #${snap.queue_position}`
        : stageDisplayLabel(snap.stage || snap.status);

      const stageBadgeCls = snap.status === "completed"
        ? "badge-ok"
        : snap.status === "failed"
          ? "badge-danger"
          : snap.status === "cancelled" || isCancelling
            ? "badge-warn"
            : snap.status === "queued"
              ? "badge-accent"
              : "badge-cool";

      const httpBadge = snap.resumed
        ? `<span class="badge badge-cool">HTTP 206 Resumed (+${fmtBytes(snap.resumed_from_bytes || 0)})</span>`
        : snap.http_status
          ? `<span class="badge">HTTP ${snap.http_status}</span>`
          : "";

      const stagesHtml = (snap.stages || []).map((st) => `
        <div class="pipeline-stage-cell ${escapeHtml(st.status || "pending")}">
          <div class="pipeline-stage-head">
            <span>${escapeHtml(st.label)}</span>
            <span class="mono tiny">${escapeHtml(st.status || "pending")}</span>
          </div>
          <div class="pipeline-stage-detail">${escapeHtml(formatTransferMessage(st.detail || "Pending"))}</div>
        </div>
      `).join("");

      const metricsParts = [];
      if (snap.bytes_done != null && snap.bytes_total != null) {
        metricsParts.push(`<span>${fmtBytes(snap.bytes_done)} / ${fmtBytes(snap.bytes_total)}</span>`);
      } else if (snap.bytes_done != null) {
        metricsParts.push(`<span>${fmtBytes(snap.bytes_done)} written</span>`);
      }
      if (snap.speed_bps) metricsParts.push(`<span>Rate ${fmtRate(snap.speed_bps)}</span>`);
      if (snap.eta_seconds != null && isRunning) metricsParts.push(`<span>ETA ${fmtEta(snap.eta_seconds)}</span>`);
      if (snap.total_tensors) metricsParts.push(`<span>Tensors ${(snap.tensor_index || 0) + 1}/${snap.total_tensors}</span>`);

      let certStripHtml = "";
      if (snap.sha256 || snap.expected_sha256) {
        const exp = snap.expected_sha256 ? `${escapeHtml(snap.expected_sha256.slice(0, 12))}…` : "None pinned";
        const got = snap.sha256
          ? `${escapeHtml(snap.sha256.slice(0, 12))}…`
          : snap.certification_state === "checksum_mismatch"
            ? "Rejected (mismatch)"
            : snap.status === "failed"
              ? "Unavailable"
              : snap.status === "cancelled"
                ? "Cancelled"
                : "Computing…";
        const copyBtn = snap.sha256
          ? `<button type="button" class="btn btn-ghost btn-sm" data-jact="copy-sha" data-sha="${escapeHtml(snap.sha256)}">${mi("copy", "mi-xs")}<span>Copy SHA-256</span></button>`
          : "";
        certStripHtml = `
          <div class="cert-strip">
            <span>Expected: ${exp}</span>
            <span>Computed: ${got}</span>
            ${copyBtn}
          </div>
        `;
      }

      const actionBtns = isRunning
        ? `<button type="button" class="btn btn-danger btn-sm" data-jact="cancel" data-jid="${escapeHtml(snap.id)}"${isCancelling ? " disabled" : ""}>${mi("close")}<span>${isCancelling ? "Cancelling…" : "Cancel"}</span></button>`
        : snap.status === "failed" || snap.status === "cancelled"
          ? `<button type="button" class="btn btn-secondary btn-sm" data-jact="retry" data-jid="${escapeHtml(snap.id)}">${mi("refresh")}<span>Retry</span></button>`
          : (snap.result_model_id && snap.result_model_id.endsWith(".infb"))
            ? `<button type="button" class="btn btn-secondary btn-sm" data-jact="load" data-mid="${escapeHtml(snap.result_model_id)}">${mi("play")}<span>Load in Chat</span></button>`
            : "";

      const barStateCls = snap.status === "completed"
        ? "state-ok"
        : snap.status === "failed"
          ? "state-bad"
          : snap.status === "cancelled" || isCancelling
            ? "state-warn"
            : "";

      row.innerHTML = `
        <div class="transfer-head">
          <div class="transfer-title-group">
            <div class="transfer-title-line">
              <span class="transfer-title">${escapeHtml(targetName)}</span>
              <span class="badge ${stageBadgeCls}">${escapeHtml(stageLabel)}</span>
              <span class="badge ${cert.cls}">${escapeHtml(cert.label)}</span>
              ${httpBadge}
            </div>
            <div class="tiny muted transfer-msg">${escapeHtml(formatTransferMessage(snap.message || ""))}</div>
          </div>
          <div class="transfer-actions">${actionBtns}</div>
        </div>
        <div class="meter-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}">
          <div class="meter-fill ${barStateCls}" style="--p:${frac.toFixed(4)}"></div>
        </div>
        <div class="transfer-telemetry">
          <div class="transfer-metrics-left">${metricsParts.join("")}</div>
          <span>${pct}%</span>
        </div>
        ${stagesHtml ? `<div class="pipeline-rail">${stagesHtml}</div>` : ""}
        ${certStripHtml}
      `;

      list.appendChild(row);
    }

    list.querySelectorAll("button[data-jact]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const act = btn.getAttribute("data-jact");
        const jid = btn.getAttribute("data-jid");
        if (act === "cancel" && jid) {
          await cancelJob(jid);
        } else if (act === "retry" && jid) {
          await retryJob(jid);
        } else if (act === "load") {
          const mid = btn.getAttribute("data-mid");
          if (mid) {
            await loadModel(mid);
            closeModals();
          }
        } else if (act === "copy-sha") {
          const sha = btn.getAttribute("data-sha") || "";
          if (navigator.clipboard && sha) navigator.clipboard.writeText(sha).catch(() => {});
          const label = btn.querySelector("span:last-child");
          if (label) label.textContent = "Copied";
          setTimeout(() => { if (label) label.textContent = "Copy SHA-256"; }, 1200);
        }
      });
    });
  }

  function syncJobsPollTimer() {
    const hasActive = state.jobs.some((j) => j.status === "running" || j.status === "queued");
    if (hasActive && !state.jobsPollTimer) {
      state.jobsPollTimer = setInterval(() => {
        refreshJobs(false);
      }, 1500);
    } else if (!hasActive && state.jobsPollTimer) {
      clearInterval(state.jobsPollTimer);
      state.jobsPollTimer = null;
    }
  }

  function connectJobsStream() {
    if (state.jobsEventSource) return;
    if (state.jobsReconnectTimer) {
      clearTimeout(state.jobsReconnectTimer);
      state.jobsReconnectTimer = null;
    }
    const es = new EventSource("/api/jobs/events");
    state.jobsEventSource = es;

    es.addEventListener("jobs", (ev) => {
      try {
        const payload = JSON.parse(ev.data);
        if (payload && Array.isArray(payload.jobs)) {
          applyJobsList(payload.jobs, false);
        }
      } catch (_) {}
    });

    es.onerror = () => {
      es.close();
      state.jobsEventSource = null;
      if (!state.jobsReconnectTimer) {
        state.jobsReconnectTimer = setTimeout(() => {
          state.jobsReconnectTimer = null;
          connectJobsStream();
        }, 2000);
      }
    };
  }

  async function refreshJobs(isInitialSeed = false) {
    try {
      const res = await apiJson("/api/jobs");
      applyJobsList(res.jobs || [], isInitialSeed);
    } catch (_) {}
  }

  async function cancelJob(jobId) {
    if (!jobId) return;
    bridgeAndroidDismiss(jobId);
    try {
      const snap = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
      upsertJobSnapshot(snap);
    } catch (e) {
      notify({ severity: "error", title: "Cancel failed", detail: e.message });
    }
  }

  async function retryJob(jobId) {
    if (!jobId) return;
    try {
      const res = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/retry`, { method: "POST" });
      if (res.job) {
        state.bannerJobId = res.job.id;
        upsertJobSnapshot(res.job);
      }
      notify({
        severity: "info",
        title: res.job?.status === "queued" ? "Retry queued" : "Retrying transfer",
        detail: res.job?.source_model_id || res.job_id,
        actionLabel: "View Transfers",
        actionType: "open-transfers",
      });
      connectJobsStream();
    } catch (e) {
      notify({ severity: "error", title: "Retry failed", detail: e.message });
    }
  }

  async function clearFinishedJobs() {
    try {
      const res = await apiJson("/api/jobs/clear", { method: "POST" });
      state.jobs = res.jobs || [];
      if (state.bannerJobId && !state.jobs.some((j) => j.id === state.bannerJobId)) {
        state.bannerJobId = null;
      }
      renderTransferBanner();
      renderTransfersPane();
      renderCatalog();
      notify({
        severity: "info",
        title: "Transfer history cleared",
        detail: `Removed ${res.cleared || 0} completed or failed transfer entries.`,
      });
    } catch (e) {
      notify({ severity: "error", title: "Clear failed", detail: e.message });
    }
  }

  function readConvertOptionsFromUi(planesOverride = null) {
    const planesEl = $("conv-planes");
    const rawPlanes = planesOverride != null
      ? planesOverride
      : (planesEl && planesEl.value ? parseInt(planesEl.value, 10) : null);
    const betaVal = parseFloat($("conv-beta") ? $("conv-beta").value : "0.85");
    const vthVal = parseFloat($("conv-vth") ? $("conv-vth").value : "0.2");
    const opts = {
      lif_beta: Number.isFinite(betaVal) && betaVal >= 0.05 && betaVal <= 1.0 ? betaVal : 0.85,
      lif_threshold: Number.isFinite(vthVal) && vthVal > 0 && vthVal <= 5.0 ? vthVal : 0.2,
      quantize_embeddings: !!($("conv-q-emb") && $("conv-q-emb").checked),
      quantize_lm_head: false,
      per_row_scales: true,
      page_aligned_data: true,
    };
    if (rawPlanes != null && !Number.isNaN(rawPlanes) && rawPlanes >= 1 && rawPlanes <= 6) {
      opts.ternary_planes = rawPlanes;
    }
    return opts;
  }

  function validateNumberInput(el) {
    if (!el) return true;
    const raw = String(el.value ?? "").trim();
    if (raw === "" && el.id === "conv-planes") {
      el.removeAttribute("aria-invalid");
      return true;
    }
    const val = Number(raw);
    const minAttr = el.getAttribute("min");
    const maxAttr = el.getAttribute("max");
    const min = minAttr !== null && minAttr !== "" ? Number(minAttr) : -Infinity;
    const max = maxAttr !== null && maxAttr !== "" ? Number(maxAttr) : Infinity;
    const valid = raw !== "" && Number.isFinite(val) && val >= min && val <= max;
    if (!valid) {
      el.setAttribute("aria-invalid", "true");
    } else {
      el.removeAttribute("aria-invalid");
    }
    return valid;
  }

  async function startDownloadJob(payload) {
    try {
      const reqBody = { ...payload };
      if (reqBody.auto_convert && !reqBody.convert_opts) {
        reqBody.convert_opts = readConvertOptionsFromUi();
      }
      const res = await apiJson("/api/models/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reqBody),
      });
      if (res.job) {
        state.bannerJobId = res.job.id;
        upsertJobSnapshot(res.job);
      }
      const isQueued = res.job && res.job.status === "queued";
      const title = res.deduplicated
        ? "Already in transfer queue"
        : isQueued && res.job.queue_position != null
          ? `Queued (#${res.job.queue_position})`
          : "Transfer started";
      notify({
        severity: "info",
        title,
        detail: res.job?.source_model_id || reqBody.catalog_id || reqBody.filename || "Downloading model",
        actionLabel: "View Transfers",
        actionType: "open-transfers",
      });
      connectJobsStream();
    } catch (e) {
      notify({ severity: "error", title: "Download blocked or failed", detail: e.message });
    }
  }

  async function startConvertJob(sourceId, planesOverride = null) {
    try {
      const opts = readConvertOptionsFromUi(planesOverride);
      const payload = {
        source_id: sourceId,
        lif_beta: opts.lif_beta,
        lif_threshold: opts.lif_threshold,
        quantize_embeddings: opts.quantize_embeddings,
        delete_source: !!($("conv-del-src") && $("conv-del-src").checked),
        auto_load: true,
      };
      if (opts.ternary_planes != null) {
        payload.ternary_planes = opts.ternary_planes;
      }
      const res = await apiJson("/api/models/convert", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (res.job) {
        state.bannerJobId = res.job.id;
        upsertJobSnapshot(res.job);
      }
      notify({
        severity: "info",
        title: res.job?.status === "queued" ? "Conversion queued" : "Quantizing 1.58-bit SNN",
        detail: sourceId,
        actionLabel: "View Transfers",
        actionType: "open-transfers",
      });
      connectJobsStream();
    } catch (e) {
      notify({ severity: "error", title: "Conversion failed", detail: e.message });
    }
  }

  async function generateMicroLlm() {
    try {
      const res = await apiJson("/api/models/generate-micro", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "inferent-micro-snn",
          layers: 2,
          dim: 128,
          vocab: 512,
          auto_convert: true,
          auto_load: true,
        }),
      });
      notify({
        severity: "info",
        title: "Synthesizing offline Micro-LLM",
        detail: "Building and quantizing 2-layer 1.58-bit SNN checkpoint",
      });
      if (res.job) upsertJobSnapshot(res.job);
      connectJobsStream();
      await refreshModelsAndCatalog();
    } catch (e) {
      notify({ severity: "error", title: "Micro-LLM generation failed", detail: e.message });
    }
  }

  // ---- Conversations CRUD ----
  async function refreshConversations(query = "") {
    try {
      const qs = query ? `?q=${encodeURIComponent(query)}` : "";
      const res = await apiJson(`/api/conversations${qs}`);
      state.conversations = res.conversations || [];
      renderConversationList();
    } catch (e) {
      notify({ severity: "error", title: "Failed to load chats", detail: e.message });
    }
  }

  function dateGroupLabel(unixS) {
    const now = Date.now() / 1000;
    const diff = now - (unixS || 0);
    if (diff < 86400) return "Today";
    if (diff < 86400 * 7) return "Previous 7 days";
    return "Earlier";
  }

  function renderConversationList(filterOverride = null) {
    const list = $("conv-list");
    list.innerHTML = "";
    const q = (filterOverride != null ? filterOverride : ($("conv-search") ? $("conv-search").value : "")).trim().toLowerCase();
    const visible = q
      ? state.conversations.filter((c) => String(c.title || "").toLowerCase().includes(q))
      : state.conversations;
    let lastGroup = "";
    for (const c of visible) {
      const grp = dateGroupLabel(c.updated_at);
      if (grp !== lastGroup) {
        const lbl = document.createElement("div");
        lbl.className = "conv-group-label";
        lbl.textContent = grp;
        list.appendChild(lbl);
        lastGroup = grp;
      }
      const item = document.createElement("div");
      item.className = `conv-item${c.id === state.activeConvId ? " active" : ""}`;
      item.innerHTML = `
        <span class="conv-title">${escapeHtml(c.title)}</span>
        <div class="conv-actions">
          <button type="button" class="btn btn-icon-sm btn-ghost" data-cact="rename" aria-label="Rename conversation" title="Rename">${mi("edit")}</button>
          <button type="button" class="btn btn-icon-sm btn-ghost" data-cact="delete" aria-label="Delete conversation" title="Delete">${mi("close")}</button>
        </div>
      `;
      item.addEventListener("click", (e) => {
        if (e.target.closest("button") || e.target.closest("input")) return;
        selectConversation(c.id);
      });
      item.querySelector('[data-cact="rename"]').addEventListener("click", (e) => {
        e.stopPropagation();
        const existingInput = item.querySelector(".conv-rename-input");
        if (existingInput) {
          existingInput.focus();
          return;
        }
        const titleEl = item.querySelector(".conv-title");
        if (!titleEl) return;
        const input = document.createElement("input");
        input.type = "text";
        input.className = "conv-rename-input";
        input.setAttribute("data-testid", "conv-rename-input");
        input.setAttribute("aria-label", "Rename conversation");
        input.value = c.title || "";
        let finished = false;
        const commit = async (save) => {
          if (finished) return;
          finished = true;
          const nextTitle = input.value.trim();
          if (save && nextTitle && nextTitle !== c.title) {
            try {
              await apiJson(`/api/conversations/${encodeURIComponent(c.id)}`, {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ title: nextTitle }),
              });
            } catch (err) {
              notify({ severity: "error", title: "Rename failed", detail: err.message });
            }
          }
          await refreshConversations($("conv-search") ? $("conv-search").value : "");
        };
        input.addEventListener("click", (ev) => ev.stopPropagation());
        input.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter") {
            ev.preventDefault();
            commit(true);
          } else if (ev.key === "Escape") {
            ev.preventDefault();
            ev.stopPropagation();
            commit(false);
          }
        });
        input.addEventListener("blur", () => commit(true));
        titleEl.replaceWith(input);
        input.focus();
        input.select();
      });
      item.querySelector('[data-cact="delete"]').addEventListener("click", async (e) => {
        e.stopPropagation();
        await apiJson(`/api/conversations/${encodeURIComponent(c.id)}`, { method: "DELETE" });
        if (state.activeConvId === c.id) {
          state.activeConvId = null;
          state.activeMessages = [];
          renderMessages();
        }
        await refreshConversations($("conv-search").value);
      });
      list.appendChild(item);
    }
  }

  async function selectConversation(id) {
    try {
      const conv = await apiJson(`/api/conversations/${encodeURIComponent(id)}`);
      state.activeConvId = conv.id;
      state.activeMessages = (conv.messages || []).map((m) => ({ ...m }));
      if (conv.system_prompt) $("param-system").value = conv.system_prompt;
      const shell = $("app-shell");
      if (shell) shell.classList.remove("sidebar-open-mobile");
      renderConversationList();
      renderMessages();
      updateOnboardingVisibility();
    } catch (e) {
      notify({ severity: "error", title: "Could not open conversation", detail: e.message });
    }
  }

  async function createNewConversation(title = "New SNN Chat") {
    const conv = await apiJson("/api/conversations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title,
        model_id: state.activeModelId,
        system_prompt: $("param-system").value,
      }),
    });
    state.activeConvId = conv.id;
    state.activeMessages = [];
    const shell = $("app-shell");
    if (shell) shell.classList.remove("sidebar-open-mobile");
    await refreshConversations($("conv-search").value);
    renderMessages();
    updateOnboardingVisibility();
    return conv.id;
  }

  function getLowSnrTargetModel() {
    if (state.activeModelId) {
      const act = state.models.find((m) => m.id === state.activeModelId);
      if (isModelLowSnr(act)) return act;
    }
    const infbs = state.models.filter((m) => m.format === "infb");
    if (infbs.length > 0 && infbs.every((m) => isModelLowSnr(m))) {
      return infbs[0];
    }
    return null;
  }

  function updateLowSnrBanner() {
    const banner = $("low-snr-banner");
    if (!banner) return false;
    const target = getLowSnrTargetModel();
    if (!target) {
      banner.classList.add("hidden");
      banner.removeAttribute("data-target-model");
      return false;
    }
    banner.classList.remove("hidden");
    banner.setAttribute("data-target-model", target.id);
    const titleEl = $("low-snr-banner-title");
    const detailEl = $("low-snr-banner-detail");
    const snrStr = target.conversion?.mean_snr_db != null
      ? `${target.conversion.mean_snr_db.toFixed(1)} dB SNR`
      : "< 12 dB SNR";
    if (titleEl) {
      titleEl.textContent = `Legacy 1-Plane SNN Checkpoint Detected (${target.id})`;
    }
    if (detailEl) {
      detailEl.textContent = `This model was quantized with 1 ternary plane (${snrStr}) and may output incoherent text. Click Upgrade to convert or re-download in 5-plane Balanced-Ternary HD (~28 dB SNR).`;
    }
    return true;
  }

  function syncWorkbenchContextChrome() {
    const activeModel = state.models.find((m) => m.id === state.activeModelId) || null;
    const badge = $("model-fidelity-badge");
    if (badge) {
      if (!activeModel || activeModel.format !== "infb") {
        badge.classList.add("hidden");
      } else {
        const planes = activeModel.arch?.ternary_planes || 1;
        const isLow = Boolean(activeModel.low_snr_1plane);
        badge.classList.remove("hidden");
        badge.className = isLow ? "badge badge-warn" : "badge badge-ok";
        badge.textContent = isLow
          ? "1-Plane Low SNR"
          : (planes >= 2 ? `${planes}-Plane HD` : "1-Plane Native");
      }
    }
    const modelPill = $("token-model-pill");
    if (modelPill) {
      modelPill.textContent = activeModel ? `Model: ${activeModel.id}` : "Model: None";
    }
    const modeSel = $("param-snn-mode");
    const modePill = $("token-mode-pill");
    if (modePill && modeSel) {
      modePill.textContent = `Mode: ${modeSel.value === "strict" ? "Strict" : "Hybrid"}`;
    }
  }

  function pinArtifactToWorkbench(title, rawText, lang = "text") {
    const canvas = $("workbench-canvas");
    const titleEl = $("workbench-doc-title");
    const metaEl = $("workbench-meta");
    if (!canvas) return;
    state.workbenchArtifact = { title, rawText, lang };
    if (titleEl) titleEl.textContent = title || "Artifact Workbench";
    if (metaEl) metaEl.textContent = `${lang.toUpperCase()} · ${rawText.split("\n").length} lines`;
    canvas.innerHTML = `<pre><code>${escapeHtml(rawText)}</code></pre>`;
  }

  function updateOnboardingVisibility() {
    const hasInfb = state.models.some((m) => m.format === "infb");
    const show = state.activeMessages.length === 0 && (!hasInfb || !state.activeModelId);
    $("onboarding-panel").classList.toggle("hidden", !show);
    const lowSnrVisible = updateLowSnrBanner();
    syncWorkbenchContextChrome();
    // Keep strictly one default Aqua primary button per visible workspace.
    const sendBtn = $("btn-send");
    const upgBtn = $("btn-upgrade-active-snn");
    if (upgBtn) {
      upgBtn.classList.toggle("btn-primary", lowSnrVisible && !show);
      upgBtn.classList.toggle("btn-secondary", !lowSnrVisible || show);
    }
    if (sendBtn) {
      sendBtn.classList.toggle("btn-primary", !show && !lowSnrVisible);
      sendBtn.classList.toggle("btn-secondary", show || lowSnrVisible);
    }
  }

  // ---- Messages & Streaming Chat ----
  function renderMessages() {
    const root = $("messages");
    root.innerHTML = "";
    state.activeMessages.forEach((msg, idx) => {
      const card = document.createElement("article");
      const isUser = msg.role === "user";
      card.className = `msg ${isUser ? "msg-user message-user" : "msg-assistant message-assistant"}`;
      card.setAttribute("data-testid", isUser ? "message-user" : "message-assistant");
      card.setAttribute("data-role", msg.role);

      if (isUser && state.editingIndex === idx) {
        card.innerHTML = `
          <div class="msg-head"><span>You (Editing)</span></div>
          <textarea data-testid="edit-message-input" rows="3">${escapeHtml(msg.content)}</textarea>
          <div class="msg-actions">
            <button type="button" class="btn btn-primary btn-sm" data-testid="resend-button">Save &amp; Resend</button>
            <button type="button" class="btn btn-ghost btn-sm" data-cancel-edit="1">Cancel</button>
          </div>
        `;
        card.querySelector('[data-testid="resend-button"]').addEventListener("click", () => {
          const edited = card.querySelector('[data-testid="edit-message-input"]').value.trim();
          if (!edited) return;
          state.editingIndex = null;
          state.activeMessages = state.activeMessages.slice(0, idx);
          sendUserPrompt(edited);
        });
        card.querySelector('[data-cancel-edit="1"]').addEventListener("click", () => {
          state.editingIndex = null;
          renderMessages();
        });
      } else {
        const bodyHtml = isUser
          ? `<p>${escapeHtml(sanitizeDisplayText(msg.content)).replace(/\n/g, "<br/>")}</p>`
          : renderMarkdown(msg.content);
        const telPill = msg.telemetry
          ? `<div class="telemetry-pill mono"><span>${(msg.telemetry.decode_tok_s || 0).toFixed(1)} tok/s</span><span>Spike ${((msg.telemetry.spike_rate || 0) * 100).toFixed(1)}%</span><span>Sparsity ${((msg.telemetry.sparsity_ratio || 0) * 100).toFixed(1)}%</span></div>`
          : "";
        let disclosureHtml = "";
        if (!isUser && msg.telemetry) {
          const litBars = Math.max(1, Math.min(5, Math.round((msg.telemetry.sparsity_ratio || 0) * 5) + 1));
          const bars = [1, 2, 3, 4, 5].map((n) => `<i class="${n <= litBars ? "on" : ""}"></i>`).join("");
          disclosureHtml = `
            <details class="snn-disclosure">
              <summary><span class="disclosure-tri" aria-hidden="true"></span><span class="disclosure-label">Show SNN telemetry...</span></summary>
              <div class="snn-disclosure-body mono">
                <span>Decode ${(msg.telemetry.decode_tok_s || 0).toFixed(1)} tok/s</span>
                <span>Spike ${((msg.telemetry.spike_rate || 0) * 100).toFixed(1)}%</span>
                <span>Sparsity ${((msg.telemetry.sparsity_ratio || 0) * 100).toFixed(1)}%</span>
                <span class="level-bars" title="Sparsity efficiency rating">${bars}</span>
              </div>
            </details>`;
        }
        const showActions = !state.streaming && !msg.streaming;
        const actionsHtml = !showActions
          ? ""
          : isUser
            ? `<button type="button" class="btn btn-icon-sm btn-ghost" data-testid="edit-message-button" aria-label="Edit" title="Edit message">${mi("edit")}</button>`
            : `<button type="button" class="btn btn-icon-sm btn-ghost" data-copy-msg="1" aria-label="Copy" title="Copy response">${mi("copy")}</button><button type="button" class="btn btn-icon-sm btn-ghost" data-testid="regenerate-button" aria-label="Regenerate" title="Regenerate response">${mi("refresh")}</button>`;
        const headHtml = (!isUser && msg.streaming && !msg.telemetry)
          ? ""
          : `<span>${isUser ? "You" : "Inferent SNN"}</span>${telPill}`;

        card.innerHTML = `
          <div class="msg-head">${headHtml}</div>
          <div class="msg-body${msg.streaming ? " streaming-cursor" : ""}">${(!isUser && msg.streaming && !msg.telemetry) ? "" : bodyHtml}</div>
          ${disclosureHtml}
          ${actionsHtml ? `<div class="msg-actions">${actionsHtml}</div>` : ""}
        `;

        const disc = card.querySelector(".snn-disclosure");
        if (disc) {
          disc.addEventListener("toggle", () => {
            const lbl = disc.querySelector(".disclosure-label");
            if (lbl) lbl.textContent = disc.open ? "Hide SNN telemetry" : "Show SNN telemetry...";
          });
        }

        // Automatically capture code blocks for the Parchment Artifact Workbench
        if (!isUser && !msg.streaming) {
          const firstCode = card.querySelector("pre code");
          if (firstCode && firstCode.textContent && firstCode.textContent.trim().length > 0) {
            const codeText = firstCode.textContent;
            const codeWrap = firstCode.closest(".code-block") || firstCode.parentElement;
            const langLabel = codeWrap?.querySelector(".code-lang")?.textContent?.trim() || "code";
            const headBar = codeWrap?.querySelector(".code-head");
            if (headBar && !headBar.querySelector(".btn-pin-workbench")) {
              const pinBtn = document.createElement("button");
              pinBtn.type = "button";
              pinBtn.className = "btn btn-ghost btn-sm btn-pin-workbench";
              pinBtn.textContent = "Workbench";
              pinBtn.title = "Open in Parchment Artifact Workbench";
              pinBtn.addEventListener("click", () => {
                pinArtifactToWorkbench(`Artifact (${langLabel})`, codeText, langLabel);
                setWorkspaceView("split");
              });
              headBar.appendChild(pinBtn);
            }
            if (idx === state.activeMessages.length - 1) {
              pinArtifactToWorkbench(`Latest Artifact (${langLabel})`, codeText, langLabel);
            }
          }
        }

        card.querySelectorAll(".code-copy-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            const code = btn.closest(".code-block").querySelector("code").innerText;
            if (navigator.clipboard) navigator.clipboard.writeText(code).catch(() => {});
            const lbl = btn.querySelector("span:last-child");
            if (lbl) lbl.textContent = "Copied";
            setTimeout(() => { if (lbl) lbl.textContent = "Copy"; }, 1200);
          });
        });

        const copyBtn = card.querySelector('[data-copy-msg="1"]');
        if (copyBtn) {
          copyBtn.addEventListener("click", () => {
            if (navigator.clipboard) navigator.clipboard.writeText(msg.content).catch(() => {});
            notify({ severity: "info", title: "Copied response to clipboard" });
          });
        }
        const regenBtn = card.querySelector('[data-testid="regenerate-button"]');
        if (regenBtn) {
          regenBtn.addEventListener("click", () => regenerateFromIndex(idx));
        }
        const editBtn = card.querySelector('[data-testid="edit-message-button"]');
        if (editBtn) {
          editBtn.addEventListener("click", () => {
            state.editingIndex = idx;
            renderMessages();
          });
        }
      }
      root.appendChild(card);
    });

    const stage = $("chat-stage");
    stage.scrollTop = stage.scrollHeight;
  }

  async function regenerateFromIndex(assistantIdx) {
    if (state.streaming) return;
    const prior = state.activeMessages.slice(0, assistantIdx);
    const lastUser = [...prior].reverse().find((m) => m.role === "user");
    if (!lastUser) return;
    state.activeMessages = prior;
    await streamAssistantReply();
  }

  async function sendUserPrompt(promptText) {
    const clean = promptText.trim();
    if (!clean || state.streaming) return;

    if (!state.activeModelId) {
      const firstInfb = state.models.find((m) => m.format === "infb");
      if (firstInfb) {
        await loadModel(firstInfb.id);
      } else {
        notify({
          severity: "warning",
          title: "No SNN model loaded",
          detail: "Download a model from the catalog or synthesize an instant offline Micro-LLM first.",
          actionLabel: "Open Model Hub",
          actionType: "open-hub",
        });
        openHubModal("all");
        return;
      }
    }

    if (!state.activeConvId) {
      await createNewConversation(clean.slice(0, 42));
    }

    state.activeMessages.push({ role: "user", content: clean });
    updateOnboardingVisibility();
    renderMessages();
    await streamAssistantReply();
  }

  async function streamAssistantReply() {
    state.streaming = true;
    $("btn-stop").classList.remove("hidden");
    $("btn-send").disabled = true;
    $("status-line").textContent = "Streaming SNN tokens...";
    $("raster-state-badge").textContent = "Live";
    $("raster-state-badge").className = "badge badge-cool";
    $("raster-caption").textContent = "Live LIF excitatory (+1 blue) and inhibitory (-1 red) spikes.";

    const assistantMsg = { role: "assistant", content: "", streaming: true, telemetry: null };
    state.activeMessages.push(assistantMsg);
    renderMessages();

    const payload = {
      conversation_id: state.activeConvId,
      model_id: state.activeModelId,
      messages: state.activeMessages
        .slice(0, -1)
        .map((m) => ({ role: m.role, content: m.content })),
      system: $("param-system").value,
      system_prompt: $("param-system").value,
      temperature: parseFloat($("param-temp").value),
      top_p: parseFloat($("param-top-p").value),
      top_k: parseInt($("param-top-k").value, 10),
      repeat_penalty: parseFloat($("param-repeat").value),
      max_tokens: parseInt($("param-max-tokens").value, 10),
      seed: parseInt($("param-seed").value, 10),
      snn_mode: $("param-snn-mode").value,
      lif_beta: parseFloat($("param-beta").value),
      lif_threshold: parseFloat($("param-vth").value),
      adaptive_threshold_boost: parseFloat($("param-boost").value),
      timesteps: parseInt($("param-timesteps").value, 10),
      soft_reset: $("param-soft-reset").checked,
    };

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        const errObj = await resp.json().catch(() => ({}));
        throw new Error(errObj.error || `HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const dec = new TextDecoder("utf-8");
      let buf = "";
      let curEvent = "message";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";

        for (const rawLine of lines) {
          const line = rawLine.replace(/\r$/, "");
          if (line.startsWith("event:")) {
            curEvent = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            const rawData = line.slice(5).trim();
            if (!rawData) continue;
            let obj;
            try { obj = JSON.parse(rawData); } catch (_) { continue; }
            if (curEvent === "token") {
              assistantMsg.content += obj.text || "";
              if (assistantMsg.telemetry) {
                updateLastAssistantBubble(assistantMsg);
              }
            } else if (curEvent === "telemetry") {
              assistantMsg.telemetry = obj;
              updateLiveTelemetry(obj);
              updateLastAssistantBubble(assistantMsg);
            } else if (curEvent === "done") {
              if (obj.telemetry) {
                assistantMsg.telemetry = obj.telemetry;
                updateLiveTelemetry(obj.telemetry);
                updateLastAssistantBubble(assistantMsg);
              }
              $("status-line").textContent = `Done (${obj.generated_tokens} tok, ${obj.finish_reason})`;
            } else if (curEvent === "error") {
              notify({ severity: "error", title: "Generation error", detail: obj.error || "Unknown stream error" });
            }
          }
        }
      }
    } catch (e) {
      notify({ severity: "error", title: "Chat stream error", detail: e.message });
      $("status-line").textContent = `Error: ${e.message}`;
    } finally {
      assistantMsg.streaming = false;
      state.streaming = false;
      $("btn-stop").classList.add("hidden");
      $("btn-send").disabled = false;
      $("raster-state-badge").textContent = "Idle";
      $("raster-state-badge").className = "badge";
      $("raster-caption").textContent = state.rasterCols.length > 0
        ? "Idle — showing latest LIF excitatory (+1) and inhibitory (-1) spikes."
        : "Idle — send a message to observe live LIF spikes.";
      renderMessages();
      await refreshConversations($("conv-search").value);
    }
  }

  function updateLastAssistantBubble(msg) {
    const cards = document.querySelectorAll('[data-testid="message-assistant"]');
    const card = cards[cards.length - 1];
    if (!card) return;
    const head = card.querySelector(".msg-head");
    const body = card.querySelector(".msg-body");
    if (head && msg.telemetry) {
      const t = msg.telemetry;
      head.innerHTML = `<span>Inferent SNN</span><div class="telemetry-pill mono"><span>${(t.decode_tok_s || 0).toFixed(1)} tok/s</span><span>Spike ${((t.spike_rate || 0) * 100).toFixed(1)}%</span><span>Sparsity ${((t.sparsity_ratio || 0) * 100).toFixed(1)}%</span></div>`;
    }
    if (body) {
      body.innerHTML = renderMarkdown(msg.content);
      const stage = $("chat-stage");
      stage.scrollTop = stage.scrollHeight;
    }
  }

  // ---- Authentic Live SNN Telemetry & Canvas Spike Raster ----
  function updateLiveTelemetry(tel) {
    if (tel.decode_tok_s != null) $("m-tok-s").textContent = `${Number(tel.decode_tok_s).toFixed(1)} tok/s`;
    if (tel.ttft_ms != null) $("m-ttft").textContent = `${Number(tel.ttft_ms).toFixed(1)} ms`;
    if (tel.spike_rate != null) $("m-spike-rate").textContent = `${(Number(tel.spike_rate) * 100).toFixed(1)}%`;
    if (tel.sparsity_ratio != null) $("m-sparsity").textContent = `${(Number(tel.sparsity_ratio) * 100).toFixed(1)}%`;
    if (tel.skipped_zero_ops != null) $("m-skipped").textContent = Number(tel.skipped_zero_ops).toLocaleString();
    if (tel.ternary_add_subs != null) $("m-addsubs").textContent = Number(tel.ternary_add_subs).toLocaleString();
    if (tel.mmap_bytes != null) $("m-mmap").textContent = fmtBytes(tel.mmap_bytes);
    if (tel.kv_cache_bytes != null) $("m-kv").textContent = fmtBytes(tel.kv_cache_bytes);

    if (Array.isArray(tel.layers) && tel.layers.length > 0) {
      renderLayerBars(tel.layers);
      const spikes = [];
      for (const layer of tel.layers) {
        if (Array.isArray(layer.sample_spikes)) {
          for (const sp of layer.sample_spikes) {
            spikes.push({ layer: layer.layer_index, index: sp.index, total: layer.total_neurons || 64, polarity: sp.polarity });
          }
        }
      }
      state.rasterCols.push({ numLayers: tel.layers.length, spikes });
      if (state.rasterCols.length > 64) state.rasterCols.shift();
      drawRaster();
    }
  }

  function renderLayerBars(layers) {
    const root = $("layer-bars");
    root.innerHTML = "";
    for (const l of layers) {
      const frac = Math.min(1, Math.max(0, Number(l.spike_rate || 0)));
      const pct = frac * 100;
      const row = document.createElement("div");
      row.className = "layer-bar-row mono";
      row.innerHTML = `
        <span>L${l.layer_index}</span>
        <div class="layer-bar-track"><div class="layer-bar-fill" style="--p:${frac.toFixed(4)}"></div></div>
        <span>${pct.toFixed(0)}%</span>
      `;
      root.appendChild(row);
    }
  }

  function drawRaster() {
    const canvas = $("spike-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const style = getComputedStyle(document.documentElement);
    const bg = style.getPropertyValue("--crt-bg").trim() || "#0a120e";
    const grid = style.getPropertyValue("--crt-grid").trim() || "rgba(140, 220, 175, 0.11)";
    const muted = style.getPropertyValue("--crt-muted").trim() || "#82a895";
    const posColor = style.getPropertyValue("--crt-pos").trim() || "#34f57b";
    const negColor = style.getPropertyValue("--crt-neg").trim() || "#38e8ff";

    // Recessed Dark Glass Cathode-Ray Oscilloscope Background + Fine Cartesian Graticule
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = grid;
    ctx.lineWidth = 1;
    const cols = 8;
    const rows = 4;
    for (let i = 1; i < cols; i += 1) {
      const gx = Math.round((w * i) / cols) + 0.5;
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, h);
      ctx.stroke();
    }
    for (let j = 1; j < rows; j += 1) {
      const gy = Math.round((h * j) / rows) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(w, gy);
      ctx.stroke();
    }

    // Center phosphor reticle axis
    ctx.strokeStyle = "rgba(52, 245, 123, 0.22)";
    ctx.beginPath();
    ctx.moveTo(0, Math.round(h / 2) + 0.5);
    ctx.lineTo(w, Math.round(h / 2) + 0.5);
    ctx.stroke();

    const trigEl = $("crt-trigger-readout");
    const vthInput = $("param-vth");
    if (trigEl && vthInput) {
      trigEl.textContent = `V_th: ${Number(vthInput.value || 0.15).toFixed(2)}`;
    }

    if (state.rasterCols.length === 0) {
      ctx.fillStyle = muted;
      ctx.font = "11px ui-monospace, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.fillText("CRT STANDBY — awaiting LIF spikes", w / 2, h / 2 - 8);
      return;
    }

    const colW = Math.max(4, Math.floor(w / 64));
    state.rasterCols.forEach((col, cIdx) => {
      const x = cIdx * colW;
      const bandH = h / Math.max(1, col.numLayers);
      for (const sp of col.spikes) {
        const yNorm = (sp.index % Math.max(1, sp.total)) / Math.max(1, sp.total);
        const y = Math.floor(sp.layer * bandH + yNorm * bandH);
        ctx.fillStyle = sp.polarity >= 0 ? posColor : negColor;
        ctx.fillRect(x, y, Math.max(2, colW - 1), 2);
      }
    });
  }

  // ---- View NSSegmentedControl, Parchment Workbench & Floating Dark HUD NSPanel ----
  let activeInspectorTab = "telemetry";
  let lastModalTrigger = null;
  let hudFloating = false;

  function setWorkspaceView(mode) {
    const shell = $("app-shell");
    const wb = $("artifact-workbench");
    const splitter = $("workbench-h-splitter");
    if (!shell) return;
    shell.setAttribute("data-view", mode);
    document.querySelectorAll("#view-segmented .seg-btn").forEach((b) => {
      const act = b.getAttribute("data-view-mode") === mode;
      b.classList.toggle("active", act);
      b.setAttribute("aria-pressed", String(act));
    });
    const showWorkbench = mode === "split" || mode === "artifact";
    if (wb) wb.classList.toggle("hidden", !showWorkbench);
    if (showWorkbench) {
      shell.classList.remove("inspector-collapsed");
      if (mode === "split" && !isInspectorOpen()) {
        $("inspector").classList.remove("hidden");
      }
    } else if (!isInspectorOpen()) {
      shell.classList.add("inspector-collapsed");
    }
    if (splitter) {
      splitter.classList.toggle("hidden", !(showWorkbench && isInspectorOpen() && !hudFloating));
    }
    drawRaster();
  }

  function setHudFloating(floating) {
    const insp = $("inspector");
    const splitter = $("workbench-h-splitter");
    const shell = $("app-shell");
    hudFloating = Boolean(floating);
    if (!insp) return;
    insp.classList.toggle("hud-floating", hudFloating);
    if (hudFloating) {
      insp.classList.remove("hidden");
      const viewMode = shell?.getAttribute("data-view") || "chat";
      if (viewMode === "chat") {
        shell?.classList.add("inspector-collapsed");
      }
    } else {
      insp.style.left = "";
      insp.style.top = "";
      insp.style.right = "";
      if (!insp.classList.contains("hidden")) {
        shell?.classList.remove("inspector-collapsed");
      }
    }
    if (splitter) {
      const wbVisible = !$("artifact-workbench")?.classList.contains("hidden");
      splitter.classList.toggle("hidden", !(wbVisible && !hudFloating && isInspectorOpen()));
    }
    drawRaster();
  }

  function openHubModal(tab = "all") {
    if (!hasOpenModal() && document.activeElement instanceof HTMLElement) {
      lastModalTrigger = document.activeElement;
    }
    setNotifPanelOpen(false);
    $("hub-modal").classList.remove("hidden");
    switchHubTab(tab);
    const closeBtn = $("btn-close-hub");
    if (closeBtn) closeBtn.focus();
    refreshModelsAndCatalog();
    refreshJobs();
  }

  function switchHubTab(tab) {
    state.activeHubTab = tab;
    document.querySelectorAll("[data-hub-tab]").forEach((b) => {
      const isAct = b.getAttribute("data-hub-tab") === tab;
      b.classList.toggle("active", isAct);
      b.setAttribute("aria-selected", String(isAct));
    });
    const showAll = tab === "all";
    ["transfers", "catalog", "local", "custom"].forEach((name) => {
      const el = $(`hub-pane-${name}`);
      if (el) el.classList.toggle("hidden", !showAll && name !== tab);
    });
  }

  function hasOpenModal() {
    return !$("hub-modal").classList.contains("hidden") || !$("shortcuts-modal").classList.contains("hidden");
  }

  function closeModals() {
    const wasOpen = hasOpenModal();
    $("hub-modal").classList.add("hidden");
    $("shortcuts-modal").classList.add("hidden");
    if (wasOpen && lastModalTrigger && typeof lastModalTrigger.focus === "function") {
      try { lastModalTrigger.focus(); } catch (_) {}
      lastModalTrigger = null;
    }
  }

  function isInspectorOpen() {
    return !$("inspector").classList.contains("hidden");
  }

  function setInspectorTab(target) {
    activeInspectorTab = target;
    document.querySelectorAll(".inspector-tabs .tab-btn").forEach((b) => {
      const active = b.getAttribute("data-tab") === target;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    $("pane-telemetry").classList.toggle("hidden", target !== "telemetry");
    $("pane-params").classList.toggle("hidden", target !== "params");
    if (target === "telemetry") {
      drawRaster();
    }
  }

  function openInspector(target = "telemetry") {
    const shell = $("app-shell");
    $("inspector").classList.remove("hidden");
    if (!hudFloating) {
      shell.classList.remove("inspector-collapsed");
    }
    if (window.innerWidth <= 1080) {
      shell.classList.add("inspector-open-mobile");
    }
    const splitter = $("workbench-h-splitter");
    if (splitter) {
      const wbVisible = !$("artifact-workbench")?.classList.contains("hidden");
      splitter.classList.toggle("hidden", !(wbVisible && !hudFloating));
    }
    setInspectorTab(target);
  }

  function closeInspector() {
    const shell = $("app-shell");
    $("inspector").classList.add("hidden");
    const wbVisible = !$("artifact-workbench")?.classList.contains("hidden");
    if (!wbVisible) {
      shell.classList.add("inspector-collapsed");
    }
    shell.classList.remove("inspector-open-mobile");
    const splitter = $("workbench-h-splitter");
    if (splitter) splitter.classList.add("hidden");
  }

  function toggleInspectorTab(target) {
    if (isInspectorOpen() && activeInspectorTab === target) {
      closeInspector();
    } else {
      openInspector(target);
    }
  }

  // ---- Event Wiring ----
  function bindEvents() {
    $("btn-theme").addEventListener("click", toggleTheme);
    $("btn-new-chat").addEventListener("click", () => createNewConversation());
    $("btn-open-hub").addEventListener("click", () => openHubModal("all"));
    $("btn-open-hub-side").addEventListener("click", () => openHubModal("all"));
    $("btn-starter-hub").addEventListener("click", () => openHubModal("all"));
    $("btn-close-hub").addEventListener("click", closeModals);
    $("btn-shortcuts").addEventListener("click", () => {
      if (!hasOpenModal() && document.activeElement instanceof HTMLElement) {
        lastModalTrigger = document.activeElement;
      }
      setNotifPanelOpen(false);
      $("shortcuts-modal").classList.remove("hidden");
      const closeBtn = $("btn-close-shortcuts");
      if (closeBtn) closeBtn.focus();
    });
    $("btn-close-shortcuts").addEventListener("click", closeModals);
    $("hub-modal").addEventListener("click", (e) => {
      if (e.target === $("hub-modal")) closeModals();
    });
    $("shortcuts-modal").addEventListener("click", (e) => {
      if (e.target === $("shortcuts-modal")) closeModals();
    });
    const upgActiveBtn = $("btn-upgrade-active-snn");
    if (upgActiveBtn) {
      upgActiveBtn.addEventListener("click", () => {
        const target = getLowSnrTargetModel();
        if (target) upgradeModelTo5Plane(target.id);
      });
    }

    [
      "param-temp",
      "param-top-p",
      "param-top-k",
      "param-repeat",
      "param-max-tokens",
      "param-seed",
      "param-beta",
      "param-vth",
      "param-boost",
      "param-timesteps",
      "conv-planes",
      "conv-beta",
      "conv-vth",
    ].forEach((id) => {
      const el = $(id);
      if (el) {
        el.addEventListener("input", () => validateNumberInput(el));
        el.addEventListener("change", () => validateNumberInput(el));
      }
    });

    // Notification Center events
    $("btn-notifications").addEventListener("click", (e) => {
      e.stopPropagation();
      setNotifPanelOpen(!state.notifPanelOpen);
    });
    $("btn-notif-read-all").addEventListener("click", () => {
      state.notifications.forEach((n) => { n.read = true; });
      saveStoredNotifications();
      renderNotificationCenter();
    });
    $("btn-notif-clear").addEventListener("click", () => {
      state.notifications = [];
      saveStoredNotifications();
      renderNotificationCenter();
    });
    document.querySelectorAll("[data-notif-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.notifFilter = btn.getAttribute("data-notif-filter") || "all";
        document.querySelectorAll("[data-notif-filter]").forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        renderNotificationCenter();
      });
    });
    document.addEventListener("click", (e) => {
      if (state.notifPanelOpen && !e.target.closest(".notif-anchor")) {
        setNotifPanelOpen(false);
      }
    });

    // Storage & transfer controls
    $("btn-verify-all").addEventListener("click", verifyAllInstalledModels);
    $("btn-clear-jobs").addEventListener("click", clearFinishedJobs);
    $("btn-job-details").addEventListener("click", () => openHubModal("transfers"));
    $("btn-cancel-job").addEventListener("click", () => cancelJob(state.activeJobId || state.bannerJobId));
    $("btn-retry-job").addEventListener("click", () => retryJob(state.bannerJobId));
    $("btn-dismiss-job").addEventListener("click", () => {
      state.bannerJobId = null;
      $("job-banner").classList.add("hidden");
    });

    $("btn-starter-smollm").addEventListener("click", () =>
      startDownloadJob({ catalog_id: "smollm2-135m-q8_0", auto_convert: true, auto_load: true })
    );
    $("btn-starter-micro").addEventListener("click", generateMicroLlm);
    $("btn-hub-micro").addEventListener("click", generateMicroLlm);

    $("model-switcher").addEventListener("change", (e) => {
      if (e.target.value) loadModel(e.target.value);
    });

    $("btn-toggle-sidebar").addEventListener("click", () => {
      const shell = $("app-shell");
      if (window.innerWidth <= 780) {
        shell.classList.toggle("sidebar-open-mobile");
      } else {
        shell.classList.toggle("sidebar-collapsed");
      }
    });

    $("btn-toggle-inspector").addEventListener("click", () => toggleInspectorTab("telemetry"));
    $("btn-open-params").addEventListener("click", () => toggleInspectorTab("params"));

    document.querySelectorAll(".inspector-tabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        setInspectorTab(btn.getAttribute("data-tab") || "telemetry");
      });
    });

    document.querySelectorAll("[data-hub-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchHubTab(btn.getAttribute("data-hub-tab")));
    });

    document.querySelectorAll(".preset-row .chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $("param-system").value = chip.getAttribute("data-preset") || "";
      });
    });

    $("btn-reset-snn").addEventListener("click", async () => {
      await fetch("/api/chat/reset", { method: "POST" }).catch(() => {});
      state.rasterCols = [];
      $("raster-state-badge").textContent = "Idle";
      $("raster-state-badge").className = "badge";
      $("raster-caption").textContent = "Idle — send a message to observe live LIF spikes.";
      $("m-tok-s").textContent = "0.0 tok/s";
      $("m-ttft").textContent = "-- ms";
      $("m-spike-rate").textContent = "0.0%";
      $("m-sparsity").textContent = "0.0%";
      $("m-skipped").textContent = "0";
      $("m-addsubs").textContent = "0";
      $("layer-bars").innerHTML = `<p class="tiny muted">No active forward pass yet.</p>`;
      drawRaster();
      notify({ severity: "info", title: "SNN membrane state reset" });
    });

    $("btn-stop").addEventListener("click", async () => {
      await fetch("/api/chat/stop", { method: "POST" }).catch(() => {});
      $("status-line").textContent = "Stopping...";
    });

    $("composer-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const input = $("composer-input");
      const val = input.value;
      input.value = "";
      input.style.height = "auto";
      sendUserPrompt(val);
    });

    $("composer-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        $("composer-form").requestSubmit();
      }
    });
    $("composer-input").addEventListener("input", (e) => {
      e.target.style.height = "auto";
      e.target.style.height = `${Math.min(160, e.target.scrollHeight)}px`;
    });

    $("conv-search").addEventListener("input", (e) => {
      renderConversationList(e.target.value);
      refreshConversations(e.target.value);
    });

    async function triggerExport(fmt) {
      if (!state.activeConvId) {
        notify({ severity: "warning", title: "No conversation selected", detail: "Open or start a chat before exporting." });
        return;
      }
      const url = `/api/conversations/${encodeURIComponent(state.activeConvId)}/export?format=${fmt}`;
      if (window.InferentAndroid && typeof window.InferentAndroid.saveExport === "function") {
        try {
          const resp = await fetch(url);
          const content = await resp.text();
          const ext = fmt === "md" ? "md" : "json";
          const savedPath = window.InferentAndroid.saveExport(`inferent-chat-${state.activeConvId}.${ext}`, content);
          notify({ severity: "success", title: "Export saved", detail: savedPath });
        } catch (e) {
          notify({ severity: "error", title: "Export failed", detail: e.message });
        }
        return;
      }
      window.open(url, "_blank");
    }

    $("btn-export-md").addEventListener("click", () => triggerExport("md"));
    $("btn-export-json").addEventListener("click", () => triggerExport("json"));

    $("btn-hf-resolve").addEventListener("click", async () => {
      const repo = $("hf-repo-input").value.trim();
      if (!repo) return;
      const box = $("hf-results");
      box.innerHTML = `<span class="tiny muted">Resolving ${escapeHtml(repo)}...</span>`;
      try {
        const res = await apiJson(`/api/hf/resolve?repo=${encodeURIComponent(repo)}`);
        box.innerHTML = "";
        if (res.gated) {
          box.innerHTML += `<div class="badge badge-warn">Gated repository — requires Hugging Face access approval</div>`;
        }
        if (!res.files || res.files.length === 0) {
          box.innerHTML += `<p class="tiny muted">No .gguf files found in ${escapeHtml(res.repo)}.</p>`;
          return;
        }
        const wrap = document.createElement("div");
        wrap.className = "table-wrap";
        const tbl = document.createElement("table");
        tbl.className = "console-table";
        tbl.innerHTML = `<thead><tr><th>File</th><th>Size</th><th>LFS SHA-256</th><th style="text-align:right">Action</th></tr></thead><tbody></tbody>`;
        const tb = tbl.querySelector("tbody");
        for (const f of res.files) {
          const tr = document.createElement("tr");
          const shaBadge = f.sha256
            ? `<span class="badge badge-ok" title="${escapeHtml(f.sha256)}">${escapeHtml(f.sha256.slice(0, 12))}...</span>`
            : `<span class="badge badge-warn">None</span>`;
          tr.innerHTML = `
            <td class="mono tiny"><strong>${escapeHtml(f.filename)}</strong></td>
            <td class="mono tiny col-nowrap">${fmtBytes(f.size_bytes)}</td>
            <td class="col-nowrap">${shaBadge}</td>
            <td class="col-nowrap" style="text-align:right"><button class="btn btn-secondary btn-sm" type="button">${mi("download")}<span>Download &amp; Convert</span></button></td>
          `;
          tr.querySelector("button").addEventListener("click", () => {
            startDownloadJob({
              url: f.download_url,
              filename: f.filename,
              expected_sha256: f.sha256 || undefined,
              auto_convert: true,
              auto_load: true,
            });
          });
          tb.appendChild(tr);
        }
        wrap.appendChild(tbl);
        box.appendChild(wrap);
      } catch (e) {
        box.innerHTML = `<span class="tiny badge badge-danger">${escapeHtml(e.message)}</span>`;
      }
    });

    $("btn-direct-download").addEventListener("click", () => {
      const url = $("direct-url-input").value.trim();
      if (!url) return;
      startDownloadJob({ url, auto_convert: true, auto_load: true });
    });

    $("btn-import-upload").addEventListener("click", async () => {
      const fileInput = $("import-file-input");
      const file = fileInput.files && fileInput.files[0];
      if (!file) {
        notify({ severity: "warning", title: "No file selected", detail: "Select a .gguf checkpoint file first." });
        return;
      }
      try {
        const buf = await file.arrayBuffer();
        const res = await fetch("/api/models/import", {
          method: "POST",
          headers: {
            "Content-Type": "application/octet-stream",
            "X-Filename": file.name,
          },
          body: buf,
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        notify({ severity: "success", title: `Imported ${file.name}`, detail: "Ready to verify or convert to 1.58-bit SNN." });
        await refreshModelsAndCatalog();
        switchHubTab("local");
      } catch (e) {
        notify({ severity: "error", title: "Import failed", detail: e.message });
      }
    });

    // View NSSegmentedControl (Chat | Split | Artifact)
    document.querySelectorAll("#view-segmented .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        setWorkspaceView(btn.getAttribute("data-view-mode") || "chat");
      });
    });

    // Floating Dark Glass HUD NSPanel Detach / Close / Drag
    const detachBtn = $("btn-detach-hud");
    if (detachBtn) {
      detachBtn.addEventListener("click", () => setHudFloating(!hudFloating));
    }
    const hudClose = $("btn-hud-close");
    if (hudClose) {
      hudClose.addEventListener("click", () => {
        if (hudFloating) {
          setHudFloating(false);
        } else {
          closeInspector();
        }
      });
    }
    const hudBar = $("hud-titlebar");
    if (hudBar) {
      hudBar.addEventListener("pointerdown", (e) => {
        if (!hudFloating || e.target.closest("button")) return;
        const insp = $("inspector");
        if (!insp) return;
        const rect = insp.getBoundingClientRect();
        const offX = e.clientX - rect.left;
        const offY = e.clientY - rect.top;
        const onMove = (ev) => {
          const left = Math.max(8, Math.min(window.innerWidth - rect.width - 8, ev.clientX - offX));
          const top = Math.max(8, Math.min(window.innerHeight - 60, ev.clientY - offY));
          insp.style.left = `${left}px`;
          insp.style.top = `${top}px`;
          insp.style.right = "auto";
        };
        const onUp = () => {
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
      });
    }

    // Horizontal Sub-Splitter Drag (Parchment Workbench <-> CRT Oscilloscope)
    const hSplit = $("workbench-h-splitter");
    if (hSplit) {
      hSplit.addEventListener("pointerdown", (e) => {
        const col = $("workbench-col");
        const wb = $("artifact-workbench");
        if (!col || !wb) return;
        e.preventDefault();
        const colRect = col.getBoundingClientRect();
        const onMove = (ev) => {
          const relY = Math.max(160, Math.min(colRect.height - 180, ev.clientY - colRect.top));
          const pct = (relY / Math.max(1, colRect.height)) * 100;
          wb.style.flex = `0 0 ${pct.toFixed(1)}%`;
        };
        const onUp = () => {
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
      });
    }

    // Workbench Copy Button
    const wbCopy = $("btn-workbench-copy");
    if (wbCopy) {
      wbCopy.addEventListener("click", async () => {
        const txt = state.workbenchArtifact?.rawText || $("workbench-canvas")?.innerText || "";
        if (!txt) return;
        try {
          await navigator.clipboard.writeText(txt);
          notify({ severity: "info", title: "Artifact copied to clipboard" });
        } catch (_) {}
      });
    }

    // NSTokenField Context Pills
    const modelPill = $("token-model-pill");
    if (modelPill) {
      modelPill.addEventListener("click", () => openHubModal("local"));
    }
    const modePill = $("token-mode-pill");
    if (modePill) {
      modePill.addEventListener("click", () => {
        const sel = $("param-snn-mode");
        if (!sel) return;
        sel.value = sel.value === "strict" ? "hybrid" : "strict";
        sel.dispatchEvent(new Event("change"));
        syncWorkbenchContextChrome();
      });
    }
    $("param-snn-mode")?.addEventListener("change", syncWorkbenchContextChrome);

    // NSStepper Micro-Adjusters (▲ / ▼)
    document.querySelectorAll(".ns-stepper").forEach((wrap) => {
      const targetId = wrap.getAttribute("data-stepper-for");
      wrap.querySelectorAll("button[data-dir]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const inp = $(targetId);
          if (!inp) return;
          const dir = Number(btn.getAttribute("data-dir") || 1);
          const step = Number(inp.step || 1);
          const min = inp.min !== "" ? Number(inp.min) : -Infinity;
          const max = inp.max !== "" ? Number(inp.max) : Infinity;
          const cur = Number(inp.value || 0);
          const next = Math.max(min, Math.min(max, Number((cur + dir * step).toFixed(4))));
          inp.value = String(next);
          inp.dispatchEvent(new Event("input", { bubbles: true }));
          inp.dispatchEvent(new Event("change", { bubbles: true }));
          if (targetId === "param-vth") drawRaster();
        });
      });
    });

    // Window Focus/Blur Aqua Graphite Desaturation
    window.addEventListener("blur", () => document.documentElement.classList.add("window-inactive"));
    window.addEventListener("focus", () => document.documentElement.classList.remove("window-inactive"));

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (state.notifPanelOpen) {
          setNotifPanelOpen(false);
        } else if (state.streaming) {
          fetch("/api/chat/stop", { method: "POST" }).catch(() => {});
        } else if (hasOpenModal()) {
          closeModals();
        } else if (isInspectorOpen()) {
          closeInspector();
        }
      } else if ((e.ctrlKey || e.metaKey) && e.altKey && e.key.toLowerCase() === "i") {
        e.preventDefault();
        if (!isInspectorOpen()) {
          openInspector("params");
          setHudFloating(true);
        } else {
          setHudFloating(!hudFloating);
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        $("conv-search").focus();
      } else if ((e.ctrlKey || e.metaKey) && e.key === "/") {
        e.preventDefault();
        setNotifPanelOpen(false);
        $("shortcuts-modal").classList.toggle("hidden");
      }
    });
  }

  window.addEventListener("pagehide", () => {
    if (state.jobsEventSource) {
      state.jobsEventSource.close();
      state.jobsEventSource = null;
    }
    if (state.jobsPollTimer) {
      clearInterval(state.jobsPollTimer);
      state.jobsPollTimer = null;
    }
  });

  async function boot() {
    initTheme();
    loadStoredNotifications();
    bindEvents();
    renderNotificationCenter();
    drawRaster();
    await Promise.all([
      refreshHealthAndSystem(),
      refreshModelsAndCatalog(),
      refreshConversations(),
      refreshJobs(true),
    ]);
    if (state.jobs.some((j) => j.status === "running" || j.status === "queued")) {
      connectJobsStream();
    }
    if ("serviceWorker" in navigator && !navigator.webdriver) {
      window.addEventListener("load", () => {
        navigator.serviceWorker.register("/sw.js").catch(() => {});
      }, { once: true });
    }
  }

  boot();
})();
