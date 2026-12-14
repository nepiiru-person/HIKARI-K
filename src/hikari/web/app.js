const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const state = {
  profiles: [],
  profile: null,
  server: {},
  system: {},
  messages: [],
  busy: false,
  agentId: null,
  agentTimer: null,
  tab: "chat",
};

function toast(text, isError = false) {
  const el = $("#toast");
  el.textContent = text;
  el.className = "toast show" + (isError ? " err" : "");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { el.className = "toast"; }, 4200);
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  let data = {};
  try { data = await res.json(); } catch (_) { /* ignore */ }
  if (!res.ok || data.ok === false) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderMarkdown(text) {
  const parts = String(text ?? "").split("```");
  let html = "";
  parts.forEach((part, i) => {
    if (i % 2 === 1) {
      const body = part.replace(/^[a-zA-Z0-9_-]*\n/, "");
      html += `<pre><code>${esc(body)}</code></pre>`;
      return;
    }
    let t = esc(part);
    t = t.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    t = t.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    t = t.replace(/^### (.*)$/gm, "<h3>$1</h3>");
    t = t.replace(/^## (.*)$/gm, "<h3>$1</h3>");
    t = t.replace(/^# (.*)$/gm, "<h3>$1</h3>");
    t = t.replace(/^\s*[-*] (.*)$/gm, "• $1");
    t = t.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noreferrer">$1</a>');
    t = t.replace(/\n/g, "<br>");
    html += t;
  });
  return html;
}

function fmtGb(n) { return n == null ? "—" : `${Number(n).toFixed(2)} GB`; }
function fmtMb(n) { return n == null ? "—" : `${Math.round(n)} MB`; }

function profileByName(name) { return state.profiles.find((p) => p.name === name); }

function renderProfiles() {
  const sel = $("#profile");
  sel.innerHTML = "";
  for (const p of state.profiles) {
    const opt = document.createElement("option");
    opt.value = p.name;
    opt.disabled = !p.available;
    opt.textContent = `${p.available ? "" : "✕ "}${p.name} · ${p.quant || "?"} · ${p.ctx.toLocaleString()} ctx`;
    sel.appendChild(opt);
  }
  const saved = localStorage.getItem("hikari.profile");
  const first = state.profiles.find((p) => p.available && p.name === "qwen35-4b")
    || state.profiles.find((p) => p.available);
  const chosen = state.profiles.find((p) => p.name === saved && p.available) || first;
  if (chosen) sel.value = chosen.name;
  state.profile = chosen?.name || (state.profiles[0]?.name ?? "qwen35-4b");
  renderContexts();
  updateProfileNote();
}

function renderContexts() {
  const p = profileByName($("#profile").value) || profileByName(state.profile);
  const sel = $("#ctx");
  sel.innerHTML = "";
  if (!p) return;
  const presets = [8192, 32768, 65536, 98304, 131072, 163840, 196608, 262144]
    .filter((n) => n <= p.ctx);
  if (!presets.includes(p.ctx)) presets.push(p.ctx);
  const saved = Number(localStorage.getItem("hikari.ctx"));
  const preferred = presets.includes(saved) ? saved : p.ctx;
  for (const n of [...new Set(presets)].sort((a, b) => a - b)) {
    const opt = document.createElement("option");
    opt.value = String(n);
    opt.textContent = `${n.toLocaleString()} tokens`;
    if (n === preferred) opt.selected = true;
    sel.appendChild(opt);
  }
}

function updateProfileNote() {
  const p = profileByName($("#profile").value);
  if (!p) return;
  const avail = p.available ? "" : "（モデル未取得のため起動不可）";
  $("#server-note").textContent = `${p.quant || ""} · ${p.size_gb ? p.size_gb.toFixed(2) + "GB" : ""} · ${p.license}${avail}\n${p.note || ""}`;
  $("#btn-start").disabled = !p.available || !!state.server.running;
  $("#chat-caption").textContent = `${p.name} · ${$("#ctx").value?.replace(/\B(?=(\d{3})+(?!\d))/g, ",")} ctx`;
}

async function startServer() {
  const p = profileByName($("#profile").value);
  if (!p) return;
  const ctx = Number($("#ctx").value);
  localStorage.setItem("hikari.profile", p.name);
  localStorage.setItem("hikari.ctx", String(ctx));
  $("#btn-start").disabled = true;
  setDot("busy", "起動中…");
  try {
    await api("/api/server/start", {
      method: "POST",
      body: JSON.stringify({ profile: p.name, ctx }),
    });
    toast(`${p.name} を起動しています（ctx ${ctx.toLocaleString()}）`);
    await waitForServer(90);
  } catch (e) {
    setDot("err", "起動失敗");
    toast(e.message, true);
    $("#server-note").textContent = e.message;
  }
  refreshStatus();
}

async function waitForServer(seconds) {
  for (let i = 0; i < seconds; i++) {
    await new Promise((r) => setTimeout(r, 1000));
    try {
      const d = await api("/api/status");
      if (d.server.running) {
        setDot("on", "稼働中");
        toast("サーバーが起動しました");
        return;
      }
      if (d.server.error) throw new Error(d.server.error);
    } catch (e) {
      if (String(e.message).includes("サーバ")) throw e;
    }
  }
  throw new Error("起動がタイムアウトしました。ログを確認してください。");
}

async function stopServer() {
  try {
    await api("/api/server/stop", { method: "POST", body: "{}" });
    toast("停止しました");
  } catch (e) { toast(e.message, true); }
  refreshStatus();
}

function setDot(kind, text) {
  const dot = $("#status-dot");
  dot.className = "dot" + (kind === "on" ? " on" : kind === "busy" ? " busy" : kind === "err" ? " err" : "");
  $("#status-text").textContent = text;
}

async function refreshStatus() {
  try {
    const d = await api("/api/status");
    state.server = d.server;
    state.system = d.system;
    const s = d.server;
    if (s.starting) {
      setDot("busy", `起動中… ${s.profile || ""}`);
      $("#btn-start").disabled = true;
      $("#btn-stop").disabled = false;
    } else if (s.running) {
      setDot("on", s.managed ? `稼働中 · ${s.profile}` : "外部サーバーに接続");
      $("#btn-start").disabled = true;
      $("#btn-stop").disabled = !s.managed;
    } else {
      setDot("", "サーバー停止中");
      $("#btn-start").disabled = !profileByName($("#profile").value)?.available;
      $("#btn-stop").disabled = true;
    }
    const sys = d.system;
    $("#ram").textContent = `${fmtGb(sys.ram_used_gb)} / ${fmtGb(sys.ram_total_gb)}`;
    const ramPct = sys.ram_pct ?? 0;
    $("#ram-bar").style.width = `${ramPct}%`;
    $("#ram-bar").parentElement.classList.toggle("warn", ramPct > 88);
    const gpu = (sys.gpu || [])[0];
    if (gpu) {
      $("#vram").textContent = `${(gpu.used_mib / 1024).toFixed(2)} / ${(gpu.total_mib / 1024).toFixed(2)} GB`;
      const pct = gpu.used_mib / gpu.total_mib * 100;
      $("#vram-bar").style.width = `${pct}%`;
      $("#vram-bar").parentElement.classList.toggle("warn", pct > 92);
      $("#gpu-util").textContent = `${gpu.util_pct}% · ${gpu.temp_c}°C`;
    } else {
      $("#vram").textContent = "—";
      $("#gpu-util").textContent = "—";
    }
    $("#rss").textContent = sys.server_rss_mb ? fmtMb(sys.server_rss_mb) : "—";
    if (s.running) {
      const p = profileByName(s.profile) || profileByName($("#profile").value);
      if (p) $("#chat-caption").textContent = `${p.name} · ${Number(s.ctx).toLocaleString()} ctx`;
    }
  } catch (_) {
    setDot("err", "GUI API エラー");
  }
}

function addMessage(role, content, meta = "") {
  const empty = $("#chat-empty");
  if (empty) empty.remove();
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;
  const avatar = role === "user" ? "You" : "光";
  wrap.innerHTML = `<div class="avatar">${avatar}</div><div><div class="bubble"></div><div class="msg-meta">${esc(meta)}</div></div>`;
  const bubble = wrap.querySelector(".bubble");
  if (role === "user") bubble.textContent = content;
  else bubble.innerHTML = renderMarkdown(content);
  $("#chat-log").appendChild(wrap);
  scrollChat();
  return wrap;
}

function addTyping() {
  const wrap = document.createElement("div");
  wrap.className = "msg assistant";
  wrap.id = "typing";
  wrap.innerHTML = `<div class="avatar">光</div><div class="bubble"><span class="typing"><i></i><i></i><i></i></span></div>`;
  $("#chat-log").appendChild(wrap);
  scrollChat();
}

function scrollChat() {
  const el = $("#chat-log");
  el.scrollTop = el.scrollHeight;
}

async function sendChat() {
  const input = $("#chat-input");
  const text = input.value.trim();
  if (!text || state.busy) return;
  if (!state.server.running) { toast("先にモデルを起動してください", true); return; }
  state.busy = true;
  $("#btn-send").disabled = true;
  input.value = "";
  autoResize(input);
  state.messages.push({ role: "user", content: text });
  addMessage("user", text);
  addTyping();
  $("#chat-meta").textContent = "生成中…";
  const t0 = performance.now();
  try {
    const payload = {
      messages: [
        { role: "system", content: "You are HIKARI-K, a precise local coding and analysis assistant. Answer in the user's language. Use Markdown code fences for code." },
        ...state.messages,
      ],
      max_tokens: 1024,
      temperature: 0.2,
    };
    const d = await api("/api/chat", { method: "POST", body: JSON.stringify(payload) });
    $("#typing")?.remove();
    const content = d.content || d.reasoning || "(empty)";
    state.messages.push({ role: "assistant", content });
    const meta = `${d.prompt_tokens} prompt + ${d.completion_tokens} tok · ${d.tokens_per_s} tok/s · ${d.elapsed_s}s`;
    addMessage("assistant", content, meta);
    $("#chat-meta").textContent = `${d.tokens_per_s} tok/s · ${((performance.now() - t0) / 1000).toFixed(1)}s`;
  } catch (e) {
    $("#typing")?.remove();
    addMessage("assistant", `エラー: ${e.message}`);
    toast(e.message, true);
    $("#chat-meta").textContent = "";
  } finally {
    state.busy = false;
    $("#btn-send").disabled = false;
    input.focus();
  }
}

function autoResize(el) {
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 180) + "px";
}

function clearChat() {
  state.messages = [];
  $("#chat-log").innerHTML = "";
  const empty = document.createElement("div");
  empty.className = "empty";
  empty.id = "chat-empty";
  empty.innerHTML = `<div class="empty-mark">光</div><h3>HIKARI に話しかける</h3><p>8GB VRAMで動く、ローカル完結の長文エージェント。<br>コード、調査、長文の要約、リポジトリの修正まで。</p>`;
  $("#chat-log").appendChild(empty);
  $("#chat-meta").textContent = "";
}

async function runAgent() {
  const task = $("#agent-task").value.trim();
  const workspace = $("#agent-workspace").value.trim();
  const maxSteps = Number($("#agent-steps").value) || 20;
  if (!task) { toast("タスクを入力してください", true); return; }
  if (!state.server.running) { toast("先にモデルを起動してください", true); return; }
  $("#btn-agent").disabled = true;
  $("#agent-status").textContent = "実行中…";
  $("#agent-log").innerHTML = "";
  try {
    const d = await api("/api/agent/start", {
      method: "POST",
      body: JSON.stringify({ task, workspace, max_steps: maxSteps }),
    });
    state.agentId = d.id;
    toast("エージェントを開始しました");
    pollAgent();
  } catch (e) {
    $("#btn-agent").disabled = false;
    $("#agent-status").textContent = e.message;
    toast(e.message, true);
  }
}

async function pollAgent() {
  clearTimeout(state.agentTimer);
  if (!state.agentId) return;
  try {
    const d = await api(`/api/agent/${state.agentId}`);
    const run = d.run;
    renderAgent(run);
    if (run.status === "running") {
      state.agentTimer = setTimeout(pollAgent, 1200);
    } else {
      $("#btn-agent").disabled = false;
      $("#agent-status").textContent = run.status === "done"
        ? (run.success ? "完了（テスト通過）" : "終了（未完了）")
        : `エラー: ${run.error}`;
    }
  } catch (e) {
    $("#btn-agent").disabled = false;
    $("#agent-status").textContent = e.message;
    toast(e.message, true);
  }
}

function renderAgent(run) {
  const log = $("#agent-log");
  log.innerHTML = "";
  for (const s of run.steps || []) {
    const el = document.createElement("div");
    el.className = "step";
    const args = s.args ? JSON.stringify(s.args) : "";
    el.innerHTML = `<div><span class="tool">[${s.index}] ${esc(s.tool)}</span> <span class="muted">${esc(args).slice(0, 220)}</span></div>
      <div class="obs">${esc((s.observation || "").slice(0, 900))}</div>`;
    log.appendChild(el);
  }
  if (run.status !== "running") {
    const el = document.createElement("div");
    el.className = "step " + (run.success ? "agent-done" : "agent-fail");
    el.innerHTML = `<b>${run.success ? "完了" : "終了"}</b> ${esc(run.summary || run.error || "")}`;
    log.appendChild(el);
  }
  log.scrollTop = log.scrollHeight;
}

async function loadBenchmarks() {
  const grid = $("#bench-grid");
  grid.innerHTML = `<div class="muted">読み込み中…</div>`;
  try {
    const d = await api("/api/benchmarks");
    grid.innerHTML = "";
    for (const c of d.cards || []) {
      const el = document.createElement("div");
      el.className = "bench-card";
      el.innerHTML = `<div class="title">${esc(c.title)}</div><div class="value">${esc(c.value)}</div><div class="detail">${esc(c.detail)}</div>`;
      grid.appendChild(el);
    }
    if (!(d.cards || []).length) grid.innerHTML = `<div class="muted">results/ に結果がありません。</div>`;
  } catch (e) {
    grid.innerHTML = `<div class="muted">${esc(e.message)}</div>`;
  }
}

function switchTab(name) {
  state.tab = name;
  $$(".nav button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab").forEach((s) => s.classList.toggle("active", s.id === `tab-${name}`));
  if (name === "bench") loadBenchmarks();
}

function bind() {
  $("#profile").addEventListener("change", () => {
    state.profile = $("#profile").value;
    renderContexts();
    updateProfileNote();
    localStorage.setItem("hikari.profile", state.profile);
  });
  $("#ctx").addEventListener("change", () => {
    localStorage.setItem("hikari.ctx", $("#ctx").value);
    updateProfileNote();
  });
  $("#btn-start").addEventListener("click", startServer);
  $("#btn-stop").addEventListener("click", stopServer);
  $("#btn-send").addEventListener("click", sendChat);
  $("#btn-clear").addEventListener("click", clearChat);
  $("#btn-refresh-bench").addEventListener("click", loadBenchmarks);
  $("#btn-agent").addEventListener("click", runAgent);
  $("#chat-input").addEventListener("input", (e) => autoResize(e.target));
  $("#chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); }
  });
  $$(".nav button").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  $$(".suggestions button").forEach((b) => b.addEventListener("click", () => {
    $("#chat-input").value = b.dataset.prompt || "";
    sendChat();
  }));
  window.addEventListener("beforeunload", () => clearTimeout(state.agentTimer));
}

async function init() {
  try {
    const d = await api("/api/profiles");
    state.profiles = d.profiles || [];
    renderProfiles();
    bind();
    await refreshStatus();
    setInterval(refreshStatus, 3000);
    loadBenchmarks();
    const about = $("#about-summary");
    about.innerHTML = `<div><span>Qwen3.5-4B / 262k</span><b>24.2 tok/s</b></div>
      <div><span>Ornith 9B / 163k</span><b>30.3 tok/s</b></div>
      <div><span>HumanEval</span><b>76.2%</b></div>
      <div><span>Agentic (7)</span><b>6/7</b></div>
      <div><span>サーバRAM</span><b>1.33 GB</b></div>`;
  } catch (e) {
    toast(e.message, true);
    setDot("err", "GUI起動エラー");
  }
}

document.addEventListener("DOMContentLoaded", init);
