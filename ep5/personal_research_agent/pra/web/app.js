"use strict";

const $ = id => document.getElementById(id);
const dateInput = $("date");
const message = $("message");
const reportDialog = document.querySelector("dialog");
let day;
let busy = false;
let mode = "auto";
const modeButtons = document.querySelectorAll("[data-mode]");

function isOffline() {
  return !day || day.mode === "offline" || mode === "offline";
}

function renderMode() {
  const locked = day.mode === "offline";
  if (locked) mode = "offline";
  if (mode === "hybrid" && !day.cloud_model) mode = "auto";
  for (const button of modeButtons) {
    button.hidden = locked && button.dataset.mode !== "offline";
    button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
  }
  $("cloud-hint").hidden = locked || !!day.cloud_model;
  $("mode-hint").textContent = {
    auto: "本机模型按需向 arXiv 或" + day.web_provider + "发送检索词，在本机整理资料。",
    offline: locked ? "服务以离线模式运行，只使用本机资料。" : "只使用本机资料，关闭联网检索和云端调用。",
    hybrid: "本机检索 arXiv 或" + day.web_provider + "并核对来源。仅将检索词和搜到的公开资料交给 " + day.cloud_model + " 整理。"
  }[mode];
  if (day.integrations?.feishu_auto && !isOffline()) {
    const target = day.integrations.feishu_targets.find(t => t.key === day.integrations.feishu_auto);
    $("mode-hint").textContent += " 新笔记自动同步至飞书" + target.label + "。";
  }
  $("search-hint").textContent = mode === "hybrid"
    ? "将上方主题提交给 arXiv，并由云端模型根据该主题和公开资料辅助整理。"
    : "将上方主题提交给 arXiv，结果在本机整理。";
  $("search-form").hidden = isOffline() || $("results").hidden;
  $("fetch").hidden = isOffline() || day.pool_size > 0 || !!day.pool_error;
}

for (const button of modeButtons) {
  button.onclick = () => {
    if (busy || button.disabled || !day || day.mode === "offline") return;
    mode = button.dataset.mode;
    try {
      // Preserve an explicit offline choice on reload. Hybrid requires a new opt-in after reload.
      if (mode === "offline") sessionStorage.setItem("pra:offline", "1");
      else sessionStorage.removeItem("pra:offline");
    } catch { /* The current mode still applies until the page is reloaded. */ }
    render();
    updateControls();
  };
}

function element(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

function button(label, handler) {
  const node = element("button", label, "small");
  node.onclick = handler;
  return node;
}

function empty(title, detail) {
  const node = element("div", "", "empty");
  node.append(element("strong", title), detail);
  return node;
}

function isoDate(d) {
  // A calendar day belongs to the user's timezone, even close to midnight.
  return [d.getFullYear().toString().padStart(4, "0"),
    String(d.getMonth() + 1).padStart(2, "0"), String(d.getDate()).padStart(2, "0")].join("-");
}

function renderNotes() {
  const topic = $("topic").value;
  const notes = day.notes.filter(note => !topic || note.topic === topic);
  $("count").textContent = notes.length;
  $("notes").replaceChildren(...notes.map(note => {
    const node = element("article", "", "panel note");
    node.id = "note-" + note.id;
    node.tabIndex = -1;
    const meta = element("div", "", "row");
    meta.append(element("span", note.topic, "tag"), element("code", note.id));
    node.append(meta, element("p", note.text));
    return node;
  }));
  if (!notes.length) {
    $("notes").append(topic ? empty("这个主题没有当日笔记", "切换主题或日期，查看其他记录。")
      : empty("这一天还没有笔记", "试试输入「帮我记一下，今天的实验发现……」"));
  }
}

function renderPaper(pick, short = false) {
  const card = element("article", "", "pick");
  const title = element("h3", pick.title);
  if (pick.url) {
    try {
      const url = new URL(pick.url);
      if (url.protocol === "https:" && !url.username && !url.password) {
        const link = element("a", pick.title + " ↗");
        link.href = url.href;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        title.replaceChildren(link);
      }
    } catch {
      // An invalid source still has a readable, plain-text title.
    }
  }
  card.append(title);
  if (!short) {
    card.append(element("span", pick.id, "quiet"), element("p", pick.reason));
    if (pick.question) card.append(element("p", pick.question, "question"));
  }
  return card;
}

function renderPick(pick) {
  const card = renderPaper(pick);
  const controls = element("div", "", "row");
  const noteButton = button("笔记 " + pick.note_id, () => {
    $("topic").value = "";
    renderNotes();
    $("note-" + pick.note_id)?.focus();
  });
  noteButton.disabled = !day.notes.some(n => n.id === pick.note_id);
  const read = day.read_ids.includes(pick.id);
  const readButton = button(read ? "已读 ✓" : "标为已读", () => act("read", pick.id));
  readButton.disabled = read;
  controls.append(noteButton, readButton);
  card.append(controls);
  return card;
}

function selectedFeishu() {
  return day?.integrations?.feishu_targets?.find(item => item.key === $("feishu-target").value);
}

function renderFeishuSelection() {
  const fixed = selectedFeishu();
  $("feishu-link").hidden = !!fixed;
  $("feishu-description").textContent = fixed
    ? fixed.status + (fixed.writable ? " · 同步时有权限的协作者可以查看笔记全文。" : " · 只读")
    : "链接仅用于本次读取。要同步笔记，请先在终端配置固定目标。";
  $("sync-feishu").hidden = isOffline() || !fixed?.writable || !day.notes.length;
  $("read-feishu").textContent = $("feishu-question").value.trim() ? "读取并提问" : "读取内容";
}

function renderIntegrations() {
  const services = day.integrations;
  $("integrations").hidden = !services;
  if (!services) return;
  const {wechat, feishu, time, papers = []} = services;
  const locked = day.mode === "offline";
  const ready = [wechat, feishu].filter(Boolean).length;
  $("integration-status").textContent = locked ? "服务已离线"
    : ["未配置", wechat ? "已配置微信" : "已配置飞书", "均已配置"][ready];
  $("wechat-status").textContent = services.wechat_status || (wechat ? "已配置" : "未配置");
  $("feishu-status").textContent = services.feishu_status || (feishu ? "已配置" : "未配置");
  const channel = services.wechat_channel || "ClawBot";
  const isBot = channel.startsWith("ClawBot");
  $("wechat-info").textContent = (wechat && time ? "每日 " + time + " 推送。" : "")
    + (isBot ? "通过微信 " + channel + " 私聊接收。" : "通过 Server酱 Turbo 服务号接收。")
    + "仅发送日期、论文标题和 arXiv 链接，最多两篇。"
    + (wechat ? "当天缺少候选时自动获取。" : "");
  const windowHint = $("wechat-window");
  windowHint.hidden = !isBot || locked;
  const pendingToday = services.wechat_pending && day.date === isoDate(new Date());
  windowHint.textContent = "微信仅允许在你发消息后 24 小时内回复。"
    + (services.wechat_session === "binding" ? "请按配置指南核对绑定并重启服务。"
      : services.wechat_session === "ready" ? "已取得私聊上下文，送达以微信为准。"
      : pendingToday ? "请私聊发送 /help，今天内会自动补发。"
      : wechat ? "目前没有可用会话，请先私聊发送 /help。" : "绑定后请先私聊发送 /help。");
  $("wechat-setup").hidden = locked || wechat;
  $("feishu-setup").hidden = locked || feishu;
  $("feishu-panel").hidden = !feishu || isOffline();
  if (feishu) {
    const targets = services.feishu_targets;
    const auto = targets.find(item => item.key === services.feishu_auto);
    $("feishu-mode").textContent = services.feishu_identity + " · "
      + (auto ? "新笔记自动同步至" + auto.label : "未开启自动同步");
    const selector = $("feishu-target");
    const previous = selector.value;
    selector.replaceChildren(...targets.map(t => new Option(t.label, t.key)), new Option("粘贴链接 · 只读", "link"));
    if (previous === "link" || targets.some(t => t.key === previous)) selector.value = previous;
    else if (auto) selector.value = auto.key;
    renderFeishuSelection();
  }
  $("integration-guide").hidden = locked;
  $("integration-offline").hidden = !isOffline();
  $("integration-offline").textContent = locked ? "服务已关闭所有联网操作。"
    : "本页已关闭手动推送和同步。网页模式不影响服务端定时任务。";
  $("wechat-papers").replaceChildren(...papers.map(paper => element("li", paper.title)));
  $("wechat-papers").hidden = !wechat || !papers.length || services.wechat_sent === true;
  $("push-wechat").hidden = isOffline() || $("wechat-papers").hidden;
  if (!feishu) $("sync-feishu").hidden = true;
}

function render() {
  renderMode();
  renderIntegrations();
  const filter = $("topic");
  const old = filter.value;
  filter.replaceChildren(new Option("全部主题", ""),
    ...day.topics.map(topic => new Option(topic, topic)));
  if (day.topics.includes(old)) filter.value = old;
  renderNotes();

  $("model").textContent = "本地 · " + day.model;
  $("model").title = day.model;
  $("model").classList.add("ready");
  $("workspace").textContent = "本地工作区 · " + day.workspace;
  const research = day.research;
  $("research").hidden = !research?.results?.length;
  $("research-count").textContent = (research?.results?.length || 0) + " 条来源";
  $("research-topic").textContent = research?.topic || "";
  $("research-results").replaceChildren(...(research?.results || []).map(paper => renderPaper(paper)));
  $("pool").textContent = day.pool_error ? "候选文件异常" : day.pool_size + " 篇候选";
  $("picks").replaceChildren(...day.picks.map(renderPick));
  if (day.pool_error) {
    $("picks").append(empty("请检查论文候选", day.pool_error));
  } else if (!day.picks.length) {
    const hint = !day.notes.length ? "先记下一个研究问题，助手会据此筛选论文。"
      : day.pool_size ? "从当天的笔记出发，最多推荐两篇相关论文。"
      : isOffline() ? "请在本地添加当天的论文候选。"
      : day.pool_exists ? "当天候选文件为空，可重新联网获取。"
      : "可联网获取 arXiv 候选，或在本地添加当天的论文文件。";
    $("picks").append(empty("暂无推荐", hint));
  }
  $("fetch").title = "联网获取最近提交到 arXiv 的论文，保存到 " + day.date;
  $("recommend").hidden = !!day.picks.length || !day.pool_size;
  $("open").hidden = !day.report;
  $("open").textContent = day.report_stale ? "更新并阅读 →" : "阅读简报 →";
  $("report").querySelector("span").textContent = day.report ? "更新简报" : "生成简报";
  $("preview").textContent = day.report_stale ? "笔记或论文有变化，阅读时会更新简报。"
    : day.report
    ? day.report.split("\n").find(line => line.trim() && !line.startsWith("#")) || "已生成当日简报。"
    : "生成后，在这里回顾当日进展、推荐阅读和下一步计划。";
}

function openReport() {
  // Parse only the report's block structure. Never treat its text as HTML.
  const lines = day.report.split("\n").filter(line => line.trim());
  $("document").replaceChildren(...lines.map(line => {
    const heading = line.match(/^(#{1,3})\s+(.+)$/);
    if (heading) return element("h" + heading[1].length, heading[2]);
    return element("p", line.replace(/^- \[ \] /, "☐ ").replace(/^- /, "• "));
  }));
  reportDialog.showModal();
  reportDialog.scrollTop = 0;
}

function updateControls() {
  for (const node of document.querySelectorAll("button:not(dialog button), select, textarea, input")) {
    if (node.closest(".pick")) continue;
    node.disabled = busy || (!day && !node.closest(".date-nav") && node.id !== "refresh");
  }
  // Keep paper-specific read and citation states independent of the busy indicator.
  $("picks").inert = busy || !day;
  $("today").disabled = busy || dateInput.value === isoDate(new Date());
  const draft = message.value.trim();
  const prefixOnly = [...document.querySelectorAll("[data-prefix]")].some(b => b.dataset.prefix === draft);
  $("send").disabled = busy || !day || !draft || prefixOnly;
  $("recommend").disabled = busy || !day?.notes.length;
  $("search-submit").disabled = busy || isOffline() || !$("search-topic").value.trim();
  $("fetch").disabled = busy || isOffline();
  for (const action of ["push-wechat", "sync-feishu"]) {
    $(action).disabled = busy || isOffline() || $(action).hidden;
  }
  $("read-feishu").disabled = busy || isOffline() || !day?.integrations?.feishu ||
    (!selectedFeishu() && !$("feishu-link").value.trim());
  $("mode-hybrid").disabled = busy || !day?.cloud_model || day.mode === "offline";
  $("mode-auto").disabled = busy || !day || day.mode === "offline";
}

async function request(url, options = {}) {
  const controller = new AbortController();
  const limit = options.method === "POST" ? 180 : 15;
  const timeout = setTimeout(() => controller.abort(), limit * 1000);
  try {
    const response = await fetch(url, {cache: "no-store", signal: controller.signal, ...options});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "本机服务返回错误。");
    return data;
  } catch (err) {
    if (controller.signal.aborted) {
      throw new Error("等待已超过 " + limit + " 秒。本机任务可能仍在处理，请先刷新查看结果，避免重复提交。");
    }
    if (err instanceof TypeError || err instanceof SyntaxError) {
      throw new Error("无法连接本机助手。请检查服务和端口。Windows 用 .\\research.cmd web 启动，macOS / Linux 用 ./research web 启动。");
    }
    throw err;
  } finally {
    clearTimeout(timeout);
  }
}

const loading = {
  ask: "助手正在处理消息…",
  search: "正在检索 arXiv 论文…",
  recommend: "正在比对笔记和论文摘要…",
  report: "正在整理研究简报…",
  read: "正在保存已读状态…",
  fetch: "正在从 arXiv 获取论文…",
  "push-wechat": "正在提交微信推送…",
  "sync-feishu": "正在同步到选定的飞书资源…",
  "read-feishu": "正在从飞书读取资料…"
};

// Keep one completed exchange per day in this tab, separate from the research archive.
function sessionKey() {
  return JSON.stringify(["pra:reply", day.workspace_id, day.date]);
}

function showReply(question, result = {}) {
  const papers = result.results || [];
  $("reply").hidden = false;
  $("question").hidden = !question;
  $("question").textContent = question;
  $("answer").textContent = result.answer || "";
  $("results").hidden = !result.topic;
  $("results").replaceChildren(...papers.map(paper => renderPaper(paper, true)));
  if (result.topic && !papers.length && !result.answer) {
    $("results").append(element("p", "没有匹配的论文。可以缩短主题，或试试英文关键词。", "quiet"));
  }
  $("search-form").hidden = isOffline() || !result.topic;
  $("search-topic").value = result.topic || "";
  $("trace").open = false;
  $("trace").hidden = !result.trace?.length;
  $("trace").querySelector("ol").replaceChildren(...(result.trace || []).map(s => element("li", s)));
}

function restoreReply() {
  $("reply").hidden = true;
  try {
    const item = JSON.parse(sessionStorage.getItem(sessionKey()));
    if (item) showReply(item.question, item.result);
  } catch {
    // Storage may be disabled in a private browsing session.
    $("reply").hidden = true;
  }
}

// Progress is advisory. Stop polling as soon as the POST settles, even if a GET is pending.
function watchProgress(id) {
  const controller = new AbortController();
  const list = $("steps");
  async function poll() {
    try {
      const response = await fetch("/api/progress?id=" + encodeURIComponent(id), {
        cache: "no-store", signal: controller.signal
      });
      if (response.ok) {
        const {steps} = await response.json();
        if (!controller.signal.aborted && Array.isArray(steps) && steps.length) {
          list.replaceChildren(...steps.map(step => element("li", step)));
          list.hidden = false;
        }
      }
    } catch { /* The final reply and trace are still available via POST. */ }
    if (!controller.signal.aborted) timer = setTimeout(poll, 1000);
  }
  let timer = setTimeout(poll, 1000);
  return () => {
    clearTimeout(timer);
    controller.abort();
  };
}

async function submitAction(action, date, text) {
  const payload = {action, date, text, workspace_id: day.workspace_id};
  if (action === "push-wechat" || action === "sync-feishu") payload.mode = mode;
  if (action === "read-feishu" || action === "sync-feishu") {
    payload.feishu_target = selectedFeishu()?.key || $("feishu-link").value.trim();
  }
  let stop;
  if (action === "ask" || action === "search" || action === "read-feishu") {
    payload.mode = mode;
    payload.request_id = crypto.randomUUID();
    stop = watchProgress(payload.request_id);
  }
  try {
    return await request("/api/action", {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-PRA": "1"},
      body: JSON.stringify(payload)
    });
  } finally {
    stop?.();
  }
}

async function act(action, text = "") {
  if (busy || !dateInput.value || (isOffline() && ["search", "fetch"].includes(action))) return;
  const date = dateInput.value;
  if (action === "read-feishu" && (isOffline() || $("read-feishu").disabled)) return;
  if (action === "sync-feishu" && !selectedFeishu()?.writable) return;
  if (action === "push-wechat" || action === "sync-feishu") {
    if (isOffline() || $(action).disabled || $(action).hidden || day.date !== date) return;
    const prompt = action === "push-wechat"
      ? "通过 " + day.integrations.wechat_channel + " 向个人微信推送 " + date + " 的 " + day.integrations.papers.length
        + " 篇论文？\n仅发送日期、论文标题和链接。如需重试，请先核对微信，避免重复推送。"
      : "检查 " + date + " 的全部 " + day.notes.length + " 条笔记并同步至飞书" + selectedFeishu().label + "？\n"
        + "将发送所有主题中可同步笔记的编号、日期、主题和完整正文。协作者可能看见全文。\n"
        + "按笔记 ID 新增或更新。多维表格按整表写入，视图筛选不限制范围。";
    if (!window.confirm(prompt)) return;
  }
  busy = true;
  const localDate = new Date(date + "T12:00:00");
  $("date-label").replaceChildren(localDate.toLocaleDateString("zh-CN", {dateStyle: "long"}),
    element("small", localDate.toLocaleDateString("zh-CN", {weekday: "long"})));

  const question = action === "ask" || action === "read-feishu" ? text : action === "search" ? $("question").textContent : "";
  if (action) {
    if (action !== "search") showReply(question);
    $("answer").before($("feedback"));
  } else {
    document.querySelector(".grid").before($("feedback"));
  }
  $("send").querySelector("span").textContent = action === "ask" ? "处理中" : "发送";
  $("steps").replaceChildren();
  $("steps").hidden = true;
  $("progress").hidden = $("feedback").hidden = false;
  $("phase").textContent = loading[action] || "正在加载工作区…";
  $("error").hidden = true;
  const start = performance.now();
  const elapsed = () => { $("elapsed").textContent = "已用 " + Math.floor((performance.now() - start) / 1000) + " 秒"; };
  elapsed();
  const ticker = setInterval(elapsed, 1000);
  if (action) $("feedback").scrollIntoView({block: "nearest"});
  updateControls();

  let reload = !action;
  try {
    if (action) {
      const result = await submitAction(action, date, text);
      reload = true;
      if (action === "ask") message.value = "";
      showReply(question, result);
      if (question && !result.transient) {
        try {
          sessionStorage.setItem(sessionKey(), JSON.stringify({question, result}));
        } catch { /* A full or disabled store should not block the response. */ }
      }
      $("phase").textContent = "正在刷新工作区…";
    }
    const data = await request("/api/day?date=" + encodeURIComponent(date));
    // Respect an explicit server default on first load. A browser choice stays local to this page.
    const workspaceChanged = day?.workspace_id !== data.workspace_id;
    if (workspaceChanged) {
      mode = data.mode || "auto";
      try {
        if (sessionStorage.getItem("pra:offline")) mode = "offline";
      } catch { /* Browser storage may be disabled. */ }
    }
    const changed = day?.date !== date || workspaceChanged;
    if (changed) {
      $("topic").value = "";
      const url = new URL(location.href);
      if (date === isoDate(new Date())) url.searchParams.delete("date");
      else url.searchParams.set("date", date);
      history.replaceState(null, "", url);
    }
    day = data;
    if (changed) restoreReply();
    render();
    $("feedback").hidden = true;
    if (action === "report" && day.report && !day.report_stale) openReport();
    else if (action) $("reply").scrollIntoView({block: "start"});
  } catch (err) {
    if (reload) {
      // Do not show the previous day's content under a new date if GET fails.
      day = null;
      $("notes").replaceChildren();
      $("picks").replaceChildren();
      $("research").hidden = true;
      $("integrations").hidden = true;
      $("model").classList.remove("ready");
      for (const id of ["count", "pool", "preview", "workspace"]) $(id).textContent = "";
    }
    $("error").hidden = false;
    $("error").textContent = (reload && action ? "操作已完成，刷新失败。请重新刷新。 " : "") + err.message;
    $("error").scrollIntoView({block: "nearest"});
  } finally {
    clearInterval(ticker);
    busy = false;
    $("send").querySelector("span").textContent = "发送";
    $("progress").hidden = true;
    updateControls();
  }
}

function setDate(value) {
  if (busy) return;
  dateInput.value = value;
  if (!dateInput.value || !dateInput.validity.valid) dateInput.value = day?.date || isoDate(new Date());
  if (day?.date !== dateInput.value) $("reply").hidden = true;
  act();
}

function move(days) {
  const d = new Date(dateInput.value + "T12:00:00");
  d.setDate(d.getDate() + days);
  setDate(isoDate(d));
}

$("refresh").onclick = () => setDate(dateInput.value);
dateInput.onchange = () => setDate(dateInput.value);
$("previous").onclick = () => move(-1);
$("next").onclick = () => move(1);
$("today").onclick = () => setDate(isoDate(new Date()));
$("topic").onchange = renderNotes;
$("dismiss").onclick = () => {
  $("reply").hidden = true;
  try { sessionStorage.removeItem(sessionKey()); } catch { /* Storage is optional. */ }
};
$("search-topic").oninput = updateControls;
$("search-submit").onclick = () => act("search", $("search-topic").value.trim());
$("report").onclick = () => act("report");
$("recommend").onclick = () => act("recommend");
$("fetch").onclick = () => act("fetch");
$("push-wechat").onclick = () => act("push-wechat");
$("sync-feishu").onclick = () => act("sync-feishu");
$("feishu-target").onchange = () => { renderFeishuSelection(); updateControls(); };
$("feishu-link").oninput = updateControls;
$("feishu-question").oninput = () => { renderFeishuSelection(); updateControls(); };
$("read-feishu").onclick = () => act("read-feishu", $("feishu-question").value.trim());
$("open").onclick = async () => {
  if (busy || !day || day.date !== dateInput.value) return;
  // 另一个标签页、命令行或定时任务可能已修改笔记或生成了新简报。
  const {date, workspace_id} = day;
  await act();
  if (day?.workspace_id !== workspace_id || day.date !== date || !day.report) return;
  if (day.report_stale) await act("report");
  else openReport();
};
$("close").onclick = () => reportDialog.close();
$("download").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([day.report], {type: "text/markdown;charset=utf-8"}));
  link.download = day.date + ".md";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
};

for (const node of document.querySelectorAll("[data-prefix]")) {
  node.onclick = () => {
    for (const opt of document.querySelectorAll("[data-prefix]")) {
      if (message.value.startsWith(opt.dataset.prefix)) message.value = message.value.slice(opt.dataset.prefix.length);
    }
    message.value = node.dataset.prefix + message.value;
    message.focus();
    message.setSelectionRange(message.value.length, message.value.length);
    updateControls();
  };
}
message.oninput = updateControls;
message.onkeydown = event => {
  // Keep the IME candidate-selection keystroke out of the submit path, including Safari.
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  if (!event.repeat && !busy && !$("send").disabled) $("composer").requestSubmit();
};
$("composer").onsubmit = event => {
  event.preventDefault();
  if (!$("send").disabled) act("ask", message.value.trim());
};
setDate(new URLSearchParams(location.search).get("date") || isoDate(new Date()));
