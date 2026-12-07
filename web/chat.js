const state = {
  messages: [],
  turns: [],
  busy: false,
  workbench: null,
  sessionId: "",
  projectId: "",
  lastResult: null,
  documents: [],
};

const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `请求失败（${response.status}）`);
  return data;
}

function post(path, payload) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

function supportLabel(support) {
  return { source: "有来源", inference: "推断", unverified: "未验证" }[support] || support;
}

function auditLabel(audit) {
  const map = {
    supported: "核查通过",
    uncertain: "需复核",
    unsupported: "核查未通过",
    unavailable: "未核查",
    mock: "演示",
    unchecked: "待核查",
    ok: "已完成",
  };
  return map[audit] || audit || "未知";
}

function supportCounts(claims) {
  const counts = { source: 0, inference: 0, unverified: 0 };
  (claims || []).forEach((claim) => {
    if (counts[claim.support] !== undefined) counts[claim.support] += 1;
  });
  return counts;
}

async function loadStatus() {
  const node = $("llm-status");
  try {
    const data = await api("/api/llm-status");
    if (data.mock) {
      node.textContent = "演示模式 · 未调用真实模型";
      node.className = "badge warn";
    } else {
      node.textContent = `${data.provider || "模型"} · ${data.model}`;
      node.className = "badge ok";
    }
  } catch (error) {
    node.textContent = "模型状态未知";
    node.className = "badge";
  }
}

function sourceCount() {
  const value = $("sources").value.trim();
  if (!value) return 0;
  return value.split(/\n\s*\n/).filter((part) => part.trim()).length;
}

function sourceChars() {
  return $("sources").value.trim().length;
}

function refreshSources() {
  $("source-count").textContent = `${sourceChars().toLocaleString()} 字 · ${sourceCount()} 段`;
}

function documentMeta(doc) {
  const parts = [];
  if (doc.pages) parts.push(`${doc.pages} 页`);
  parts.push(`${Number(doc.chars || 0).toLocaleString()} 字`);
  if (doc.chunk_count) parts.push(`${doc.chunk_count} 块`);
  return parts.join(" · ");
}

function renderDocuments() {
  const list = $("document-list");
  list.innerHTML = "";
  $("doc-count").textContent = `${state.documents.length} 份`;
  if (!state.documents.length) {
    list.appendChild(el("li", "empty-doc", "资料库为空，上传 PDF 或文档后会按页保存在项目里。"));
    return;
  }
  state.documents.forEach((doc) => {
    const item = el("li");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = !!doc.mounted;
    checkbox.title = doc.mounted ? "已挂载到当前研究" : "挂载到当前研究";
    checkbox.addEventListener("change", () => toggleDocument(doc, checkbox));
    item.appendChild(checkbox);
    item.appendChild(el("span", "doc-name", doc.name));
    item.appendChild(el("span", "doc-meta", documentMeta(doc)));
    list.appendChild(item);
  });
}

async function loadDocuments() {
  if (!state.sessionId) {
    state.documents = [];
    renderDocuments();
    return;
  }
  try {
    const data = await api(
      `/api/workbench/documents?session_id=${encodeURIComponent(state.sessionId)}`
    );
    state.documents = data.documents || [];
  } catch (error) {
    state.documents = [];
    $("library-hint").textContent = `资料库加载失败：${error.message}`;
  }
  renderDocuments();
}

async function toggleDocument(doc, checkbox) {
  const mount = checkbox.checked;
  checkbox.disabled = true;
  try {
    const data = await post(
      mount ? "/api/workbench/documents/mount" : "/api/workbench/documents/unmount",
      { session_id: state.sessionId, document_id: doc.id }
    );
    const mountedIds = new Set((data.documents || []).map((item) => item.id));
    state.documents.forEach((item) => {
      item.mounted = mountedIds.has(item.id);
    });
    renderDocuments();
    $("library-hint").textContent = mount
      ? `已挂载 ${doc.name}，下次提问会作为上下文`
      : `已卸载 ${doc.name}`;
  } catch (error) {
    checkbox.checked = !mount;
    checkbox.disabled = false;
    $("library-hint").textContent = error.message;
  }
}

function emptyState() {
  const wrap = el("div", "empty");
  wrap.appendChild(el("h2", null, "把研究回答拆成可核查的断言"));
  wrap.appendChild(
    el("p", null, "附加资料后提问。回答、依据和待验证问题会随研究会话保存。")
  );
  wrap.appendChild(
    el("p", "empty-hint", "示例：这段摘要里哪些结论有数据支持，哪些只是作者推断？")
  );
  return wrap;
}

function userMessage(text) {
  const wrap = el("div", "msg user");
  wrap.appendChild(el("div", "label", "你"));
  wrap.appendChild(el("div", "bubble", text));
  return wrap;
}

function pendingMessage() {
  const wrap = el("div", "msg assistant pending");
  wrap.appendChild(el("div", "label", "意识切片"));
  wrap.appendChild(el("div", "bubble", "正在生成并逐条核查断言…"));
  return wrap;
}

function assistantMessage(data, turn) {
  const wrap = el("div", "msg assistant");
  wrap.appendChild(el("div", "label", "意识切片"));
  wrap.appendChild(el("div", "bubble", data.answer));

  const counts = supportCounts(data.claims);
  const row = el("div", "meta-row");
  row.appendChild(el("span", "pill source", `有来源 ${counts.source}`));
  row.appendChild(el("span", "pill inference", `推断 ${counts.inference}`));
  row.appendChild(el("span", "pill unverified", `未验证 ${counts.unverified}`));
  if (data.meta && data.meta.mock) row.appendChild(el("span", "pill", "演示模式"));
  if (data.meta && data.meta.audit === "unavailable") {
    row.appendChild(el("span", "pill bad", "核查不可用"));
  }
  const contextLoss = data.meta && data.meta.context_loss;
  if (contextLoss && contextLoss.saved_chars > 0) {
    const pill = el(
      "span",
      "pill",
      `上下文流失 · 节省 ${Number(contextLoss.saved_chars).toLocaleString()} 字`
    );
    pill.title =
      `过期 ${contextLoss.history_trimmed || 0} 轮 · ` +
      `重复问答 ${contextLoss.history_deduped || 0} 轮 · ` +
      `整段去重 ${contextLoss.source_deduped || 0} 段 · ` +
      `重复句 ${contextLoss.sentence_deduped || 0} 句`;
    row.appendChild(pill);
  }
  wrap.appendChild(row);

  const loss = data.meta && data.meta.self_loss;
  if (loss && loss.hit) {
    const bar = el("div", "self-loss");
    const saved = Number(loss.saved_chars || 0).toLocaleString();
    bar.appendChild(
      el("span", "pill", `自流失命中 · 跳过 1 次模型调用（约 ${saved} 字）`)
    );
    if (turn) {
      const button = el("button", "ghost mini", "重新生成");
      button.type = "button";
      button.addEventListener("click", () => regenerate(turn, button));
      bar.appendChild(button);
    }
    wrap.appendChild(bar);
  }
  return wrap;
}

function renderMessages() {
  const box = $("messages");
  box.innerHTML = "";
  if (!state.turns.length) box.appendChild(emptyState());
  state.turns.forEach((turn) => {
    box.appendChild(userMessage(turn.user));
    if (turn.assistant) box.appendChild(assistantMessage(turn.assistant, turn));
    else if (turn.pending) box.appendChild(pendingMessage());
    if (turn.error) box.appendChild(el("div", "error", turn.error));
  });
  box.scrollTop = box.scrollHeight;
}

function renderTrace(data) {
  const counts = supportCounts(data.claims);
  $("count-source").textContent = String(counts.source);
  $("count-inference").textContent = String(counts.inference);
  $("count-unverified").textContent = String(counts.unverified);

  const meta = data.meta || {};
  const sourceIndex = new Map(
    (meta.source_index || []).map((item) => [item.id, item])
  );
  let baseMeta = meta.mock
    ? "演示模式"
    : `${meta.model || "模型"} · 核查${auditLabel(meta.audit)}`;
  const tools = meta.tools_used || [];
  if (tools.length) baseMeta += ` · 工具 ${tools.map((item) => item.id).join(" ")}`;
  else if (meta.tool_plan === "unavailable") baseMeta += " · 数学工具不可用";
  else if (meta.tool_plan === "failed") baseMeta += " · 数学工具执行失败";
  $("trace-meta").textContent = meta.source_warning
    ? `${baseMeta} · ${meta.source_warning}`
    : baseMeta;

  const claimsBox = $("claims");
  claimsBox.innerHTML = "";
  const claims = data.claims || [];
  if (!claims.length) claimsBox.appendChild(el("p", "placeholder", "本轮没有提取到断言。"));
  claims.forEach((claim) => {
    const card = el("div", `claim ${claim.support}`);
    card.appendChild(el("p", null, claim.text));
    const tags = el("div", "tags");
    tags.appendChild(el("span", `pill ${claim.support}`, supportLabel(claim.support)));
    const confText =
      claim.confidence > 0 ? `置信 ${Math.round(claim.confidence * 100)}%` : "置信未评估";
    tags.appendChild(el("span", "pill", confText));
    if (claim.audit) {
      tags.appendChild(
        el("span", claim.audit === "unsupported" ? "pill bad" : "pill", auditLabel(claim.audit))
      );
    }
    if (claim.source_ids && claim.source_ids.length) {
      const labels = claim.source_ids.map((id) => {
        const info = sourceIndex.get(id);
        return info && info.page ? `${id} · p.${info.page}` : id;
      });
      const pill = el("span", "pill", labels.join(" "));
      const documents = claim.source_ids
        .map((id) => (sourceIndex.get(id) || {}).document)
        .filter(Boolean);
      if (documents.length) pill.title = Array.from(new Set(documents)).join("、");
      tags.appendChild(pill);
    }
    if (claim.tool_ids && claim.tool_ids.length) {
      tags.appendChild(el("span", "pill", `工具 ${claim.tool_ids.join(" ")}`));
    }
    card.appendChild(tags);
    claimsBox.appendChild(card);
  });

  const questionBox = $("questions");
  questionBox.innerHTML = "";
  const questions = data.open_questions || [];
  if (!questions.length) questionBox.appendChild(el("li", "placeholder", "暂无。"));
  else questions.forEach((question) => questionBox.appendChild(el("li", null, question)));
}

function resetTrace() {
  $("count-source").textContent = "0";
  $("count-inference").textContent = "0";
  $("count-unverified").textContent = "0";
  $("trace-meta").textContent = "等待提问";
  $("claims").innerHTML = "";
  $("claims").appendChild(el("p", "placeholder", "发送问题后显示。"));
  $("questions").innerHTML = "";
  $("questions").appendChild(el("li", "placeholder", "暂无。"));
}

function renderProjectOptions() {
  const select = $("project-select");
  select.innerHTML = "";
  (state.workbench.projects || []).forEach((project) => {
    const option = el("option", null, project.name);
    option.value = project.id;
    select.appendChild(option);
  });
  select.value = state.projectId;
}

function renderSessionOptions(project) {
  const select = $("session-select");
  select.innerHTML = "";
  (project.sessions || []).forEach((session) => {
    const option = el("option", null, `${session.title} · ${session.message_count} 条`);
    option.value = session.id;
    select.appendChild(option);
  });
}

async function loadSession(sessionId) {
  if (!sessionId) return;
  const data = await api(`/api/workbench/session?id=${encodeURIComponent(sessionId)}`);
  state.sessionId = sessionId;
  state.projectId = data.project_id;
  state.messages = [];
  state.turns = [];
  state.lastResult = null;

  let currentTurn = null;
  data.messages.forEach((message) => {
    state.messages.push({ role: message.role, content: message.content });
    if (message.role === "user") {
      currentTurn = { user: message.content, assistant: null, pending: false, error: null };
      state.turns.push(currentTurn);
    } else {
      const result = message.result || {
        answer: message.content,
        claims: [],
        open_questions: [],
        meta: {},
      };
      if (currentTurn) currentTurn.assistant = result;
      state.lastResult = result;
    }
  });

  $("sources").value = data.sources || "";
  $("project-select").value = data.project_id;
  $("session-select").value = sessionId;
  $("export-session").disabled = false;
  $("save-status").textContent = `已恢复 · ${data.messages.length} 条消息`;
  $("sources-hint").textContent = "资料随研究会话保存在本地，并作为模型上下文";
  refreshSources();
  await loadDocuments();
  renderMessages();
  if (state.lastResult) renderTrace(state.lastResult);
  else resetTrace();
}

async function applyWorkbench(data, preferredSessionId) {
  state.workbench = data;
  const project =
    data.projects.find((item) => item.sessions.some((session) => session.id === preferredSessionId)) ||
    data.projects.find((item) => item.id === state.projectId) ||
    data.projects[0];
  if (!project) throw new Error("没有可用研究项目");
  state.projectId = project.id;
  renderProjectOptions();
  renderSessionOptions(project);

  const sessionId = project.sessions.some((session) => session.id === preferredSessionId)
    ? preferredSessionId
    : (project.sessions[0] || {}).id;
  if (sessionId) await loadSession(sessionId);
  else await createSession(project.id, "首个研究");
}

async function refreshWorkbench(preferredSessionId) {
  const data = await api("/api/workbench");
  await applyWorkbench(data, preferredSessionId || data.current_session_id);
}

async function createSession(projectId, title) {
  const session = await post("/api/workbench/session", { project_id: projectId, title });
  await refreshWorkbench(session.id);
}

async function loadDemo() {
  try {
    const session = await post("/api/workbench/demo", {});
    await refreshWorkbench(session.id);
    $("save-status").textContent = "已载入示例";
  } catch (error) {
    $("save-status").textContent = error.message;
  }
}

async function createProject() {
  const name = window.prompt("新项目名称", "新研究项目");
  if (name === null || !name.trim()) return;
  try {
    const project = await post("/api/workbench/project", { name });
    await createSession(project.id, "首个研究");
  } catch (error) {
    $("save-status").textContent = error.message;
  }
}

async function send() {
  if (state.busy) return;
  const input = $("input");
  const text = input.value.trim();
  if (!text) return;

  input.value = "";
  state.busy = true;
  $("send").disabled = true;
  state.messages.push({ role: "user", content: text });
  const turn = { user: text, assistant: null, pending: true, error: null };
  state.turns.push(turn);
  renderMessages();

  try {
    const data = await post("/api/chat", {
      messages: state.messages,
      sources: $("sources").value,
      session_id: state.sessionId || undefined,
    });
    turn.pending = false;
    turn.assistant = data;
    state.lastResult = data;
    state.messages.push({ role: "assistant", content: data.answer });
    if (data.session_id) state.sessionId = data.session_id;
    $("save-status").textContent = state.sessionId
      ? `已保存 · ${new Date().toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" })}`
      : "本次未持久化";
    renderMessages();
    renderTrace(data);
  } catch (error) {
    turn.pending = false;
    turn.error = error.message || "请求失败";
    renderMessages();
  } finally {
    state.busy = false;
    $("send").disabled = false;
  }
}

async function regenerate(turn, button) {
  if (state.busy || !turn) return;
  state.busy = true;
  $("send").disabled = true;
  if (button) button.disabled = true;
  turn.pending = true;
  turn.assistant = null;
  turn.error = null;
  renderMessages();
  state.messages.push({ role: "user", content: turn.user });
  try {
    const data = await post("/api/chat", {
      messages: state.messages,
      sources: $("sources").value,
      session_id: state.sessionId || undefined,
      force_regenerate: true,
    });
    turn.pending = false;
    turn.assistant = data;
    state.lastResult = data;
    state.messages.push({ role: "assistant", content: data.answer });
    $("save-status").textContent = "已重新生成并保存";
    renderMessages();
    renderTrace(data);
  } catch (error) {
    turn.pending = false;
    turn.error = error.message || "重新生成失败";
    renderMessages();
  } finally {
    state.busy = false;
    $("send").disabled = false;
  }
}

$("send").addEventListener("click", send);
$("input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    send();
  }
});
function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const bytes = new Uint8Array(reader.result);
      let binary = "";
      const chunk = 0x8000;
      for (let i = 0; i < bytes.length; i += chunk) {
        binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
      }
      resolve(btoa(binary));
    };
    reader.onerror = () => reject(new Error("读取文件失败"));
    reader.readAsArrayBuffer(file);
  });
}

$("source-file").addEventListener("change", async (event) => {
  const files = Array.from(event.target.files || []);
  event.target.value = "";
  if (!files.length || !state.sessionId) return;
  for (const file of files) {
    if (file.size > 10 * 1024 * 1024) {
      $("sources-hint").textContent = `${file.name} 超过 10MB 上限`;
      continue;
    }
    $("sources-hint").textContent = `正在导入 ${file.name}…`;
    try {
      const data = await post("/api/workbench/sources/import", {
        session_id: state.sessionId,
        filename: file.name,
        data_base64: await fileToBase64(file),
      });
      $("sources").value = data.sources || "";
      refreshSources();
      $("sources-hint").textContent = `已导入 ${data.filename} · 共 ${data.chars.toLocaleString()} 字`;
    } catch (error) {
      $("sources-hint").textContent = `${file.name} 导入失败：${error.message}`;
    }
  }
});

$("document-file").addEventListener("change", async (event) => {
  const files = Array.from(event.target.files || []);
  event.target.value = "";
  if (!files.length || !state.sessionId) return;
  for (const file of files) {
    if (file.size > 10 * 1024 * 1024) {
      $("library-hint").textContent = `${file.name} 超过 10MB 上限`;
      continue;
    }
    $("library-hint").textContent = `正在解析 ${file.name}…`;
    try {
      const doc = await post("/api/workbench/documents/import", {
        project_id: state.projectId,
        session_id: state.sessionId,
        filename: file.name,
        data_base64: await fileToBase64(file),
      });
      const pageText = doc.pages ? ` · ${doc.pages} 页` : "";
      const overlap = doc.overlap;
      const overlapText =
        overlap && overlap.overlap_ratio > 0
          ? ` · 与已有资料重复 ${Math.round(overlap.overlap_ratio * 100)}%`
          : "";
      $("library-hint").textContent =
        `已导入 ${doc.name}${pageText}${overlapText} · ${Number(doc.chars || 0).toLocaleString()} 字`;
    } catch (error) {
      $("library-hint").textContent = `${file.name} 导入失败：${error.message}`;
    }
  }
  await loadDocuments();
});

$("sources").addEventListener("input", refreshSources);
$("apply-sources").addEventListener("click", async () => {
  refreshSources();
  if (!state.sessionId) return;
  try {
    await post("/api/workbench/session/update", {
      session_id: state.sessionId,
      sources: $("sources").value,
    });
    $("sources-hint").textContent = `资料已保存 · ${sourceCount()} 段`;
  } catch (error) {
    $("sources-hint").textContent = error.message;
  }
});
$("project-select").addEventListener("change", async (event) => {
  const project = state.workbench.projects.find((item) => item.id === event.target.value);
  if (!project) return;
  state.projectId = project.id;
  renderSessionOptions(project);
  if (project.sessions.length) await loadSession(project.sessions[0].id);
  else await createSession(project.id, "首个研究");
});
$("session-select").addEventListener("change", (event) => loadSession(event.target.value));
$("load-demo").addEventListener("click", loadDemo);
$("new-project").addEventListener("click", createProject);
$("new-session").addEventListener("click", () => {
  const title = window.prompt("研究主题", "新研究");
  if (title !== null) createSession(state.projectId, title).catch((error) => {
    $("save-status").textContent = error.message;
  });
});
$("export-session").addEventListener("click", () => {
  if (state.sessionId) {
    window.open(`/workbench/export?id=${encodeURIComponent(state.sessionId)}`, "_blank");
  }
});

loadStatus();
refreshSources();
refreshWorkbench().catch((error) => {
  $("save-status").textContent = `研究保存不可用：${error.message}`;
  renderMessages();
  resetTrace();
});
