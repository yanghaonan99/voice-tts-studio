const state = {
  speakers: [],
  records: [],
  previewTimer: null,
};

const el = (id) => document.getElementById(id);

async function safeJson(res) {
  const text = await res.text();
  try {
    return JSON.parse(text);
  } catch (_) {
    return { detail: text || `HTTP ${res.status}` };
  }
}

// ---- Worker Config & Speakers ----

async function refreshWorkerConfig() {
  const pill = el("workerStatusPill");
  try {
    const res = await fetch("/api/worker/config");
    const data = await safeJson(res);
    el("workerModeSelect").value = data.mode;
    el("workerUrlInput").value = data.url || "";
    const h = data.health || {};

    pill.className = "status-pill";
    if (h.status === "ok" && data.mode === "remote") {
      pill.classList.add("status-ok");
      pill.textContent = `Colab 已连接 · ${h.gpu}`;
    } else if (h.status === "ok" && data.mode === "mock") {
      pill.classList.add("status-warn");
      pill.textContent = "Mock 本地联调模式（未连 Colab）";
    } else {
      pill.classList.add("status-err");
      pill.textContent = `Worker 未就绪 · ${h.status || "error"}`;
    }
    el("workerDetailText").textContent = h.detail || `GPU: ${h.gpu} | GPT-SoVITS: ${h.gptsovits_ready ? "就绪" : "启动中"} | 队列: ${h.queue_size || 0}`;

    state.speakers = h.speakers || [];
    renderSpeakers();
  } catch (err) {
    pill.className = "status-pill status-err";
    pill.textContent = "本地服务连接异常";
  }
}

function renderSpeakers() {
  const sel = el("speakerSelect");
  const prev = sel.value;
  sel.innerHTML = "";
  if (state.speakers.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "（暂无可用声源，请先完成 01 清洗或连接 Colab）";
    sel.appendChild(opt);
    el("speakerBadgeRow").innerHTML = "";
    el("refSelect").innerHTML = "";
    el("refPromptPreview").textContent = "参考音台词：—";
    return;
  }

  for (const sp of state.speakers) {
    const opt = document.createElement("option");
    opt.value = sp.speaker_id;
    opt.textContent = `${sp.display_name} (${sp.speaker_id})`;
    sel.appendChild(opt);
  }
  const nextSpeaker = state.speakers.some((s) => s.speaker_id === prev) ? prev : state.speakers[0].speaker_id;
  const changed = nextSpeaker !== prev;
  sel.value = nextSpeaker;
  onSpeakerChanged(changed);
}

function onSpeakerChanged(syncLang = true) {
  const sp = state.speakers.find((s) => s.speaker_id === el("speakerSelect").value);
  const badgeRow = el("speakerBadgeRow");
  const refSel = el("refSelect");
  const prevRef = refSel.value;
  refSel.innerHTML = "";
  if (!sp) return;

  const isFinetuned = sp.has_gpt_weights && sp.has_sovits_weights;
  badgeRow.innerHTML = `
    <span class="${isFinetuned ? "tag-ok" : "tag-warn"}">
      ${isFinetuned ? "✅ 已加载专属微调权重" : "⚡ 零样本参考模式（待微调）"}
    </span>
    <span class="sub-tag">${sp.refs.length} 条情绪参考音</span>
  `;

  for (const ref of sp.refs) {
    const opt = document.createElement("option");
    opt.value = ref.ref_id;
    opt.textContent = `${ref.label} (${ref.ref_id})`;
    refSel.appendChild(opt);
  }
  if (!syncLang && sp.refs.some((r) => r.ref_id === prevRef)) {
    refSel.value = prevRef;
  } else if (sp.default_ref_id) {
    refSel.value = sp.default_ref_id;
  }
  onRefChanged();
  if (syncLang) {
    const activeRef = sp.refs.find((r) => r.ref_id === refSel.value) || sp.refs[0];
    const langSel = el("langSelect");
    const targetLang = sp.speaker_id.endsWith("_cn")
      ? "all_zh"
      : (activeRef && activeRef.prompt_lang) || "";
    if (targetLang && [...langSel.options].some((o) => o.value === targetLang)) {
      langSel.value = targetLang;
    }
  }
}

function onRefChanged() {
  const sp = state.speakers.find((s) => s.speaker_id === el("speakerSelect").value);
  const ref = sp ? sp.refs.find((r) => r.ref_id === el("refSelect").value) : null;
  el("refPromptPreview").textContent = ref
    ? `参考音台词（${ref.prompt_lang}）：${ref.prompt_text || "（未填写）"}`
    : "参考音台词：—";
}

el("speakerSelect").addEventListener("change", () => onSpeakerChanged(true));
el("refSelect").addEventListener("change", onRefChanged);
el("refreshSpeakersBtn").addEventListener("click", refreshWorkerConfig);
el("toggleWorkerPanelBtn").addEventListener("click", () => el("workerPanel").classList.toggle("hidden"));

el("saveWorkerBtn").addEventListener("click", async () => {
  const btn = el("saveWorkerBtn");
  btn.disabled = true;
  btn.textContent = "连接中...";
  try {
    await fetch("/api/worker/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: el("workerModeSelect").value,
        url: el("workerUrlInput").value.trim(),
        token: el("workerTokenInput").value.trim(),
      }),
    });
    el("workerTokenInput").value = "";
    await refreshWorkerConfig();
  } finally {
    btn.disabled = false;
    btn.textContent = "保存并刷新声源";
  }
});

// ---- Pronunciation Dictionary ----

async function loadPronDict() {
  const res = await fetch("/api/pronunciation-dict");
  const dict = await safeJson(res);
  const lines = Object.entries(dict).map(([k, v]) => `${k} = ${v}`);
  el("pronDictText").value = lines.join("\n");
}

el("saveDictBtn").addEventListener("click", async () => {
  const entries = {};
  for (const raw of el("pronDictText").value.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || !line.includes("=")) continue;
    const idx = line.indexOf("=");
    const k = line.slice(0, idx).trim();
    const v = line.slice(idx + 1).trim();
    if (k && v) entries[k] = v;
  }
  const res = await fetch("/api/pronunciation-dict", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ entries }),
  });
  if (res.ok) {
    el("dictStatus").textContent = `✅ 已保存 ${Object.keys(entries).length} 条发音规则！`;
    scheduleTextPreview();
  } else {
    el("dictStatus").textContent = "❌ 保存失败";
  }
});

// ---- Text Preview & Sliders ----

function scheduleTextPreview() {
  clearTimeout(state.previewTimer);
  state.previewTimer = setTimeout(runTextPreview, 200);
}

async function runTextPreview() {
  const text = el("ttsInput").value;
  if (!text.trim()) {
    el("sentenceCountTag").textContent = "0 句";
    el("normalizedPreview").textContent = "输入文字后自动预览读音替换与分段效果…";
    return;
  }
  const res = await fetch("/api/tts/preview-text", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      apply_pronunciation_dict: el("useDictCheck").checked,
    }),
  });
  const data = await safeJson(res);
  const sents = data.sentences || [];
  el("sentenceCountTag").textContent = `${sents.length} 句`;
  el("normalizedPreview").textContent = sents.map((s, i) => `[${i + 1}] ${s}`).join("\n");
}

el("ttsInput").addEventListener("input", scheduleTextPreview);
el("useDictCheck").addEventListener("change", scheduleTextPreview);

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    el("ttsInput").value = chip.dataset.text;
    runTextPreview();
  });
});

function bindSlider(id, labelId, fmt) {
  const s = el(id);
  const l = el(labelId);
  const fn = () => { l.textContent = fmt(s.value); };
  s.addEventListener("input", fn);
  fn();
}
bindSlider("speedSlider", "speedVal", (v) => `${Number(v).toFixed(2)}x`);
bindSlider("pauseSlider", "pauseVal", (v) => `${v} ms`);
bindSlider("tempSlider", "tempVal", (v) => Number(v).toFixed(2));
bindSlider("topkSlider", "topkVal", (v) => v);

// ---- Generate TTS ----

el("generateBtn").addEventListener("click", async () => {
  const speaker_id = el("speakerSelect").value;
  const text = el("ttsInput").value.trim();
  if (!speaker_id) {
    el("genStatus").textContent = "请先选择一个可用声源。";
    return;
  }
  if (!text) {
    el("genStatus").textContent = "请先输入要合成的台词或旁白。";
    return;
  }

  const btn = el("generateBtn");
  btn.disabled = true;
  el("genStatus").textContent = "正在按句合成并进行响度统一后处理，请稍候...";
  try {
    const res = await fetch("/api/tts/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        speaker_id,
        ref_id: el("refSelect").value || null,
        text,
        text_lang: el("langSelect").value,
        speed_factor: Number(el("speedSlider").value),
        sentence_pause_ms: Number(el("pauseSlider").value),
        temperature: Number(el("tempSlider").value),
        top_k: Number(el("topkSlider").value),
        output_format: el("formatSelect").value,
        normalize_loudness: el("loudnormCheck").checked,
        apply_pronunciation_dict: el("useDictCheck").checked,
      }),
    });
    const data = await safeJson(res);
    if (!res.ok) throw new Error(data.detail || "合成失败");
    el("genStatus").textContent = `✅ 生成完成（${data.sentences_count} 句，${data.duration_sec}s，${data.output_format.toUpperCase()}）！`;
    await loadHistory();
    showLatest(data);
  } catch (err) {
    el("genStatus").textContent = `❌ ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

// ---- History ----

async function loadHistory() {
  const res = await fetch("/api/outputs");
  state.records = await safeJson(res);
  renderHistory();
  if (state.records.length > 0 && el("latestBox").classList.contains("hidden")) {
    showLatest(state.records[0]);
  }
}

function showLatest(rec) {
  el("latestBox").classList.remove("hidden");
  el("latestMeta").textContent = `${rec.speaker_name} · ${rec.ref_id} · ${rec.duration_sec}s · ${rec.output_format.toUpperCase()}`;
  el("latestAudio").src = `${rec.audio_url}?t=${Date.now()}`;
  el("downloadAudioLink").href = rec.audio_url;
  el("downloadAudioLink").download = `${rec.speaker_id}_${rec.job_id}.${rec.output_format}`;
}

function renderHistory() {
  const container = el("historyList");
  if (!Array.isArray(state.records) || state.records.length === 0) {
    container.innerHTML = `<div class="empty-tip">生成后的语音会保存在这里，随时回放或下载。</div>`;
    return;
  }
  container.innerHTML = "";
  for (const rec of state.records) {
    const card = document.createElement("div");
    card.className = "history-card";
    const preview = rec.raw_text.length > 48 ? `${rec.raw_text.slice(0, 48)}…` : rec.raw_text;
    card.innerHTML = `
      <div class="card-top">
        <span class="card-title">${escapeHtml(rec.speaker_name)} · ${escapeHtml(rec.ref_id)} (${rec.worker_mode === "remote" ? "GPU" : "Mock"})</span>
        <button class="icon-del" title="删除">✕</button>
      </div>
      <div class="card-text">${escapeHtml(preview)}</div>
      <div class="card-meta">${rec.duration_sec}s · ${rec.output_format.toUpperCase()} · ${rec.created_at}</div>
    `;
    card.addEventListener("click", () => {
      showLatest(rec);
      el("latestAudio").play().catch(() => {});
    });
    card.querySelector(".icon-del").addEventListener("click", async (e) => {
      e.stopPropagation();
      await fetch(`/api/outputs/${rec.job_id}`, { method: "DELETE" });
      await loadHistory();
    });
    container.appendChild(card);
  }
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (m) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[m]));
}

// Init
refreshWorkerConfig();
loadPronDict();
loadHistory();
