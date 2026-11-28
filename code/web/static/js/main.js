  // Presets definition (offline fallback and seed)
  let PRESET_DATA = {
    merchant: {
      npc_name: "Торговец редкостями / Вальтер",
      distance: 3.0,
      npc_health: 100,
      player_health: 100,
      is_player_armed: false,
      is_npc_armed: false,
      in_safe_zone: true,
      npc_courage: 0.2,
      npc_aggression: 0.1,
      npc_sociability: 0.8,
      reputation: 0.5,
      utterance: "Здравствуйте! У вас есть интересные товары на продажу?"
    },
    guard: {
      npc_name: "Городской стражник / Лидия",
      distance: 3.0,
      npc_health: 100,
      player_health: 100,
      is_player_armed: false,
      is_npc_armed: true,
      in_safe_zone: true,
      npc_courage: 0.85,
      npc_aggression: 0.4,
      npc_sociability: 0.5,
      reputation: 0.0,
      utterance: "Приветствую, служивый. Как обстановка в городе?"
    },
    boss: {
      npc_name: "Дерзкий главарь / Барон",
      distance: 2.0,
      npc_health: 100,
      player_health: 100,
      is_player_armed: false,
      is_npc_armed: false,
      in_safe_zone: false,
      npc_courage: 0.95,
      npc_aggression: 0.85,
      npc_sociability: 0.3,
      reputation: -0.3,
      utterance: "Ты кто такой, чтобы указывать мне в этом районе?"
    },
    bandit: {
      npc_name: "Налетчик из подворотни / Шрам",
      distance: 4.0,
      npc_health: 100,
      player_health: 100,
      is_player_armed: true,
      is_npc_armed: true,
      in_safe_zone: false,
      npc_courage: 0.7,
      npc_aggression: 0.9,
      npc_sociability: 0.1,
      reputation: -0.8,
      utterance: "Отдай все деньги или я тебя прирежу!"
    },
    civilian: {
      npc_name: "Мирный горожанин / Томас",
      distance: 3.0,
      npc_health: 100,
      player_health: 100,
      is_player_armed: false,
      is_npc_armed: false,
      in_safe_zone: true,
      npc_courage: 0.5,
      npc_aggression: 0.2,
      npc_sociability: 0.6,
      reputation: 0.0,
      utterance: "Добрый день, не подскажете, где здесь таверна?"
    }
  };

  // Slider numerical binding
  function setupSlider(id, formatFn) {
    const input = document.getElementById(id);
    const display = document.getElementById("val_" + id);
    if (!input || !display) return;
    const update = () => {
      display.textContent = formatFn(input.value);
    };
    input.addEventListener("input", update);
    update();
  }

  setupSlider("distance", val => parseFloat(val).toFixed(1) + " м");
  setupSlider("npc_health", val => parseInt(val) + "%");
  setupSlider("player_health", val => parseInt(val) + "%");
  setupSlider("npc_courage", val => parseFloat(val).toFixed(2));
  setupSlider("npc_aggression", val => parseFloat(val).toFixed(2));
  setupSlider("npc_sociability", val => parseFloat(val).toFixed(2));
  setupSlider("reputation", val => (parseFloat(val) > 0 ? "+" : "") + parseFloat(val).toFixed(2));

  // Clear active preset highlight when user manually modifies any control
  function clearActivePresets() {
    document.querySelectorAll(".btn-preset").forEach(btn => btn.classList.remove("active"));
  }

  const controlIds = [
    "distance", "npc_health", "player_health", "is_player_armed",
    "in_safe_zone", "is_npc_armed", "npc_courage", "npc_aggression",
    "npc_sociability", "reputation", "npc_name"
  ];

  controlIds.forEach(id => {
    const elem = document.getElementById(id);
    if (elem) {
      elem.addEventListener("change", clearActivePresets);
      if (elem.type === "range" || elem.type === "text") {
        elem.addEventListener("input", clearActivePresets);
      }
    }
  });

  // Defensive global state initialization for voice recorder integration
  window.NIRVoiceRecorder = window.NIRVoiceRecorder || {
    isVoiceInput: false,
    lastAsrLatencyMs: null,
  };

  // Utterance manual input handler: clears active preset and resets voice ASR timing
  const utteranceInputEl = document.getElementById("utterance");
  if (utteranceInputEl) {
    const handleUtteranceChange = () => {
      clearActivePresets();
      if (!utteranceInputEl._fromVoiceRecorder) {
        if (window.NIRVoiceRecorder) {
          window.NIRVoiceRecorder.isVoiceInput = false;
          window.NIRVoiceRecorder.lastAsrLatencyMs = null;
        }
        const asrContainer = document.getElementById("timing-asr-container");
        if (asrContainer) {
          asrContainer.style.display = "none";
        }
      }
    };
    utteranceInputEl.addEventListener("input", handleUtteranceChange);
    utteranceInputEl.addEventListener("change", handleUtteranceChange);
  }

  // Preset buttons handler
  function applyPreset(key) {
    const data = PRESET_DATA[key];
    if (!data) return;

    if (window.NIRVoiceRecorder) {
      window.NIRVoiceRecorder.isVoiceInput = false;
      window.NIRVoiceRecorder.lastAsrLatencyMs = null;
    }
    const asrContainer = document.getElementById("timing-asr-container");
    if (asrContainer) {
      asrContainer.style.display = "none";
    }

    document.querySelectorAll(".btn-preset").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.preset === key);
    });

    if (data.npc_name !== undefined) document.getElementById("npc_name").value = data.npc_name;
    if (data.distance !== undefined) document.getElementById("distance").value = data.distance;
    if (data.npc_health !== undefined) document.getElementById("npc_health").value = data.npc_health;
    if (data.player_health !== undefined) document.getElementById("player_health").value = data.player_health;
    if (data.is_player_armed !== undefined) document.getElementById("is_player_armed").checked = data.is_player_armed;
    if (data.is_npc_armed !== undefined) document.getElementById("is_npc_armed").checked = data.is_npc_armed;
    if (data.in_safe_zone !== undefined) document.getElementById("in_safe_zone").checked = data.in_safe_zone;
    if (data.npc_courage !== undefined) document.getElementById("npc_courage").value = data.npc_courage;
    if (data.npc_aggression !== undefined) document.getElementById("npc_aggression").value = data.npc_aggression;
    if (data.npc_sociability !== undefined) document.getElementById("npc_sociability").value = data.npc_sociability;
    if (data.reputation !== undefined) document.getElementById("reputation").value = data.reputation;
    if (data.sample_utterance || data.utterance) {
      document.getElementById("utterance").value = data.sample_utterance || data.utterance;
    }

    // Trigger update of slider displays without clearing active preset
    ["distance", "npc_health", "player_health", "npc_courage", "npc_aggression", "npc_sociability", "reputation"].forEach(id => {
      const el = document.getElementById(id);
      const disp = document.getElementById("val_" + id);
      if (el && disp) {
        if (id === "distance") disp.textContent = parseFloat(el.value).toFixed(1) + " м";
        else if (id === "npc_health" || id === "player_health") disp.textContent = parseInt(el.value) + "%";
        else if (id === "reputation") disp.textContent = (parseFloat(el.value) > 0 ? "+" : "") + parseFloat(el.value).toFixed(2);
        else disp.textContent = parseFloat(el.value).toFixed(2);
      }
    });

    executePrediction();
  }

  document.querySelectorAll(".btn-preset").forEach(btn => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  function showError(msg) {
    const banner = document.getElementById("error-banner");
    if (banner) {
      banner.textContent = msg;
      banner.style.display = "block";
    }
  }

  function hideError() {
    const banner = document.getElementById("error-banner");
    if (banner) {
      banner.style.display = "none";
      banner.textContent = "";
    }
  }

  // Calculate Request
  async function executePrediction() {
    hideError();
    const utteranceInput = document.getElementById("utterance");
    const utterance = utteranceInput.value.trim();

    if (!utterance) {
      utteranceInput.classList.add("input-error");
      utteranceInput.focus();
      showError("Пожалуйста, введите реплику игрока (поле обязательно для заполнения).");
      return;
    }
    utteranceInput.classList.remove("input-error");

    const payload = {
      utterance: utterance,
      npc_name: document.getElementById("npc_name").value.trim() || "Городской стражник / Лидия",
      distance: parseFloat(document.getElementById("distance").value),
      npc_health: parseFloat(document.getElementById("npc_health").value),
      player_health: parseFloat(document.getElementById("player_health").value),
      is_player_armed: document.getElementById("is_player_armed").checked,
      is_npc_armed: document.getElementById("is_npc_armed").checked,
      in_safe_zone: document.getElementById("in_safe_zone").checked,
      npc_courage: parseFloat(document.getElementById("npc_courage").value),
      npc_aggression: parseFloat(document.getElementById("npc_aggression").value),
      npc_sociability: parseFloat(document.getElementById("npc_sociability").value),
      reputation: parseFloat(document.getElementById("reputation").value)
    };

    const btn = document.getElementById("btn-predict");
    btn.disabled = true;
    btn.innerHTML = '<span>⏳ Выполняется расчет...</span><span class="calc-shortcut">Подождите...</span>';
    btn.style.opacity = "0.7";

    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      if (!resp.ok) {
        let msg = "Неизвестная ошибка сервера";
        try {
          const err = await resp.json();
          if (typeof err.detail === "string") {
            msg = err.detail;
          } else if (Array.isArray(err.detail)) {
            msg = err.detail.map(d => {
              const loc = d.loc && d.loc.length > 1 ? d.loc.slice(1).join(".") + ": " : "";
              return loc + (d.msg || JSON.stringify(d));
            }).join("\n");
          } else if (err.message) {
            msg = err.message;
          }
        } catch (_) {}
        showError("Ошибка расчета:\n" + msg);
        return;
      }

      const data = await resp.json();
      renderResults(data);
    } catch (e) {
      console.error(e);
      showError("Не удалось связаться с сервером API. Проверьте, что сервер запущен.");
    } finally {
      btn.disabled = false;
      btn.innerHTML = '<span>▶ Рассчитать решение NPC</span><span class="calc-shortcut">Ctrl + Enter</span>';
      btn.style.opacity = "1";
    }
  }

  // Render response to DOM
  function renderResults(data) {
    // 1. Timings: Honest latency breakdown
    const nluMs = Number(data.timings_ms && data.timings_ms.nlu_latency !== undefined ? data.timings_ms.nlu_latency : 0);
    const ddmMs = Number(data.timings_ms && data.timings_ms.ddm_latency !== undefined ? data.timings_ms.ddm_latency : 0);

    document.getElementById("timing-nlu").textContent = nluMs + " мс";
    document.getElementById("timing-ddm").textContent = ddmMs + " мс";

    const isVoice = Boolean(window.NIRVoiceRecorder && window.NIRVoiceRecorder.isVoiceInput && window.NIRVoiceRecorder.lastAsrLatencyMs != null);
    let totalMs = 0;

    const asrContainer = document.getElementById("timing-asr-container");
    const asrSpan = document.getElementById("timing-asr");

    if (isVoice) {
      // Voice input: Всего = ASR_ms + NLU_ms + DDM_ms
      const asrMs = Number(window.NIRVoiceRecorder.lastAsrLatencyMs) || 0;
      totalMs = asrMs + nluMs + ddmMs;
      if (asrContainer && asrSpan) {
        asrSpan.textContent = asrMs + " мс";
        asrContainer.style.display = "inline-flex";
      }
    } else {
      // Text input: Всего = NLU_ms + DDM_ms
      totalMs = nluMs + ddmMs;
      if (asrContainer) {
        asrContainer.style.display = "none";
      }
    }

    const totalFormatted = Number.isInteger(totalMs) ? totalMs : parseFloat(totalMs.toFixed(2));
    document.getElementById("timing-total").textContent = totalFormatted + " мс";

    // 2. NLU Block & DROP Status Card
    const nlu = data.nlu;
    const isDrop = Boolean(nlu.is_drop);

    // Fallback notice (shown only when fallback triggered without DROP card)
    const fallbackBanner = document.getElementById("fallback-notice");
    fallbackBanner.style.display = (data.is_fallback && !isDrop) ? "flex" : "none";

    // Prominent DROP Warning Card handling
    const dropCard = document.getElementById("drop-alert-card");
    if (dropCard) {
      if (isDrop) {
        dropCard.style.display = "flex";
        const reasonEl = document.getElementById("drop-alert-reason");
        if (reasonEl) reasonEl.textContent = nlu.status_label || "Низкая уверенность / малый отрыв от второго класса";

        const speakerEl = document.getElementById("drop-npc-speaker");
        if (speakerEl) speakerEl.textContent = data.npc_name || "Реакция NPC";

        const quoteEl = document.getElementById("drop-npc-quote");
        const replyText = data.npc_reply || nlu.npc_reply || "Чего ты там бубнишь? Говори нормально.";
        if (quoteEl) quoteEl.textContent = `«${replyText}»`;
      } else {
        dropCard.style.display = "none";
      }
    }

    const intentBadge = document.getElementById("badge-intent");
    const intentUpper = (nlu.intent || "other").toUpperCase();
    const intentConf = ((nlu.intent_confidence || 0) * 100).toFixed(1);

    if (isDrop) {
      intentBadge.textContent = "DROP (ОТКЛОНЕНО)";
      intentBadge.className = "pill-badge badge-intent-drop";
    } else {
      intentBadge.textContent = `${intentUpper} (${intentConf}%)`;
      intentBadge.className = `pill-badge badge-intent-${(nlu.intent || "other").toLowerCase()}`;
    }

    const sentBadge = document.getElementById("badge-sentiment");
    if (isDrop) {
      sentBadge.textContent = "NONE";
      sentBadge.className = "pill-badge badge-sent-neutral";
    } else {
      const sentUpper = (nlu.sentiment || "neutral").toUpperCase();
      const sentConf = ((nlu.sentiment_confidence || 0) * 100).toFixed(1);
      sentBadge.textContent = `${sentUpper} (${sentConf}%)`;
      sentBadge.className = `pill-badge badge-sent-${(nlu.sentiment || "neutral").toLowerCase()}`;
    }

    document.getElementById("badge-lang").textContent = (nlu.detected_lang || "RU").toUpperCase();
    document.getElementById("val-margin").textContent = (nlu.margin !== undefined ? Number(nlu.margin).toFixed(3) : "—");

    const dropBadge = document.getElementById("drop-status-badge");
    if (isDrop) {
      dropBadge.className = "badge-drop-warn";
      dropBadge.textContent = `⚠️ DROP: Отклонено (OOD / Мусор)`;
    } else {
      const marginPct = ((nlu.margin || 0) * 100).toFixed(1);
      dropBadge.className = "badge-drop-valid";
      dropBadge.textContent = `✅ VALID • Уверенность: ${intentConf}% • Отрыв: ${marginPct}%`;
    }

    // 3. Pipeline Inspector Trace (Sec. 2.6 Live Demo)
    const traceEl = document.getElementById("pipeline-trace-body");
    if (traceEl && data.pipeline_trace) {
      const tr = data.pipeline_trace;
      const topIntents = Object.entries(nlu.intent_probs || {})
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
        .map(([k, v]) => `${k} (${(v * 100).toFixed(1)}%)`)
        .join(" | ") || "—";
      const topSents = Object.entries(nlu.sent_probs || {})
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
        .map(([k, v]) => `${k} (${(v * 100).toFixed(1)}%)`)
        .join(" | ") || "—";
      const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
      traceEl.innerHTML = `
        <div><span style="color:#94a3b8;">[1] Raw Input:</span> ${esc(tr.raw_text)}</div>
        <div><span style="color:#94a3b8;">[2] Normalized:</span> ${esc(tr.normalized_text)}</div>
        <div><span style="color:#94a3b8;">[3] Backbone / Pooling:</span> ${esc(tr.backbone)} (${esc(tr.pooling)})</div>
        <div><span style="color:#94a3b8;">[4] Tokens (${tr.seq_len}/${tr.max_length}):</span> ${esc(JSON.stringify(tr.tokens || []))}</div>
        <div><span style="color:#94a3b8;">[5] input_ids:</span> ${esc(JSON.stringify(tr.input_ids || []))}</div>
        <div><span style="color:#94a3b8;">[6] attention_mask:</span> ${esc(JSON.stringify(tr.attention_mask || []))}</div>
        <div><span style="color:#94a3b8;">[7] Top-3 Intents:</span> ${esc(topIntents)}</div>
        <div><span style="color:#94a3b8;">[8] Top-3 Sentiments:</span> ${esc(topSents)}</div>
        <div><span style="color:#94a3b8;">[9] Gate / Latency:</span> ${esc(nlu.status_label || (isDrop ? "DROP" : "VALID"))} • ${tr.nlu_latency_ms} ms</div>
      `;
    }

    // 4. Trajectory Steps
    const grid = document.getElementById("trajectory-grid");
    grid.innerHTML = "";

    const steps = data.trajectory || [];
    steps.forEach((step, idx) => {
      const card = document.createElement("div");
      card.className = "step-card";

      const pct = Math.round((step.confidence || 0.9) * 100);
      const maskedHtml = step.was_masked
        ? `<div class="step-masked-badge">🛡️ Скорректировано валидатором</div>`
        : "";

      card.innerHTML = `
        <div class="step-idx">
          <span>ШАГ ${step.step}</span>
          <span class="step-duration">⏱ ${step.duration_sec}с</span>
        </div>
        <div class="step-action-name">${step.action_name}</div>
        <div class="step-confidence-bar-bg">
          <div class="step-confidence-bar-fill" style="width: ${pct}%;"></div>
        </div>
        <div style="font-size: 11px; color: var(--accent-cyan); font-family: ui-monospace, monospace;">Уверенность: ${pct}%</div>
        <div class="step-desc">${step.description}</div>
        ${maskedHtml}
      `;
      grid.appendChild(card);
    });
  }

  // Predict button click & keyboard shortcuts
  document.getElementById("btn-predict").addEventListener("click", executePrediction);

  document.getElementById("utterance").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      executePrediction();
    }
  });

  // Dynamic presets fetch and initial calculation on load
  window.addEventListener("DOMContentLoaded", async () => {
    try {
      const res = await fetch("/api/presets");
      if (res.ok) {
        const data = await res.json();
        if (data && data.presets) {
          PRESET_DATA = Object.assign({}, PRESET_DATA, data.presets);
        }
      }
    } catch (_) {
      // Offline fallback: PRESET_DATA already initialized
    }
    executePrediction();
  });
