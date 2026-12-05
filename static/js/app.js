(() => {
  "use strict";

  // --- DOM Elements ---
  const segBtns = document.querySelectorAll(".seg-btn");
  const segThumb = document.getElementById("segmentedThumb");
  const tabPanels = document.querySelectorAll(".tab-panel");

  const liveBadge = document.getElementById("liveBadge");
  const liveBadgeText = document.getElementById("liveBadgeText");

  const video = document.getElementById("webcamVideo");
  const staticImg = document.getElementById("staticPreview");
  const canvas = document.getElementById("poseCanvas");
  const ctx = canvas.getContext("2d");

  const cameraOverlay = document.getElementById("cameraOverlay");
  const startWebcamBtn = document.getElementById("startWebcamBtn");
  const trySampleBtn = document.getElementById("trySampleBtn");
  const toggleMonitorBtn = document.getElementById("toggleMonitorBtn");
  const stopWebcamBtn = document.getElementById("stopWebcamBtn");
  const sourceChips = document.querySelectorAll(".source-switch .chip-btn[data-source]");
  const uploadInput = document.getElementById("uploadInput");

  const sampleBar = document.getElementById("sampleBar");
  const sampleList = document.getElementById("sampleList");
  const alignmentHint = document.getElementById("alignmentHint");
  const alignmentText = document.getElementById("alignmentText");
  const inferenceLatency = document.getElementById("inferenceLatency");
  const poseSideLabel = document.getElementById("poseSideLabel");

  // Posture Card
  const confidencePill = document.getElementById("confidencePill");
  const statusIndicator = document.getElementById("statusIndicator");
  const postureTitle = document.getElementById("postureTitle");
  const postureDesc = document.getElementById("postureDesc");
  const probFill = document.getElementById("probFill");

  const valHeadAngle = document.getElementById("valHeadAngle");
  const subCvaAngle = document.getElementById("subCvaAngle");
  const valNeckAngle = document.getElementById("valNeckAngle");
  const valTrunkAngle = document.getElementById("valTrunkAngle");
  const valBackAngle = document.getElementById("valBackAngle");
  const subShoulderAngle = document.getElementById("subShoulderAngle");

  // Duration & Reminder
  const durErgonomic = document.getElementById("durErgonomic");
  const durUncorrected = document.getElementById("durUncorrected");
  const durTotal = document.getElementById("durTotal");
  const streakClock = document.getElementById("streakClock");
  const streakFill = document.getElementById("streakFill");
  const valPostureChanges = document.getElementById("valPostureChanges");
  const valReminders = document.getElementById("valReminders");
  const thresholdSelect = document.getElementById("thresholdSelect");
  const resetSessionBtn = document.getElementById("resetSessionBtn");

  const reminderIsland = document.getElementById("reminderIsland");
  const islandTitle = document.getElementById("islandTitle");
  const islandBody = document.getElementById("islandBody");
  const dismissIslandBtn = document.getElementById("dismissIslandBtn");

  // Summary Elements
  const donutErgo = document.getElementById("donutErgo");
  const donutUncorr = document.getElementById("donutUncorr");
  const summaryErgoPct = document.getElementById("summaryErgoPct");
  const legErgoPct = document.getElementById("legErgoPct");
  const legUncorrPct = document.getElementById("legUncorrPct");
  const tblErgoDur = document.getElementById("tblErgoDur");
  const tblErgoPct = document.getElementById("tblErgoPct");
  const tblUncorrDur = document.getElementById("tblUncorrDur");
  const tblUncorrPct = document.getElementById("tblUncorrPct");
  const tblTotalDur = document.getElementById("tblTotalDur");
  const sumReminders = document.getElementById("sumReminders");
  const sumChanges = document.getElementById("sumChanges");
  const sumAvgAngles = document.getElementById("sumAvgAngles");

  const loadPresetBtn = document.getElementById("loadPresetBtn");
  const refreshSummaryBtn = document.getElementById("refreshSummaryBtn");
  const llmInsight = document.getElementById("llmInsight");
  const llmSourceBadge = document.getElementById("llmSourceBadge");
  const recommendationsList = document.getElementById("recommendationsList");

  // --- Application State ---
  const state = {
    mode: "webcam",
    stream: null,
    monitoring: false,
    paused: false,
    inFlight: false,
    loopTimer: null,
    lastTickMs: null,
    lastResult: null,

    candidateLabel: null,
    candidateStreak: 0,
    stableLabel: null,

    ergonomicSeconds: 0,
    uncorrectedSeconds: 0,
    uncorrectedStreakSeconds: 0,
    reminderCooldown: false,
    postureChanges: 0,
    remindersCount: 0,

    angleSamples: 0,
    sumAngles: {
      head_angle: 0,
      cva_angle: 0,
      neck_angle: 0,
      trunk_angle: 0,
      lower_back_angle: 0,
    },
  };

  // --- Apple Pointer-Tracking Specular Hover on Cards ---
  document.querySelectorAll(".spotlight-card").forEach((card) => {
    card.addEventListener("mousemove", (e) => {
      const rect = card.getBoundingClientRect();
      card.style.setProperty("--mx", `${e.clientX - rect.left}px`);
      card.style.setProperty("--my", `${e.clientY - rect.top}px`);
    });
  });

  // --- Segmented Control (Apple Pill Glide) ---
  function moveThumb(btn) {
    if (!btn || !segThumb) return;
    segThumb.style.width = `${btn.offsetWidth}px`;
    segThumb.style.transform = `translateX(${btn.offsetLeft - 3.5}px)`;
  }

  function switchTab(tabName) {
    segBtns.forEach((b) => {
      const active = b.dataset.tab === tabName;
      b.classList.toggle("active", active);
      if (active) moveThumb(b);
    });
    tabPanels.forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    });
    if (tabName === "summary") {
      updateSummaryUI();
      if (state.ergonomicSeconds + state.uncorrectedSeconds > 0) {
        fetchRecommendations();
      }
    }
  }

  segBtns.forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
  window.addEventListener("resize", () => moveThumb(document.querySelector(".seg-btn.active")));
  requestAnimationFrame(() => moveThumb(document.querySelector(".seg-btn.active")));

  // --- Helpers ---
  function formatDuration(totalSec) {
    const s = Math.max(0, Math.round(totalSec));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const sec = s % 60;
    if (h > 0) return `${h} jam ${m} menit`;
    if (m > 0) return `${m} menit ${sec} detik`;
    return `${sec} detik`;
  }

  function formatShortClock(totalSec) {
    const s = Math.max(0, Math.round(totalSec));
    const m = Math.floor(s / 60);
    const sec = s % 60;
    return `${m}m ${String(sec).padStart(2, "0")}s`;
  }

  function playGentleChime() {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ac = new AudioCtx();
      const osc = ac.createOscillator();
      const gain = ac.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(587.33, ac.currentTime);
      osc.frequency.exponentialRampToValueAtTime(880, ac.currentTime + 0.14);
      gain.gain.setValueAtTime(0.001, ac.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.08, ac.currentTime + 0.04);
      gain.gain.exponentialRampToValueAtTime(0.0001, ac.currentTime + 0.45);
      osc.connect(gain);
      gain.connect(ac.destination);
      osc.start();
      osc.stop(ac.currentTime + 0.46);
    } catch (_) { }
  }

  function showReminderIsland(title, body) {
    islandTitle.textContent = title;
    islandBody.textContent = body;
    reminderIsland.classList.add("visible");
    playGentleChime();
  }

  dismissIslandBtn.addEventListener("click", () => {
    reminderIsland.classList.remove("visible");
  });

  // --- Sample Catalog ---
  async function loadSampleCatalog() {
    try {
      const res = await fetch("/api/samples");
      const data = await res.json();
      sampleList.innerHTML = "";
      (data.samples || []).forEach((s, idx) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "sample-pill-btn";
        b.textContent = `${s.title.includes("Ergonomic") ? "Ergonomic" : "Habitual"} #${idx + 1}`;
        b.addEventListener("click", () => {
          document.querySelectorAll(".sample-pill-btn").forEach((x) => x.classList.remove("active"));
          b.classList.add("active");
          analyzeSample(s.filename);
        });
        sampleList.appendChild(b);
      });
    } catch (_) { }
  }

  // --- Drawing Skeleton & Angle Overlay on Canvas ---
  const SKELETON_EDGES = [
    ["nose", "ear"],
    ["ear", "shoulder"],
    ["shoulder", "elbow"],
    ["elbow", "wrist"],
    ["shoulder", "hip"],
    ["hip", "knee"],
    ["knee", "ankle"],
  ];

  function drawFrameAndPose(sourceEl, result) {
    const srcW = sourceEl.videoWidth || sourceEl.naturalWidth || 640;
    const srcH = sourceEl.videoHeight || sourceEl.naturalHeight || 480;
    if (!srcW || !srcH) return;

    canvas.width = srcW;
    canvas.height = srcH;
    ctx.clearRect(0, 0, srcW, srcH);
    ctx.drawImage(sourceEl, 0, 0, srcW, srcH);

    if (!result || !result.detected || !result.keypoints) return;
    const kp = result.keypoints;
    const isErgo = result.is_ergonomic === 1;
    const accent = isErgo ? "#28cd41" : "#ff3b30";

    if (kp.hip && kp.hip.visibility > 0.25) {
      ctx.save();
      ctx.setLineDash([6, 6]);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(kp.hip.x * srcW, Math.max(20, (kp.ear ? kp.ear.y * srcH - 40 : 40)));
      ctx.lineTo(kp.hip.x * srcW, kp.hip.y * srcH + 30);
      ctx.stroke();
      ctx.restore();
    }

    ctx.save();
    ctx.lineWidth = Math.max(3, srcW * 0.0055);
    ctx.lineCap = "round";
    ctx.strokeStyle = accent;
    ctx.shadowColor = accent;
    ctx.shadowBlur = 12;

    SKELETON_EDGES.forEach(([a, b]) => {
      const pa = kp[a];
      const pb = kp[b];
      if (!pa || !pb || pa.visibility < 0.2 || pb.visibility < 0.2) return;
      ctx.beginPath();
      ctx.moveTo(pa.x * srcW, pa.y * srcH);
      ctx.lineTo(pb.x * srcW, pb.y * srcH);
      ctx.stroke();
    });
    ctx.restore();

    const jointR = Math.max(5, srcW * 0.009);
    Object.values(kp).forEach((p) => {
      if (p.visibility < 0.2) return;
      const cx = p.x * srcW;
      const cy = p.y * srcH;
      ctx.beginPath();
      ctx.arc(cx, cy, jointR, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = accent;
      ctx.stroke();
    });
  }

  // --- Update UI with Inference Result ---
  function applyAnalysisResult(res, elapsedSec) {
    state.lastResult = res;

    if (!res.detected) {
      statusIndicator.className = "status-ring-badge neutral";
      postureTitle.textContent = "No Person Detected";
      postureDesc.textContent = res.message || "Posisikan tubuh tampak samping di depan kamera.";
      confidencePill.textContent = "—% confidence";
      alignmentHint.classList.add("hidden");
      return;
    }

    const isErgo = res.is_ergonomic === 1;
    statusIndicator.className = `status-ring-badge ${isErgo ? "ergo" : "uncorr"}`;
    postureTitle.textContent = res.status;
    postureDesc.textContent = isErgo
      ? "Postur kepala, leher, dan punggung sejajar ergonomis."
      : "Terdeteksi postur membungkuk / kepala maju (habitual).";
    confidencePill.textContent = `${res.confidence}% confidence`;
    probFill.style.width = `${res.ergonomic_probability}%`;

    const a = res.angles;
    valHeadAngle.textContent = `${a.head_angle.toFixed(1)}°`;
    subCvaAngle.textContent = `CVA: ${a.cva_angle.toFixed(1)}°`;
    valNeckAngle.textContent = `${a.neck_angle.toFixed(1)}°`;
    valTrunkAngle.textContent = `${a.trunk_angle.toFixed(1)}°`;
    valBackAngle.textContent = `${a.lower_back_angle.toFixed(1)}°`;
    subShoulderAngle.textContent = `Shoulder: ${a.shoulder_angle.toFixed(1)}°`;

    poseSideLabel.textContent = `Profile: ${res.profile_side === "left" ? "Left (Ideal)" : "Right"}`;
    alignmentHint.classList.remove("hidden");
    alignmentHint.classList.toggle("warn", !res.is_side_view);
    alignmentText.textContent = res.is_side_view
      ? `Side-view aligned · ${res.profile_side} profile`
      : "Adjust camera to side view (profil samping)";

    state.angleSamples += 1;
    state.sumAngles.head_angle += a.head_angle;
    state.sumAngles.cva_angle += a.cva_angle;
    state.sumAngles.neck_angle += a.neck_angle;
    state.sumAngles.trunk_angle += a.trunk_angle;
    state.sumAngles.lower_back_angle += a.lower_back_angle;

    if (elapsedSec > 0) {
      if (state.candidateLabel === res.is_ergonomic) {
        state.candidateStreak += 1;
      } else {
        state.candidateLabel = res.is_ergonomic;
        state.candidateStreak = 1;
      }

      const thresholdFrames = state.mode === "webcam" ? 2 : 1;
      if (state.candidateStreak >= thresholdFrames) {
        if (state.stableLabel !== null && state.stableLabel !== res.is_ergonomic) {
          state.postureChanges += 1;
        }
        state.stableLabel = res.is_ergonomic;
      }

      const activeState = state.stableLabel !== null ? state.stableLabel : res.is_ergonomic;
      if (activeState === 1) {
        state.ergonomicSeconds += elapsedSec;
        state.uncorrectedStreakSeconds = 0;
        state.reminderCooldown = false;
      } else {
        state.uncorrectedSeconds += elapsedSec;
        state.uncorrectedStreakSeconds += elapsedSec;
      }

      checkReminderThreshold();
      updateDurationUI();
    }
  }

  function checkReminderThreshold() {
    const thresholdSec = Number(thresholdSelect.value || 900);
    if (state.uncorrectedStreakSeconds >= thresholdSec && !state.reminderCooldown) {
      state.remindersCount += 1;
      state.reminderCooldown = true;
      showReminderIsland(
        "Evaluasi Postur Duduk",
        `Postur habitual/uncorrected bertahan ${formatDuration(state.uncorrectedStreakSeconds)}. Tegakkan punggung dan sejajarkan leher.`
      );
    }
  }

  function updateDurationUI() {
    const total = state.ergonomicSeconds + state.uncorrectedSeconds;
    durErgonomic.textContent = formatDuration(state.ergonomicSeconds);
    durUncorrected.textContent = formatDuration(state.uncorrectedSeconds);
    durTotal.textContent = formatDuration(total);
    valPostureChanges.textContent = state.postureChanges;
    valReminders.textContent = state.remindersCount;

    const thresholdSec = Number(thresholdSelect.value || 900);
    const pct = Math.min(100, (state.uncorrectedStreakSeconds / thresholdSec) * 100);
    streakFill.style.width = `${pct.toFixed(1)}%`;
    streakFill.classList.toggle("danger", pct >= 80);
    streakClock.textContent = `${formatShortClock(state.uncorrectedStreakSeconds)} / ${formatShortClock(thresholdSec)}`;
  }

  // --- Webcam & Analysis Loop ---
  const captureCanvas = document.createElement("canvas");
  const captureCtx = captureCanvas.getContext("2d");

  async function processWebcamTick() {
    if (!state.monitoring || state.paused || state.inFlight) return;
    if (video.readyState < 2) return;

    state.inFlight = true;
    const t0 = performance.now();

    try {
      const targetW = 480;
      const targetH = Math.round((video.videoHeight / video.videoWidth) * targetW) || 360;
      captureCanvas.width = targetW;
      captureCanvas.height = targetH;
      captureCtx.drawImage(video, 0, 0, targetW, targetH);

      const blob = await new Promise((resolve) => captureCanvas.toBlob(resolve, "image/jpeg", 0.82));
      const fd = new FormData();
      fd.append("frame", blob, "frame.jpg");

      const res = await fetch("/api/analyze_frame", { method: "POST", body: fd });
      const data = await res.json();
      inferenceLatency.textContent = `Latency: ${Math.round(performance.now() - t0)} ms`;

      const now = Date.now();
      const dtSec = state.lastTickMs ? Math.min(2.0, (now - state.lastTickMs) / 1000) : 0.35;
      state.lastTickMs = now;

      drawFrameAndPose(video, data);
      applyAnalysisResult(data, dtSec);
    } catch (_) {
    } finally {
      state.inFlight = false;
    }
  }

  function renderWebcamPreviewLoop() {
    if (!state.monitoring || state.mode !== "webcam") return;
    if (!state.paused && video.readyState >= 2) {
      drawFrameAndPose(video, state.lastResult);
    }
    requestAnimationFrame(renderWebcamPreviewLoop);
  }

  async function startWebcam() {
    setSourceMode("webcam");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      state.stream = stream;
      video.srcObject = stream;
      await video.play();

      state.monitoring = true;
      state.paused = false;
      state.lastTickMs = Date.now();
      cameraOverlay.classList.add("hidden");
      toggleMonitorBtn.classList.remove("hidden");
      toggleMonitorBtn.textContent = "Pause";
      stopWebcamBtn.classList.remove("hidden");
      liveBadge.classList.add("active");
      liveBadge.classList.remove("standby");
      liveBadgeText.textContent = "Monitoring Active";

      requestAnimationFrame(renderWebcamPreviewLoop);
      clearInterval(state.loopTimer);
      state.loopTimer = setInterval(processWebcamTick, 350);
    } catch (_) {
      alert("Tidak dapat mengakses webcam. Anda dapat memilih mode Sample atau Upload untuk menguji deteksi.");
    }
  }

  function stopWebcam() {
    state.monitoring = false;
    state.paused = false;
    clearInterval(state.loopTimer);
    if (state.stream) {
      state.stream.getTracks().forEach((t) => t.stop());
      state.stream = null;
    }
    video.srcObject = null;
    toggleMonitorBtn.classList.add("hidden");
    stopWebcamBtn.classList.add("hidden");
    liveBadge.classList.remove("active");
    liveBadge.classList.add("standby");
    liveBadgeText.textContent = "Standby";
    if (state.mode === "webcam") {
      cameraOverlay.classList.remove("hidden");
    }
  }

  function setSourceMode(mode) {
    state.mode = mode;
    sourceChips.forEach((c) => c.classList.toggle("active", c.dataset.source === mode));
    sampleBar.classList.toggle("hidden", mode !== "sample");
    if (mode !== "webcam") {
      stopWebcam();
      cameraOverlay.classList.add("hidden");
    } else if (!state.monitoring) {
      cameraOverlay.classList.remove("hidden");
    }
  }

  async function analyzeSample(filename) {
    setSourceMode("sample");
    const t0 = performance.now();
    const res = await fetch(`/api/analyze_sample/${encodeURIComponent(filename)}`);
    const data = await res.json();
    inferenceLatency.textContent = `Latency: ${Math.round(performance.now() - t0)} ms`;

    staticImg.onload = () => {
      drawFrameAndPose(staticImg, data);
      applyAnalysisResult(data, 5);
    };
    staticImg.src = data.sample_url;
  }

  uploadInput.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setSourceMode("upload");

    const t0 = performance.now();
    const fd = new FormData();
    fd.append("frame", file);
    const res = await fetch("/api/analyze_frame", { method: "POST", body: fd });
    const data = await res.json();
    inferenceLatency.textContent = `Latency: ${Math.round(performance.now() - t0)} ms`;

    const url = URL.createObjectURL(file);
    staticImg.onload = () => {
      drawFrameAndPose(staticImg, data);
      applyAnalysisResult(data, 5);
      URL.revokeObjectURL(url);
    };
    staticImg.src = url;
  });

  startWebcamBtn.addEventListener("click", startWebcam);
  stopWebcamBtn.addEventListener("click", stopWebcam);

  toggleMonitorBtn.addEventListener("click", () => {
    state.paused = !state.paused;
    toggleMonitorBtn.textContent = state.paused ? "Resume" : "Pause";
    liveBadgeText.textContent = state.paused ? "Paused" : "Monitoring Active";
    state.lastTickMs = Date.now();
  });

  trySampleBtn.addEventListener("click", () => {
    setSourceMode("sample");
    const firstBtn = sampleList.querySelector(".sample-pill-btn");
    if (firstBtn) firstBtn.click();
  });

  sourceChips.forEach((c) => {
    c.addEventListener("click", () => {
      const m = c.dataset.source;
      if (m === "sample") {
        setSourceMode("sample");
        const firstBtn = sampleList.querySelector(".sample-pill-btn");
        if (firstBtn) firstBtn.click();
      } else {
        setSourceMode("webcam");
      }
    });
  });

  resetSessionBtn.addEventListener("click", () => {
    state.ergonomicSeconds = 0;
    state.uncorrectedSeconds = 0;
    state.uncorrectedStreakSeconds = 0;
    state.reminderCooldown = false;
    state.postureChanges = 0;
    state.remindersCount = 0;
    state.stableLabel = null;
    state.angleSamples = 0;
    Object.keys(state.sumAngles).forEach((k) => (state.sumAngles[k] = 0));
    updateDurationUI();
    updateSummaryUI();
  });

  // --- Daily Summary & Groq LLM Analysis ---
  function getSummaryPayload() {
    const total = state.ergonomicSeconds + state.uncorrectedSeconds;
    const n = Math.max(1, state.angleSamples);
    return {
      ergonomic_seconds: Math.round(state.ergonomicSeconds),
      uncorrected_seconds: Math.round(state.uncorrectedSeconds),
      total_seconds: Math.round(total),
      posture_changes: state.postureChanges,
      reminder_count: state.remindersCount,
      avg_angles: {
        head_angle: state.angleSamples ? Number((state.sumAngles.head_angle / n).toFixed(1)) : -6.0,
        cva_angle: state.angleSamples ? Number((state.sumAngles.cva_angle / n).toFixed(1)) : 52.0,
        neck_angle: state.angleSamples ? Number((state.sumAngles.neck_angle / n).toFixed(1)) : 14.0,
        trunk_angle: state.angleSamples ? Number((state.sumAngles.trunk_angle / n).toFixed(1)) : 9.0,
        lower_back_angle: state.angleSamples ? Number((state.sumAngles.lower_back_angle / n).toFixed(1)) : 96.0,
      },
    };
  }

  function updateSummaryUI() {
    const total = state.ergonomicSeconds + state.uncorrectedSeconds;
    const ergoPct = total > 0 ? Math.round((state.ergonomicSeconds / total) * 100) : 0;
    const uncorrPct = total > 0 ? 100 - ergoPct : 0;

    summaryErgoPct.textContent = `${ergoPct}%`;
    legErgoPct.textContent = `${ergoPct}%`;
    legUncorrPct.textContent = `${uncorrPct}%`;

    tblErgoDur.textContent = formatDuration(state.ergonomicSeconds);
    tblErgoPct.textContent = `${ergoPct}%`;
    tblUncorrDur.textContent = formatDuration(state.uncorrectedSeconds);
    tblUncorrPct.textContent = `${uncorrPct}%`;
    tblTotalDur.textContent = formatDuration(total);

    sumReminders.textContent = `${state.remindersCount} kali`;
    sumChanges.textContent = `${state.postureChanges} kali`;

    if (state.angleSamples > 0) {
      const avgN = (state.sumAngles.neck_angle / state.angleSamples).toFixed(1);
      const avgT = (state.sumAngles.trunk_angle / state.angleSamples).toFixed(1);
      sumAvgAngles.textContent = `${avgN}° / ${avgT}°`;
    } else {
      sumAvgAngles.textContent = "—° / —°";
    }

    const C = 439.82;
    const ergoLen = (ergoPct / 100) * C;
    const uncorrLen = (uncorrPct / 100) * C;
    donutErgo.setAttribute("stroke-dasharray", `${ergoLen} ${C}`);
    donutUncorr.setAttribute("stroke-dasharray", `${uncorrLen} ${C}`);
    donutUncorr.setAttribute("stroke-dashoffset", `${-ergoLen}`);
  }

  async function fetchRecommendations() {
    llmSourceBadge.textContent = "Analyzing...";
    const summary = getSummaryPayload();
    try {
      const res = await fetch("/api/daily_summary/recommendations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ summary }),
      });
      const data = await res.json();
      llmSourceBadge.textContent = data.used_llm ? "Groq AI" : "AI Insights";
      llmInsight.textContent = data.summary_insight || "";

      const recs = data.recommendations || [];
      if (recs.length === 0) {
        recommendationsList.innerHTML = `<div class="rec-empty">Tidak ada anomali signifikan terdeteksi.</div>`;
        return;
      }
      recommendationsList.innerHTML = recs
        .map(
          (r, idx) => `
          <div class="rec-item priority-${r.priority || "medium"}" style="animation-delay: ${idx * 70}ms">
            <h4>${r.title}</h4>
            <p>${r.reason}</p>
          </div>`
        )
        .join("");
    } catch (_) {
      llmSourceBadge.textContent = "Offline";
    }
  }

  loadPresetBtn.addEventListener("click", () => {
    state.ergonomicSeconds = 3 * 3600 + 15 * 60;
    state.uncorrectedSeconds = 1 * 3600 + 20 * 60;
    state.postureChanges = 14;
    state.remindersCount = 4;
    state.angleSamples = 100;
    state.sumAngles = {
      head_angle: -14.2 * 100,
      cva_angle: 45.8 * 100,
      neck_angle: 21.4 * 100,
      trunk_angle: 13.5 * 100,
      lower_back_angle: 83.2 * 100,
    };
    updateDurationUI();
    updateSummaryUI();
    fetchRecommendations();
  });

  refreshSummaryBtn.addEventListener("click", () => {
    updateSummaryUI();
    fetchRecommendations();
  });

  // Init
  loadSampleCatalog();
  updateDurationUI();
  updateSummaryUI();
})();
