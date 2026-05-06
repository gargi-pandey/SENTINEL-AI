/**
 * Sentinel AI — Frontend Logic
 * Camera control, dashboard, navigation, live polling
 */

let allDetections = [];
let currentPage = "dashboard";
let cameraActive = false;
let chartTimeline = null;
let chartBreakdown = null;
let seenAlerts = new Set();
let alarmLoop = null; // Reference to the active audio loop
let alarmAudioCtx = null;
let audioEnabled = false;

const DOM = {
  statCriminals:    () => document.getElementById("stat-criminals"),
  statNormal:       () => document.getElementById("stat-normal"),
  statDetections:   () => document.getElementById("stat-detections"),
  livePanel:        () => document.getElementById("live-panel"),
  mainTable:        () => document.getElementById("main-table"),
  pageTitle:        () => document.getElementById("page-title"),
  tableTitle:       () => document.getElementById("table-title"),
  tableSubtitle:    () => document.getElementById("table-subtitle"),
  searchInput:      () => document.getElementById("search-input"),
  cameraContainer:  () => document.getElementById("camera-container"),
  cameraPlaceholder:() => document.getElementById("camera-placeholder"),
  cameraStream:     () => document.getElementById("camera-stream"),
  cameraOverlay:    () => document.getElementById("camera-overlay"),
  btnStartCamera:   () => document.getElementById("btn-start-camera"),
  camStatusDot:     () => document.getElementById("cam-status-dot"),
  liveClock:        () => document.getElementById("live-clock"),
  dashboardView:    () => document.getElementById("dashboard-view"),
  analyticsView:    () => document.getElementById("analytics-view"),
  liveView:         () => document.getElementById("live-view"),
  forensicsView:    () => document.getElementById("forensics-view"),
  audioToggle:      () => document.getElementById("audio-toggle"),
  audioToggleIcon:  () => document.getElementById("audio-toggle-icon"),
};

// ── Camera Toggle ──
async function toggleCamera() {
  const btn = DOM.btnStartCamera();
  if (!btn) return;

  if (!cameraActive) {
    btn.disabled = true;
    btn.innerHTML = '<span class="material-symbols-outlined">hourglass_top</span> Connecting...';

    try {
      const res = await fetch("/api/camera/start", { method: "POST" });
      const data = await res.json();

      if (data.ok) {
        cameraActive = true;
        initAudio(); // Initialize audio on camera start
        showCameraFeed();
      } else {
        alert("Camera Error: " + (data.error || "Could not start camera"));
        btn.disabled = false;
        btn.innerHTML = '<span class="material-symbols-outlined">play_circle</span> Initialize Camera';
      }
    } catch (e) {
      alert("Connection error: " + e.message);
      btn.disabled = false;
      btn.innerHTML = '<span class="material-symbols-outlined">play_circle</span> Initialize Camera';
    }
  } else {
    try {
      await fetch("/api/camera/stop", { method: "POST" });
    } catch (e) {}
    cameraActive = false;
    showCameraPlaceholder();
  }
}
window.toggleCamera = toggleCamera;

function showCameraFeed() {
  const placeholder = DOM.cameraPlaceholder();
  const stream = DOM.cameraStream();
  const overlay = DOM.cameraOverlay();
  const container = DOM.cameraContainer();
  const dot = DOM.camStatusDot();

  if (placeholder) placeholder.style.display = "none";
  if (stream) {
    stream.src = "/video_feed?" + Date.now();
    stream.style.display = "block";
  }
  if (overlay) overlay.style.display = "flex";
  if (container) container.classList.add("camera-feed--active");
  if (dot) { dot.classList.remove("system-status__dot--offline"); dot.classList.add("system-status__dot--online"); }

  const existing = document.getElementById("btn-stop-camera-overlay");
  if (!existing && overlay) {
    const stopBtn = document.createElement("button");
    stopBtn.id = "btn-stop-camera-overlay";
    stopBtn.className = "btn-camera btn-camera--stop";
    stopBtn.style.cssText = "pointer-events:auto; position:absolute; bottom:1rem; right:1rem; padding:0.5rem 1rem; font-size:0.75rem;";
    stopBtn.innerHTML = '<span class="material-symbols-outlined" style="font-size:1rem;">stop_circle</span> Stop Camera';
    stopBtn.onclick = toggleCamera;
    overlay.appendChild(stopBtn);
  }
}

function showCameraPlaceholder() {
  const placeholder = DOM.cameraPlaceholder();
  const stream = DOM.cameraStream();
  const overlay = DOM.cameraOverlay();
  const container = DOM.cameraContainer();
  const dot = DOM.camStatusDot();
  const btn = DOM.btnStartCamera();

  if (stream) { stream.src = ""; stream.style.display = "none"; }
  if (overlay) overlay.style.display = "none";
  if (placeholder) placeholder.style.display = "flex";
  if (container) container.classList.remove("camera-feed--active");
  if (dot) { dot.classList.remove("system-status__dot--online"); dot.classList.add("system-status__dot--offline"); }
  if (btn) { btn.disabled = false; btn.innerHTML = '<span class="material-symbols-outlined">play_circle</span> Initialize Camera'; }

  const stopBtn = document.getElementById("btn-stop-camera-overlay");
  if (stopBtn) stopBtn.remove();
}

// ── Navigation ──
function setActiveNav(id) {
  document.querySelectorAll(".sidebar__link").forEach(l => l.classList.remove("sidebar__link--active"));
  const el = document.getElementById(id);
  if (el) el.classList.add("sidebar__link--active");
}

function navigateTo(page) {
  currentPage = page;
  const titles = {
    dashboard: "Dashboard",
    database:  "Identity Database",
    live:      "Live Feed",
    analytics: "Analytics",
    forensics: "Forensic Analysis",
  };
  DOM.pageTitle().textContent = titles[page] || "Dashboard";
  
  DOM.dashboardView().style.display = "none";
  DOM.analyticsView().style.display = "none";
  DOM.liveView().style.display = "none";

  if (page === "analytics") {
    DOM.analyticsView().style.display = "block";
    setActiveNav("nav-analytics");
    loadAnalytics();
  } else if (page === "live") {
    DOM.liveView().style.display = "flex";
    setActiveNav("nav-live");
    updateDashboard();
  } else if (page === "forensics") {
    DOM.forensicsView().style.display = "block";
    setActiveNav("nav-forensics");
  } else {
    DOM.dashboardView().style.display = "flex";
    DOM.analyticsView().style.display = "none";
    DOM.forensicsView().style.display = "none";

    switch (page) {
      case "dashboard":
        setActiveNav("nav-dashboard");
        DOM.tableTitle().textContent = "Recent Detections";
        DOM.tableSubtitle().textContent = "Live data from active cameras and uploads";
        updateDashboard(); break;
      case "database":
        setActiveNav("nav-database");
        DOM.tableTitle().textContent = "Identity Database";
        DOM.tableSubtitle().textContent = "All registered profiles (Criminal & Normal)";
        showIdentityDB(); break;
      case "live":
        setActiveNav("nav-live");
        DOM.tableTitle().textContent = "Live Detections";
        DOM.tableSubtitle().textContent = "Real-time detection feed";
        updateDashboard(); break;
    }
  }
}

// ── Dashboard ──
async function updateDashboard() {
  try {
    const stats = await fetch("/api/stats").then(r => r.json());
    const el = DOM.statCriminals(); if (el) el.textContent = stats.criminals ?? "—";
    const el2 = DOM.statNormal();   if (el2) el2.textContent = stats.normal ?? "—";
    const el3 = DOM.statDetections(); if (el3) el3.textContent = stats.total ?? 0;

    const dets = await fetch("/detections").then(r => r.json());
    
    // Criminal Alert Check
    if (dets && dets.length > 0) {
      // Check the last 3 detections for criminals or spoofs
      dets.slice(0, 3).forEach(d => {
        const alertKey = `${d.name}-${d.timestamp}`;
        if (!seenAlerts.has(alertKey)) {
          if (d.is_spoof) {
            triggerSpoofAlert(d);
            seenAlerts.add(alertKey);
          } else if (d.label && d.label.includes("Criminal")) {
            triggerCriminalAlert(d);
            seenAlerts.add(alertKey);
          }
        }
      });
    }
    
    allDetections = dets;
    renderLivePanel(dets);
    if (currentPage === "dashboard" || currentPage === "live") {
      renderTable([...dets].slice(0, 20));
    }
  } catch (e) { console.error("Update error:", e); }
}

function triggerCriminalAlert(det) {
  const isCrim = det.label && det.label.includes("Criminal");
  if (!isCrim) return;

  // 1. Start Persistent Siren Loop
  initAudio(); 
  startAlarmLoop();

  console.log("ALERT: Criminal detected, starting siren...");

  // 2. Visual Toast Notification
  const toastContainer = document.getElementById("toast-container");
  if (toastContainer) {
    const toast = document.createElement("div");
    toast.className = "toast toast--critical";
    toast.innerHTML = `
      <span class="material-symbols-outlined">warning</span>
      <div style="flex:1">
        <p style="font-weight:800; font-size:0.7rem; letter-spacing:0.1em;">CRITICAL THREAT DETECTED</p>
        <p style="font-size:0.9rem; font-weight:800; margin-top:2px;">${det.name.toUpperCase()}</p>
        <p style="font-size:0.65rem; opacity:0.9; margin-top:2px;">LOCATION: ${det.node || 'OFFLINE ANALYSIS'}</p>
      </div>
      <button class="toast__close" onclick="stopAlarmLoop(); this.parentElement.remove()">✕</button>
    `;
    toastContainer.appendChild(toast);
  }

  // 3. Visual Glitch Flash
  document.body.classList.add("glitch-flash");
  setTimeout(() => document.body.classList.remove("glitch-flash"), 1500);
}
window.triggerCriminalAlert = triggerCriminalAlert;

function startAlarmLoop() {
  if (alarmLoop) return; 

  try {
    if (!alarmAudioCtx) alarmAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (alarmAudioCtx.state === 'suspended') alarmAudioCtx.resume();
    
    const playSirenTone = () => {
      if (!alarmAudioCtx || !audioEnabled) return;
      const now = alarmAudioCtx.currentTime;
      
      // 1. DUAL INDUSTRIAL BASS THROB (Thick & Menacing)
      const playBass = () => {
        [0, 2].forEach(detune => { // Two detuned oscillators for power
          const osc = alarmAudioCtx.createOscillator();
          const gain = alarmAudioCtx.createGain();
          osc.type = 'sawtooth';
          osc.frequency.setValueAtTime(150 + detune, now);
          osc.frequency.linearRampToValueAtTime(120, now + 0.8);
          gain.gain.setValueAtTime(0.35, now);
          gain.gain.exponentialRampToValueAtTime(0.01, now + 0.8);
          osc.connect(gain);
          gain.connect(alarmAudioCtx.destination);
          osc.start(now);
          osc.stop(now + 0.8);
        });
      };

      // 2. SHARP SECURITY BEEPS (High-frequency urgency)
      const playBeep = (startTime) => {
        const osc = alarmAudioCtx.createOscillator();
        const gain = alarmAudioCtx.createGain();
        osc.type = 'square';
        osc.frequency.setValueAtTime(1600, now + startTime);
        gain.gain.setValueAtTime(0.45, now + startTime);
        gain.gain.exponentialRampToValueAtTime(0.01, now + startTime + 0.15);
        osc.connect(gain);
        gain.connect(alarmAudioCtx.destination);
        osc.start(now + startTime);
        osc.stop(now + startTime + 0.15);
      };

      playBass();
      playBeep(0.1); playBeep(0.3); playBeep(0.5);
    };

    playSirenTone();
    alarmLoop = setInterval(playSirenTone, 1000); 
  } catch(e) { console.error("Siren initialization failed:", e); }
}

function stopAlarmLoop() {
  if (alarmLoop) {
    clearInterval(alarmLoop);
    alarmLoop = null;
  }
  if (alarmAudioCtx) {
    alarmAudioCtx.close();
    alarmAudioCtx = null;
  }
}
window.stopAlarmLoop = stopAlarmLoop;

function triggerSpoofAlert(det) {
  // 1. Play Digital Error Sound (Web Audio)
  try {
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = 'sawtooth';
    // Rapid digital jitter sound
    osc.frequency.setValueAtTime(800, audioCtx.currentTime);
    osc.frequency.setValueAtTime(200, audioCtx.currentTime + 0.1);
    osc.frequency.setValueAtTime(600, audioCtx.currentTime + 0.2);
    gain.gain.setValueAtTime(0.2, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.5);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + 0.5);
  } catch(e) {}

  // 2. Show Spoof Modal
  const modal = document.getElementById("spoof-modal");
  const preview = document.getElementById("spoof-preview-container");
  
  preview.innerHTML = `<img src="/${det.image_path}" style="width:100%; max-height:300px; object-fit:contain; filter:sepia(1) saturate(5) hue-rotate(-50deg);" />`;
  modal.classList.add("modal-overlay--active");
}
window.triggerSpoofAlert = triggerSpoofAlert;

// ── Audio Initialization ──
function initAudio() {
  if (audioEnabled) return;
  
  // Create and resume context on user gesture
  if (!alarmAudioCtx) alarmAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (alarmAudioCtx.state === 'suspended') alarmAudioCtx.resume();
  
  audioEnabled = true;
  const icon = DOM.audioToggleIcon();
  if (icon) {
    icon.innerText = "volume_up";
    icon.style.color = "var(--success)";
  }
}

function toggleAudio() {
  if (audioEnabled) {
    audioEnabled = false;
    stopAlarmLoop();
    const icon = DOM.audioToggleIcon();
    if (icon) {
      icon.innerText = "volume_off";
      icon.style.color = "var(--error)";
    }
  } else {
    initAudio();
  }
}

document.addEventListener('DOMContentLoaded', () => {
  const audioBtn = DOM.audioToggle();
  if (audioBtn) audioBtn.onclick = toggleAudio;
  
  // Force initialization on FIRST click anywhere on the page
  document.addEventListener('click', () => {
    initAudio();
  }, { once: true });
});

function testSiren() {
  initAudio();
  startAlarmLoop();
  setTimeout(stopAlarmLoop, 3000);
  alert("Siren Test Started (3 seconds). If you don't hear anything, check your system volume.");
}
window.testSiren = testSiren;

// ── Live Panel ──
function renderLivePanel(dets) {
  const panel = DOM.livePanel();
  if (!panel) return;
  if (!dets || dets.length === 0) {
    panel.innerHTML = '<p class="live-panel__empty">// awaiting detections...</p>';
    return;
  }
  panel.innerHTML = [...dets].slice(0, 12).map(d => {
    const t = (d.label || "Unknown").toLowerCase();
    const cls = t.includes("criminal") ? "criminal" : t.includes("normal") ? "normal" : t.includes("suspicious") ? "suspicious" : "unknown";
    const maskBadge = `<span style="font-size:8px; padding:1px 4px; border-radius:4px; background:rgba(255,255,255,0.1); margin-left:5px;">${d.is_masked ? 'MASKED' : 'NON-MASKED'}</span>`;
    return `<div class="detection-item detection-item--${cls}" onclick="openProfileModal('${d.name}')" style="cursor:pointer;">
      <p class="detection-item__label detection-item__label--${cls}">${d.label.split(' [')[0]}: ${d.name || "Unknown"} ${maskBadge}</p>
      <p class="detection-item__time">${d.timestamp || ""}</p></div>`;
  }).join("");
}

// ── Table ──
function renderTable(data) {
  const tbody = DOM.mainTable();
  if (!tbody) return;
  if (!data || data.length === 0) {
    tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;padding:2rem;color:var(--text-muted);font-family:var(--mono);font-size:0.8125rem;">No detections recorded.</td></tr>';
    return;
  }
  tbody.innerHTML = data.map(d => {
    const t = (d.label || "Unknown").toLowerCase();
    const bc = t === "criminal" ? "criminal" : t === "normal" ? "normal" : t === "suspicious" ? "suspicious" : "unknown";
    const nc = t === "criminal" ? "cell-name--criminal" : t === "normal" ? "cell-name--normal" : "";
    const conf = d.confidence || 0;
    const confCls = conf > 90 ? "conf-fill--high" : conf > 70 ? "" : "conf-fill--low";
    
    return `<tr onclick="openProfileModal('${d.name}')" style="cursor:pointer;">
      <td class="cell-time">${d.timestamp || ""}</td>
      <td class="cell-name ${nc}">${d.name || "Unknown"}</td>
      <td><span class="badge badge--${bc}">${(d.label || "UNKNOWN").split(' [')[0].toUpperCase()}</span></td>
      <td><span class="badge" style="background:${d.is_masked ? 'var(--warning-glow)' : 'var(--success-glow)'}; color:${d.is_masked ? 'var(--warning)' : 'var(--success)'}; border: 1px solid currentColor; font-size:10px;">${d.is_masked ? 'MASKED' : 'NON-MASKED'}</span></td>
      <td>
        <div class="conf-bar">
          <div class="conf-track"><div class="conf-fill ${confCls}" style="width:${conf}%"></div></div>
          <span class="conf-text">${conf}%</span>
        </div>
      </td>
      <td class="cell-node">${d.node || "CAM_01"}</td>
    </tr>`;
  }).join("");
}

// ── DB Views ──
async function showIdentityDB() {
  try {
    const [crimData, normData] = await Promise.all([
      fetch("/api/criminal_db").then(r => r.json()),
      fetch("/api/normal_db").then(r => r.json())
    ]);
    
    const tbody = DOM.mainTable(); 
    if (!tbody) return;
    
    const combined = [
      ...crimData.map(d => ({...d, type: 'criminal'})),
      ...normData.map(d => ({...d, type: 'normal'}))
    ];
    
    // Sort by name
    combined.sort((a,b) => a.name.localeCompare(b.name));
    
    tbody.innerHTML = combined.map(d => {
      const isCrim = d.type === 'criminal';
      const badgeClass = isCrim ? 'badge--criminal' : 'badge--normal';
      const badgeText = isCrim ? 'CRIMINAL' : 'NORMAL';
      const nameClass = isCrim ? 'cell-name--criminal' : 'cell-name--normal';
      const info = isCrim ? (d.crime || "Unknown") : "Verified";
      const status = isCrim ? (d.status || "Unknown") : "Active";
      
      return `<tr onclick="openProfileModal('${d.name}')" style="cursor:pointer;">
        <td class="cell-time">—</td>
        <td class="cell-name ${nameClass}">${d.name}</td>
        <td><span class="badge ${badgeClass}">${badgeText}</span></td>
        <td class="cell-info">${info}</td>
        <td class="cell-node">${status}</td>
        <td class="cell-action">View</td></tr>`;
    }).join("");
  } catch (e) {
    console.error("Failed to load Identity DB", e);
  }
}

// ── Search & Filter ──
document.getElementById("btn-toggle-filters")?.addEventListener("click", () => {
  document.getElementById("filter-panel")?.classList.toggle("active");
});

async function applyFilters() {
  const name = DOM.searchInput()?.value || "";
  const type = document.getElementById("filter-type")?.value || "all";
  
  let url = `/api/search?limit=100`;
  if (name) url += `&name=${encodeURIComponent(name)}`;
  if (type !== "all") url += `&label=${type === 'criminal' ? 'Criminal' : type === 'normal' ? 'Normal' : type === 'suspicious' ? 'Suspicious' : 'Unknown'}`;
  
  try {
    const dets = await fetch(url).then(r => r.json());
    const confFilter = document.getElementById("filter-conf")?.value || "all";
    let filtered = dets;
    if (confFilter === "high") filtered = filtered.filter(d => d.confidence > 90);
    else if (confFilter === "med") filtered = filtered.filter(d => d.confidence > 70);
    
    renderTable(filtered);
    document.getElementById("filter-panel")?.classList.remove("active");
  } catch(e) { console.error(e); }
}
window.applyFilters = applyFilters;

// ── Profile Modal ──
async function openProfileModal(name) {
  try {
    const p = await fetch(`/api/person/${encodeURIComponent(name)}`).then(r => r.json());
    
    document.getElementById("modal-name").textContent = p.name;
    document.getElementById("modal-meta").textContent = `ID: ${btoa(p.name).substring(0,8).toUpperCase()} | DB: ${p.type.toUpperCase()}`;
    
    const badge = document.getElementById("modal-badge");
    badge.className = `badge badge--${p.type}`;
    badge.textContent = p.type.toUpperCase();
    
    document.getElementById("modal-status").textContent = p.status || "Unknown";
    document.getElementById("modal-age").textContent = p.age || "Unknown";
    document.getElementById("modal-crime").textContent = p.crime || "None";
    document.getElementById("modal-total").textContent = p.total_sightings || 0;
    
    const imgObj = document.getElementById("modal-img");
    if (p.images && p.images.length > 0) {
      imgObj.src = `/detections/${p.images[0]}`;
      imgObj.className = `profile-card__img profile-card__img--${p.type}`;
    } else {
      imgObj.src = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%2394a3b8'%3E%3Cpath d='M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z'/%3E%3C/svg%3E";
      imgObj.className = "profile-card__img";
    }
    
    const timeline = document.getElementById("modal-timeline");
    if (p.sightings && p.sightings.length > 0) {
      timeline.innerHTML = p.sightings.slice(0, 5).map(s => `
        <div class="timeline-item ${p.type === 'criminal' ? 'timeline-item--criminal' : ''}">
          <div class="timeline-dot"></div>
          <div class="timeline-time">${s.date} ${s.timestamp}</div>
          <div class="timeline-desc">Detected at ${s.node} (Confidence: ${s.confidence}%)</div>
        </div>
      `).join("");
    } else {
      timeline.innerHTML = "<p style='color:var(--text-muted);font-size:0.8rem;'>No recent sightings.</p>";
    }
    
    const gallery = document.getElementById("modal-gallery");
    if (p.images && p.images.length > 0) {
      gallery.innerHTML = p.images.slice(0, 4).map(img => `<img src="/detections/${img}" />`).join("");
    } else {
      gallery.innerHTML = "<p style='color:var(--text-muted);font-size:0.8rem;'>No images available.</p>";
    }
    
    document.getElementById("profile-modal").classList.add("modal-overlay--active");
  } catch(e) { console.error("Profile load error", e); }
}
window.openProfileModal = openProfileModal;

function closeProfileModal() {
  document.getElementById("profile-modal").classList.remove("modal-overlay--active");
}
window.closeProfileModal = closeProfileModal;

// ── Toasts & Alerts ──
let lastAlertId = 0;
function playAlertSound() {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.connect(gain); gain.connect(ctx.destination);
  osc.type = "square"; osc.frequency.setValueAtTime(880, ctx.currentTime);
  osc.frequency.exponentialRampToValueAtTime(440, ctx.currentTime + 0.1);
  gain.gain.setValueAtTime(0.1, ctx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.5);
  osc.start(); osc.stop(ctx.currentTime + 0.5);
}

function showToast(det) {
  const container = document.getElementById("toast-container");
  if (!container) return;
  const isCrim = det.label && det.label.includes("Criminal");
  if (isCrim) playAlertSound();
  
  const toast = document.createElement("div");
  toast.className = `toast ${isCrim ? 'toast--criminal' : ''}`;
  toast.innerHTML = `
    <span class="material-symbols-outlined toast__icon">${isCrim ? 'warning' : 'info'}</span>
    <div class="toast__content">
      <h4 class="toast__title">${det.label.toUpperCase()} DETECTED</h4>
      <p class="toast__desc"><strong>${det.name}</strong> was identified at ${det.node} with ${det.confidence}% confidence.</p>
    </div>
    <button class="toast__close" onclick="this.parentElement.remove()"><span class="material-symbols-outlined">close</span></button>
  `;
  container.prepend(toast);
  setTimeout(() => { if(toast.parentElement) toast.remove(); }, 5000);
}

function checkNewAlerts(dets) {
  if (!dets || dets.length === 0) return;
  const latest = dets[0];
  if (latest.id > lastAlertId && lastAlertId !== 0) {
    const isCriminal = latest.label && latest.label.includes("Criminal");
    const isSuspicious = latest.label && latest.label.includes("Suspicious");
    if (isCriminal || isSuspicious) {
      showToast(latest);
    }
  }
  if (dets.length > 0) lastAlertId = Math.max(...dets.map(d => d.id));
}

// ── Analytics ──
async function loadAnalytics() {
  if (typeof Chart === 'undefined') return;
  try {
    const tlData = await fetch("/api/analytics/timeline").then(r => r.json());
    const brData = await fetch("/api/analytics/breakdown").then(r => r.json());
    const repData = await fetch("/api/analytics/repeat_offenders").then(r => r.json());
    
    // Timeline
    if (chartTimeline) chartTimeline.destroy();
    const ctxTl = document.getElementById('chart-timeline');
    if (ctxTl) {
      chartTimeline = new Chart(ctxTl, {
        type: 'bar',
        data: {
          labels: tlData.map(d => `${d.hour}:00`),
          datasets: [{
            label: 'Detections',
            data: tlData.map(d => d.count),
            backgroundColor: '#3b82f6',
            borderRadius: 4
          }]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            y: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#94a3b8' } },
            x: { grid: { display: false }, ticks: { color: '#94a3b8' } }
          }
        }
      });
    }
    
    // Breakdown
    if (chartBreakdown) chartBreakdown.destroy();
    const ctxBr = document.getElementById('chart-breakdown');
    if (ctxBr) {
      chartBreakdown = new Chart(ctxBr, {
        type: 'doughnut',
        data: {
          labels: brData.map(d => d.label),
          datasets: [{
            data: brData.map(d => d.count),
            backgroundColor: brData.map(d => d.label==='Criminal' ? '#ef4444' : d.label==='Normal' ? '#22c55e' : d.label==='Suspicious' ? '#f59e0b' : '#64748b'),
            borderWidth: 0
          }]
        },
        options: { responsive: true, maintainAspectRatio: false, cutout: '70%', plugins: { legend: { position: 'right', labels: { color: '#f1f5f9' } } } }
      });
    }
    
    // Repeat Offenders
    const repContainer = document.getElementById("analytics-offenders");
    if (repContainer) {
      repContainer.innerHTML = repData.map(d => `
        <div class="offender-item ${d.label === 'Criminal' ? 'offender-item--criminal' : ''}" onclick="openProfileModal('${d.name}')" style="cursor:pointer;">
          <span class="offender-name">${d.name} <span style="font-size:0.6rem;color:var(--text-muted);">(${d.label})</span></span>
          <span class="offender-count">${d.count} times</span>
        </div>
      `).join("");
    }
    
  } catch(e) { console.error("Analytics load error", e); }
}

// ── System Health ──
async function updateHealth() {
  try {
    const h = await fetch("/api/health").then(r => r.json());
    // Could update UI elements if we add them later for uptime etc.
  } catch(e) {}
}

// ── Live Clock ──
function updateClock() {
  const el = DOM.liveClock();
  if (el) el.textContent = new Date().toLocaleTimeString("en-US", { hour12: false });
}

// ── Theme Toggle ──
function initTheme() {
  const saved = localStorage.getItem("sentinel-theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  updateThemeIcon(saved);
}

function toggleTheme() {
  const current = document.documentElement.getAttribute("data-theme") || "dark";
  const next = current === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("sentinel-theme", next);
  updateThemeIcon(next);
}
window.toggleTheme = toggleTheme;

function updateThemeIcon(theme) {
  const icon = document.getElementById("theme-toggle-icon");
  if (icon) icon.textContent = theme === "dark" ? "light_mode" : "dark_mode";
}

// ── Init ──
document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  document.getElementById("nav-dashboard")?.addEventListener("click", () => navigateTo("dashboard"));
  document.getElementById("nav-database")?.addEventListener("click", () => navigateTo("database"));
  document.getElementById("nav-live")?.addEventListener("click", () => navigateTo("live"));
  document.getElementById("nav-analytics")?.addEventListener("click", () => navigateTo("analytics"));
  document.getElementById("nav-forensics")?.addEventListener("click", () => navigateTo("forensics"));
  document.getElementById("nav-database")?.addEventListener("click", () => {
    navigateTo("dashboard");
    setActiveNav("nav-database");
    DOM.tableTitle().textContent = "Identity Database";
    updateDashboard("database");
  });
  document.getElementById("theme-toggle")?.addEventListener("click", toggleTheme);
  DOM.searchInput()?.addEventListener("keyup", e => { if (e.key === "Enter") filterTable(); });

  updateDashboard();
  updateClock();
  setInterval(updateClock, 1000);
  setInterval(() => { if (currentPage === "dashboard" || currentPage === "live") updateDashboard(); }, 2000);
  setInterval(updateHealth, 5000);
});

// ── Phase 2: Upload Logic ──
async function handleFileSelect(event) {
  const file = event.target.files[0];
  if (file) await uploadFile(file);
}
window.handleFileSelect = handleFileSelect;

function handleDrop(event) {
  event.preventDefault();
  event.currentTarget.classList.remove('upload-zone--drag');
  const file = event.dataTransfer.files[0];
  if (file) uploadFile(file);
}
window.handleDrop = handleDrop;

let uploadPreviewUrl = null;

async function uploadFile(file) {
  initAudio(); // Ensure audio is ready on user interaction
  const isVideo = file.type.startsWith('video/');
  if (!file.type.startsWith('image/') && !isVideo) {
    alert("Unsupported file format. Please upload an image or MP4 video.");
    return;
  }
  
  document.getElementById("upload-progress").style.display = "block";
  const progressText = document.getElementById("upload-progress-text");
  const progressFill = document.getElementById("upload-progress-fill");
  
  progressText.textContent = isVideo ? "Analyzing video frames (this may take a moment)..." : "Analyzing image...";
  progressFill.className = "upload-progress__fill upload-progress__fill--indeterminate";
  
  const formData = new FormData();
  formData.append("file", file);
  
  try {
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (data.ok) {
      // 1. Preview Media
      if (uploadPreviewUrl) URL.revokeObjectURL(uploadPreviewUrl);
      uploadPreviewUrl = URL.createObjectURL(file);
      
      const previewContainer = document.getElementById("analysis-preview-container");
      previewContainer.innerHTML = isVideo 
        ? `<video src="${uploadPreviewUrl}" controls autoplay muted loop></video>`
        : `<img src="${uploadPreviewUrl}" alt="Uploaded Source" />`;
      
      // 2. Render Results
      const resultsList = document.getElementById("analysis-results-list");
      const countBadge = document.getElementById("analysis-count-badge");
      resultsList.innerHTML = "";
      
      if (data.detections && data.detections.length > 0) {
        countBadge.textContent = data.detections.length;
        data.detections.forEach(det => {
          const isCrim = det.label && det.label.includes("Criminal");
          const colorClass = isCrim ? "detail-value--danger" : "detail-value--success";
          const icon = isCrim ? "warning" : "verified_user";
          
          const card = document.createElement("div");
          card.className = "analysis-result-item";
          card.innerHTML = `
            <div class="comparison-images">
              <div class="comparison-img-wrapper">
                <img src="/${det.image_path}" class="analysis-result-item__img" alt="Detected Face crop" />
                <div class="comparison-label">UPLOADED</div>
              </div>
              <span class="material-symbols-outlined comparison-icon">compare_arrows</span>
              <div class="comparison-img-wrapper">
                <img src="/api/profile_image/${det.name}" class="analysis-result-item__img" alt="Database match" onerror="this.src='data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2NjYyI+PHBhdGggZD0iTTEyIDJDMiAyIDIwIDEyIDIwczEwIDE4IDEwIDE4LTEwLTE4LTEwLTE4WiIvPjwvc3ZnPg=='"/>
                <div class="comparison-label">DATABASE</div>
              </div>
            </div>
            
            <div class="analysis-result-item__info">
              <div class="analysis-result-item__name">${det.name}</div>
              <div class="analysis-result-item__details">
                <span class="${colorClass}">${det.label.split(' [')[0]}</span>
                <span class="detail-value--${det.is_masked ? 'warning' : 'success'}" style="font-size:10px; font-weight:700;">
                  ${det.is_masked ? 'MASKED' : 'UNMASKED'}
                </span>
                <span class="analysis-result-item__conf">${det.confidence}% match</span>
              </div>
            </div>
            <button class="top-header__icon-btn" onclick="openAnalysisModal(); openProfileModal('${det.name}');" title="View Profile">
              <span class="material-symbols-outlined" style="font-size:18px;">visibility</span>
            </button>
          `;
          resultsList.appendChild(card);
          
          if (isCrim) triggerCriminalAlert(det);
          if (det.is_spoof) triggerSpoofAlert(det);
        });
        updateDashboard(); // refresh table in background
      } else {
        countBadge.textContent = "0";
        resultsList.innerHTML = `
          <div class="analysis-empty">
            <span class="material-symbols-outlined" style="font-size:48px;opacity:0.5;margin-bottom:1rem;">face</span>
            <p>No known profiles detected in this file.</p>
          </div>
        `;
      }
      
      // 2. Render Forensic View (New Interface)
      populateForensicView(file, isVideo, data.detections);
      
      // 3. Show Success Container (Wait for User to Click "View Results")
      document.getElementById("upload-zone").style.display = "none";
      document.getElementById("upload-success-container").style.display = "block";
      
    } else {
      alert("Error: " + data.error);
    }
  } catch (e) {
    alert("Upload failed: " + e.message);
  } finally {
    document.getElementById("upload-progress").style.display = "none";
    document.getElementById("file-input").value = ""; // reset
  }
}
window.uploadFile = uploadFile;

function openAnalysisModal() {
  document.getElementById("analysis-modal").classList.add("modal-overlay--active");
}
window.openAnalysisModal = openAnalysisModal;

function closeAnalysisModal(event) {
  if (event && event.target !== event.currentTarget) return;
  document.getElementById("analysis-modal").classList.remove("modal-overlay--active");
}
window.closeAnalysisModal = closeAnalysisModal;

function resetUploadZone() {
  document.getElementById("upload-success-container").style.display = "none";
  document.getElementById("upload-zone").style.display = "flex";
  if (uploadPreviewUrl) {
    URL.revokeObjectURL(uploadPreviewUrl);
    uploadPreviewUrl = null;
  }
  document.getElementById("analysis-preview-container").innerHTML = "";
  // Reset forensic view to placeholder
  document.getElementById("forensic-preview").innerHTML = `
    <div class="forensic-placeholder">
      <span class="material-symbols-outlined">upload_file</span>
      <p>No active evidence. Upload a file to begin.</p>
    </div>
  `;
  document.getElementById("forensic-source-name").textContent = "N/A";
  document.getElementById("forensic-source-type").textContent = "N/A";
  document.getElementById("forensic-results-list").innerHTML = '<div class="forensic-empty"><p>Waiting for data correlation...</p></div>';
}
window.resetUploadZone = resetUploadZone;

function showForensicsTab() {
  navigateTo("forensics");
}
window.showForensicsTab = showForensicsTab;

function populateForensicView(file, isVideo, detections) {
  const preview = document.getElementById("forensic-preview");
  const list = document.getElementById("forensic-results-list");
  const sourceName = document.getElementById("forensic-source-name");
  const sourceType = document.getElementById("forensic-source-type");

  sourceName.textContent = file.name.toUpperCase();
  sourceType.textContent = isVideo ? "VIDEO/MP4" : "IMAGE/JPEG";

  // 1. Preview
  const localUrl = URL.createObjectURL(file);
  preview.innerHTML = isVideo 
    ? `<video src="${localUrl}" autoplay muted loop style="width:100%; height:100%; object-fit:contain;"></video>`
    : `<img src="${localUrl}" style="width:100%; height:100%; object-fit:contain;" />`;

  // 2. Results
  if (!detections || detections.length === 0) {
    list.innerHTML = `
      <div class="forensic-empty">
        <span class="material-symbols-outlined" style="font-size:3rem; opacity:0.3;">face_off</span>
        <p>No biometric matches found in database.</p>
      </div>
    `;
    return;
  }

  list.innerHTML = detections.map(det => {
    const isCrim = det.label && det.label.includes("Criminal");
    const badgeCls = isCrim ? "match-badge--criminal" : "match-badge--normal";
    const statCls = isCrim ? "stat-box__value--danger" : "";
    
    return `
      <div class="forensic-match-card ${isCrim ? 'forensic-match-card--criminal' : 'forensic-match-card--normal'}">
        <div class="forensic-comparison">
          <div class="comparison-unit">
            <span>CAPTURED</span>
            <img src="/${det.image_path}" alt="Captured face" />
          </div>
          <span class="material-symbols-outlined comparison-divider">compare_arrows</span>
          <div class="comparison-unit">
            <span>DATABASE</span>
            <img src="/api/profile_image/${det.name}" alt="Database match" onerror="this.src='data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2NjYyI+PHBhdGggZD0iTTEyIDJDMiAyIDIwIDEyIDIwczEwIDE4IDEwIDE4LTEwLTE4LTEwLTE4WiIvPjwvc3ZnPg=='" />
          </div>
        </div>

        <div class="match-details">
          <div class="match-header">
            <h3 class="match-name">${det.name}</h3>
            <span class="match-badge ${badgeCls}">${det.label}</span>
          </div>
          
          <div class="match-stats">
            <div class="stat-box">
              <span class="stat-box__label">Probability</span>
              <span class="stat-box__value">${det.confidence}%</span>
            </div>
            <div class="stat-box">
              <span class="stat-box__label">Threat Level</span>
              <span class="stat-box__value ${statCls}">${isCrim ? 'ELEVATED' : 'LOW'}</span>
            </div>
            <div class="stat-box">
              <span class="stat-box__label">Database</span>
              <span class="stat-box__value">${det.matched_db.toUpperCase()}</span>
            </div>
          </div>

          <div class="match-confidence">
            <span class="stat-box__label">Biometric Similarity</span>
            <div class="confidence-bar">
              <div class="confidence-fill" style="width: ${det.confidence}%"></div>
            </div>
          </div>

          <div style="margin-top: 1rem; display: flex; gap: 0.5rem;">
            <button class="btn btn--outline" style="padding: 0.4rem 1rem; font-size: 0.75rem;" onclick="openProfileModal('${det.name}')">View Full Dossier</button>
            <button class="btn btn--primary" style="padding: 0.4rem 1rem; font-size: 0.75rem;" onclick="generateForensicReport(${JSON.stringify(det).replace(/"/g, '&quot;')})">Generate Report</button>
          </div>
        </div>
      </div>
    `;
  }).join("");
}

function generateForensicReport(det) {
  const reportWindow = window.open('', '_blank');
  const timestamp = new Date().toLocaleString();
  const reportId = 'CASE-' + Math.random().toString(36).substr(2, 9).toUpperCase();
  
  const isCrim = det.label && det.label.includes("Criminal");
  const statusColor = isCrim ? "#ef4444" : "#22c55e";

  reportWindow.document.write(`
    <html>
      <head>
        <title>Forensic Report - ${det.name}</title>
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;700&family=Roboto+Mono:wght@500;700&display=swap');
          body { font-family: 'Inter', sans-serif; color: #111; padding: 40px; line-height: 1.5; }
          .header { border-bottom: 2px solid #000; padding-bottom: 20px; margin-bottom: 30px; display: flex; justify-content: space-between; align-items: flex-end; }
          .brand { font-weight: 800; font-size: 24px; letter-spacing: -0.02em; }
          .report-meta { text-align: right; font-family: 'Roboto Mono', monospace; font-size: 12px; color: #666; }
          
          .dossier-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 40px; margin-top: 20px; }
          .section-title { font-size: 10px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.1em; color: #666; margin-bottom: 10px; border-bottom: 1px solid #eee; padding-bottom: 5px; }
          
          .comparison-images { display: flex; gap: 20px; margin-bottom: 30px; }
          .img-box { flex: 1; border: 1px solid #ddd; padding: 10px; background: #f9f9f9; }
          .img-box img { width: 100%; aspect-ratio: 1; object-fit: cover; }
          .img-label { font-size: 10px; font-weight: 700; text-align: center; margin-top: 10px; }

          .data-table { width: 100%; border-collapse: collapse; margin-top: 10px; }
          .data-table td { padding: 12px 0; border-bottom: 1px solid #eee; }
          .label { font-size: 11px; color: #666; font-weight: 600; text-transform: uppercase; width: 140px; }
          .value { font-size: 14px; font-weight: 700; font-family: 'Roboto Mono', monospace; }
          
          .status-badge { display: inline-block; padding: 4px 12px; border-radius: 4px; font-size: 11px; font-weight: 800; color: #fff; text-transform: uppercase; }
          
          .similarity-score { margin-top: 40px; padding: 20px; background: #f0f7ff; border-radius: 8px; border: 1px solid #cce3ff; }
          .sim-val { font-size: 32px; font-weight: 800; color: #0066ff; font-family: 'Roboto Mono', monospace; }
          
          .footer { margin-top: 60px; font-size: 10px; color: #999; border-top: 1px solid #eee; padding-top: 20px; }
          @media print { .no-print { display: none; } }
        </style>
      </head>
      <body>
        <div class="header">
          <div class="brand">SENTINEL AI <span style="font-weight:400; color:#999;">| Forensic Division</span></div>
          <div class="report-meta">
            ID: ${reportId}<br>
            DATE: ${timestamp}<br>
            NODE: CLOUD-ALPHA-9
          </div>
        </div>

        <h1 style="font-size: 28px; margin-bottom: 5px;">Biometric Correlation Report</h1>
        <p style="color:#666; margin-bottom: 40px;">Official digital evidence dossier for subject <strong>${det.name}</strong></p>

        <div class="section-title">Biometric Comparison Evidence</div>
        <div class="comparison-images">
          <div class="img-box">
            <img src="${window.location.origin}/${det.image_path}" />
            <div class="img-label">CAPTURED SOURCE</div>
          </div>
          <div class="img-box">
            <img src="${window.location.origin}/api/profile_image/${det.name}" />
            <div class="img-label">DATABASE REGISTERED PROFILE</div>
          </div>
        </div>

        <div class="dossier-grid">
          <div>
            <div class="section-title">Subject Information</div>
            <table class="data-table">
              <tr><td class="label">Legal Name</td><td class="value">${det.name}</td></tr>
              <tr><td class="label">Classification</td><td><span class="status-badge" style="background:${statusColor}">${det.label}</span></td></tr>
              <tr><td class="label">Threat Level</td><td class="value" style="color:${statusColor}">${isCrim ? 'ELEVATED' : 'LOW'}</td></tr>
              <tr><td class="label">Database Source</td><td class="value">${det.matched_db.toUpperCase()}</td></tr>
            </table>
          </div>
          <div>
            <div class="section-title">Analysis Metadata</div>
            <table class="data-table">
              <tr><td class="label">Confidence Score</td><td class="value">${det.confidence}%</td></tr>
              <tr><td class="label">Euclidean Dist.</td><td class="value">${det.distance}</td></tr>
              <tr><td class="label">Crime Records</td><td class="value">${det.crime || 'NONE'}</td></tr>
            </table>
          </div>
        </div>

        <div class="similarity-score">
          <div class="section-title" style="border-color: #cce3ff; color: #0066ff;">Match Verification</div>
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <div>
              <p style="font-size:12px; margin:0; color:#557;">Biometric parity confirmed via FaceNet-V1</p>
              <p style="font-size:10px; margin:0; color:#779;">Mathematical similarity exceeds verification threshold.</p>
            </div>
            <div class="sim-val">${det.confidence}%</div>
          </div>
        </div>

        <div class="footer">
          THIS IS A DIGITALLY GENERATED SECURE DOCUMENT. VALDIATED BY SENTINEL AI RECONNAISSANCE SYSTEM V2.0.<br>
          CONFIDENTIAL - FOR AUTHORIZED LAW ENFORCEMENT USE ONLY.
        </div>

        <div class="no-print" style="position:fixed; bottom:20px; right:20px;">
          <button onclick="window.print()" style="padding:10px 20px; background:#000; color:#fff; border:none; border-radius:4px; font-weight:700; cursor:pointer;">Download / Print PDF</button>
        </div>

        <script>
          window.onload = () => {
            // Give images a moment to load before auto-opening print if desired
            // window.print(); 
          };
        </script>
      </body>
    </html>
  `);
  reportWindow.document.close();
}
window.generateForensicReport = generateForensicReport;
