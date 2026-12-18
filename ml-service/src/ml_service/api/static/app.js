let cameras = [];
let editingCamId = null;
let gateCamId = null;
let gateZones = [];
let pendingPt = null;
let snapImg = null;

async function fetchState() {
  const [camRes, occRes] = await Promise.all([fetch("/api/cameras"), fetch("/api/occupancy")]);
  const camData = await camRes.json();
  const occData = await occRes.json();
  cameras = camData.cameras || [];

  document.getElementById("kpi-occ").textContent = occData.total_occupancy;
  document.getElementById("kpi-in").textContent = occData.total_in;
  document.getElementById("kpi-out").textContent = occData.total_out;
  document.getElementById("kpi-online").textContent = `${occData.online_cameras} / ${occData.total_cameras}`;

  const tbody = document.getElementById("camera-tbody");
  if (liveCamId !== null) {
    const lc = cameras.find(x => x.camera_id === liveCamId);
    if (lc) {
      document.getElementById("live-counts-badge").textContent = `IN: ${lc.entries} | OUT: ${lc.exits} | Occ: ${lc.occupancy}`;
      document.getElementById("live-pause-btn").textContent = lc.paused ? "Play" : "Pause";
    }
  }
  tbody.innerHTML = cameras.map(c => {
    const badgeCls = c.status === "ONLINE" ? "b-online" : (c.status === "DISABLED" ? "b-disabled" : "b-offline");
    return `<tr>
      <td>${c.camera_id}</td>
      <td><strong>${c.camera_name}</strong></td>
      <td>Floor ${c.floor_id}</td>
      <td><code>${c.rtsp_url_masked}</code></td>
      <td><span class="badge ${badgeCls}">${c.status}</span></td>
      <td>${c.model_name} @ ${c.inference_fps} FPS</td>
      <td>${c.avg_latency_ms || 0}ms | ${c.actual_fps || 0} FPS</td>
      <td><span class="c-green">${c.entries}</span> / <span class="c-red">${c.exits}</span> / <span class="c-amber">${c.occupancy}</span></td>
      <td class="actions">
        <button class="primary" onclick="openLiveModal(${c.camera_id})">Live View</button>
        <button onclick="openGateModal(${c.camera_id})">Draw Lines (${c.zones.length})</button>
        <button onclick="openCameraModal(${c.camera_id})">Edit</button>
        <button onclick="toggleActive(${c.camera_id}, ${!c.is_active})">${c.is_active ? "Disable" : "Enable"}</button>
        <button class="danger" onclick="deleteCamera(${c.camera_id})">Delete</button>
      </td>
    </tr>`;
  }).join("");
}

function openModal(id) { document.getElementById(id).classList.add("open"); }
function closeModal(id) { document.getElementById(id).classList.remove("open"); }

let liveCamId = null;

async function openLiveModal(camId) {
  liveCamId = camId;
  // Always resume live playback when opening Live View
  await fetch(`/api/cameras/${camId}/pause`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paused: false }),
  });
  const c = cameras.find(x => x.camera_id === camId);
  document.getElementById("live-modal-title").textContent = `Live Stream — ${c.camera_name} (Cam ${camId})`;
  document.getElementById("live-pause-btn").textContent = "Pause";
  document.getElementById("live-stream-img").src = `/api/cameras/${camId}/stream?t=${Date.now()}`;
  openModal("live-modal");
}

async function closeLiveModal() {
  if (liveCamId !== null) {
    await fetch(`/api/cameras/${liveCamId}/pause`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ paused: false }),
    });
  }
  liveCamId = null;
  document.getElementById("live-stream-img").src = "";
  closeModal("live-modal");
}

function openGatesFromLive() {
  const cid = liveCamId;
  if (cid === null) return;
  closeLiveModal();
  openGateModal(cid);
}

async function toggleLivePause() {
  if (liveCamId === null) return;
  const c = cameras.find(x => x.camera_id === liveCamId);
  const nextPaused = !(c && c.paused);
  await fetch(`/api/cameras/${liveCamId}/pause`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paused: nextPaused }),
  });
  document.getElementById("live-pause-btn").textContent = nextPaused ? "Play" : "Pause";
  await fetchState();
}

async function stepLiveCamera() {
  if (liveCamId === null) return;
  await fetch(`/api/cameras/${liveCamId}/step`, { method: "POST" });
  document.getElementById("live-pause-btn").textContent = "Play";
  await fetchState();
}

async function toggleGatePause() {
  if (gateCamId === null) return;
  const c = cameras.find(x => x.camera_id === gateCamId);
  const nextPaused = !(c && c.paused);
  await fetch(`/api/cameras/${gateCamId}/pause`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paused: nextPaused }),
  });
  document.getElementById("gate-pause-btn").textContent = nextPaused ? "Play" : "Pause";
  await fetchState();
  refreshSnapshot();
}

async function stepGateCamera() {
  if (gateCamId === null) return;
  await fetch(`/api/cameras/${gateCamId}/step`, { method: "POST" });
  document.getElementById("gate-pause-btn").textContent = "Play";
  setTimeout(refreshSnapshot, 180);
}

function openCameraModal(camId = null) {
  editingCamId = camId;
  document.getElementById("test-status").textContent = "";
  document.getElementById("test-preview").style.display = "none";
  if (camId === null) {
    document.getElementById("cam-modal-title").textContent = "Add Camera";
    document.getElementById("f-id").value = "";
    document.getElementById("f-name").value = "";
    document.getElementById("f-floor").value = 1;
    document.getElementById("f-url").value = "";
    document.getElementById("f-fps").value = 10;
    document.getElementById("f-model").value = "yolo26n.pt";
    document.getElementById("f-anchor").value = "torso";
    document.getElementById("f-stab").value = "AUTO";
  } else {
    const c = cameras.find(x => x.camera_id === camId);
    document.getElementById("cam-modal-title").textContent = `Edit Camera ${camId}`;
    document.getElementById("f-id").value = c.camera_id;
    document.getElementById("f-name").value = c.camera_name;
    document.getElementById("f-floor").value = c.floor_id;
    document.getElementById("f-url").value = c.rtsp_url_masked;
    document.getElementById("f-fps").value = c.inference_fps;
    document.getElementById("f-model").value = c.model_name;
    document.getElementById("f-anchor").value = c.anchor;
    document.getElementById("f-stab").value = c.stabilization_mode;
  }
  openModal("cam-modal");
}

async function uploadVideoFile(input) {
  if (!input.files || !input.files.length) return;
  const statusEl = document.getElementById("test-status");
  statusEl.textContent = "Uploading video...";
  const form = new FormData();
  form.append("file", input.files[0]);
  const res = await fetch("/api/videos/upload", { method: "POST", body: form });
  if (!res.ok) {
    statusEl.textContent = "Upload failed.";
    return;
  }
  const data = await res.json();
  document.getElementById("f-url").value = data.path;
  await testStream();
}

async function testStream() {
  const url = document.getElementById("f-url").value.trim();
  const statusEl = document.getElementById("test-status");
  const imgEl = document.getElementById("test-preview");
  statusEl.textContent = "Testing connection...";
  imgEl.style.display = "none";
  const res = await fetch("/api/cameras/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rtsp_url: url }),
  });
  const data = await res.json();
  if (data.ok) {
    statusEl.textContent = `Connected! Resolution: ${data.width}x${data.height}`;
    if (data.snapshot_b64) {
      imgEl.src = `data:image/jpeg;base64,${data.snapshot_b64}`;
      imgEl.style.display = "block";
    }
  } else {
    statusEl.textContent = `Failed: ${data.error}`;
  }
}

async function saveCamera() {
  const payload = {
    camera_name: document.getElementById("f-name").value.trim() || "New Camera",
    floor_id: Number(document.getElementById("f-floor").value) || 1,
    rtsp_url: document.getElementById("f-url").value.trim(),
    inference_fps: Number(document.getElementById("f-fps").value) || 10,
    model_name: document.getElementById("f-model").value,
    anchor: document.getElementById("f-anchor").value,
    stabilization_mode: document.getElementById("f-stab").value,
  };
  const url = editingCamId === null ? "/api/cameras" : `/api/cameras/${editingCamId}`;
  const method = editingCamId === null ? "POST" : "PUT";
  const res = await fetch(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json();
    alert(err.detail || "Failed to save camera");
    return;
  }
  closeModal("cam-modal");
  await fetchState();
}

async function toggleActive(camId, active) {
  const c = cameras.find(x => x.camera_id === camId);
  await fetch(`/api/cameras/${camId}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...c, rtsp_url: c.rtsp_url_masked, is_active: active }),
  });
  await fetchState();
}

async function deleteCamera(camId) {
  if (!confirm(`Delete Camera ${camId}?`)) return;
  await fetch(`/api/cameras/${camId}`, { method: "DELETE" });
  await fetchState();
}

function openGateModal(camId) {
  gateCamId = camId;
  const c = cameras.find(x => x.camera_id === camId);
  gateZones = JSON.parse(JSON.stringify(c.zones || []));
  pendingPt = null;
  document.getElementById("gate-modal-title").textContent = `Configure Gates — ${c.camera_name}`;
  openModal("gate-modal");
  refreshSnapshot();
  renderGateList();
}

function refreshSnapshot() {
  const img = new Image();
  img.onload = () => { snapImg = img; drawGateCanvas(); };
  img.onerror = () => { snapImg = null; drawGateCanvas(); };
  img.src = `/api/cameras/${gateCamId}/snapshot?raw=true&t=${Date.now()}`;
}

function drawGateCanvas() {
  const canvas = document.getElementById("gate-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (snapImg) {
    ctx.drawImage(snapImg, 0, 0, w, h);
  } else {
    ctx.fillStyle = "#111";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#98a2b3";
    ctx.font = "16px sans-serif";
    ctx.fillText("Waiting for camera snapshot... Click 'Refresh Snapshot'", 40, h / 2);
  }

  for (const z of gateZones) {
    const x1 = z.p1[0] * w, y1 = z.p1[1] * h;
    const x2 = z.p2[0] * w, y2 = z.p2[1] * h;
    const dx = x2 - x1, dy = y2 - y1;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len, ny = dx / len;
    const inIsPos = z.positive_cross_event === "ENTRY" || z.positive_cross_event === "TRANSFER_IN";
    const posCol = inIsPos ? "#32d583" : "#f97066";
    const negCol = inIsPos ? "#f97066" : "#32d583";

    if (z.gate_half_depth > 0) {
      const ox = (-(z.p2[1] - z.p1[1]) / (Math.hypot(z.p2[0] - z.p1[0], z.p2[1] - z.p1[1]) || 1)) * z.gate_half_depth * w;
      const oy = ((z.p2[0] - z.p1[0]) / (Math.hypot(z.p2[0] - z.p1[0], z.p2[1] - z.p1[1]) || 1)) * z.gate_half_depth * h;
      ctx.lineWidth = 2;
      ctx.strokeStyle = posCol;
      ctx.beginPath(); ctx.moveTo(x1 + ox, y1 + oy); ctx.lineTo(x2 + ox, y2 + oy); ctx.stroke();
      ctx.strokeStyle = negCol;
      ctx.beginPath(); ctx.moveTo(x1 - ox, y1 - oy); ctx.lineTo(x2 - ox, y2 - oy); ctx.stroke();
    }

    ctx.lineWidth = 3;
    ctx.strokeStyle = "#ffffff";
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();

    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 13px sans-serif";
    ctx.fillText(z.zone_name, x1 + 6, Math.max(18, my - 8));
    ctx.fillStyle = posCol;
    ctx.fillText(z.positive_cross_event, mx + nx * 24, my + ny * 24);
    ctx.fillStyle = negCol;
    ctx.fillText(z.negative_cross_event, mx - nx * 24, my - ny * 24);
  }

  if (pendingPt) {
    ctx.fillStyle = "#f97066";
    ctx.beginPath();
    ctx.arc(pendingPt[0] * w, pendingPt[1] * h, 6, 0, Math.PI * 2);
    ctx.fill();
  }
}

document.getElementById("gate-canvas").addEventListener("click", (e) => {
  const rect = e.target.getBoundingClientRect();
  const nx = Math.round(Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)) * 1000) / 1000;
  const ny = Math.round(Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)) * 1000) / 1000;
  if (!pendingPt) {
    pendingPt = [nx, ny];
  } else {
    const nextId = gateZones.reduce((m, z) => Math.max(m, z.zone_id), 0) + 1;
    gateZones.push({
      zone_id: nextId,
      zone_name: `Gate ${nextId}`,
      zone_type: "EXTERNAL_ENTRY_EXIT",
      p1: pendingPt,
      p2: [nx, ny],
      gate_half_depth: 0.02,
      positive_cross_event: "ENTRY",
      negative_cross_event: "EXIT",
      cooldown_sec: 0.3,
    });
    pendingPt = null;
    renderGateList();
  }
  drawGateCanvas();
});

function renderGateList() {
  const el = document.getElementById("gate-list");
  if (!gateZones.length) {
    el.innerHTML = `<div class="status-msg">No gates defined. Click 2 points on the image to add one.</div>`;
    return;
  }
  el.innerHTML = gateZones.map((z, idx) => `
    <div class="gate-item">
      <div style="display:flex; gap:6px; margin-bottom:6px;">
        <input value="${z.zone_name}" onchange="gateZones[${idx}].zone_name=this.value; drawGateCanvas();" />
        <button onclick="flipGate(${idx})">Flip</button>
        <button class="danger" onclick="deleteGate(${idx})">X</button>
      </div>
      <label>Gate Depth: ${z.gate_half_depth.toFixed(3)}</label>
      <input type="range" min="0.005" max="0.08" step="0.005" value="${z.gate_half_depth}"
        oninput="gateZones[${idx}].gate_half_depth=Number(this.value); renderGateList(); drawGateCanvas();" />
    </div>
  `).join("");
}

function flipGate(idx) {
  const z = gateZones[idx];
  [z.positive_cross_event, z.negative_cross_event] = [z.negative_cross_event, z.positive_cross_event];
  drawGateCanvas();
}
function deleteGate(idx) { gateZones.splice(idx, 1); renderGateList(); drawGateCanvas(); }
function clearAllGates() { gateZones = []; pendingPt = null; renderGateList(); drawGateCanvas(); }

async function saveGates() {
  await fetch(`/api/cameras/${gateCamId}/zones`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ zones: gateZones }),
  });
  closeModal("gate-modal");
  await fetchState();
}

let activeTab = "live";

function switchTab(tab) {
  activeTab = tab;
  document.getElementById("tab-live").style.display = tab === "live" ? "block" : "none";
  document.getElementById("tab-grid").style.display = tab === "grid" ? "block" : "none";
  document.getElementById("tab-history").style.display = tab === "history" ? "block" : "none";
  document.getElementById("tab-compute").style.display = tab === "compute" ? "block" : "none";
  document.getElementById("tab-btn-live").className = tab === "live" ? "tab-link primary" : "tab-link";
  document.getElementById("tab-btn-grid").className = tab === "grid" ? "tab-link primary" : "tab-link";
  document.getElementById("tab-btn-history").className = tab === "history" ? "tab-link primary" : "tab-link";
  document.getElementById("tab-btn-compute").className = tab === "compute" ? "tab-link primary" : "tab-link";
  if (tab === "grid") {
    renderLiveGrid(true);
  } else {
    // Release MJPEG connections when leaving the multi-cam grid
    document.getElementById("live-grid-container").innerHTML = "";
  }
  if (tab === "history") fetchHistory();
  if (tab === "compute") { fetchCompute(); recalcCompute(); }
}

let lastGridCamIds = "";

function renderLiveGrid(forceRebuild = false) {
  const container = document.getElementById("live-grid-container");
  const cols = Number(document.getElementById("grid-cols").value) || 2;
  container.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;

  const activeCams = cameras.filter(c => c.is_active);
  const idsKey = activeCams.map(c => c.camera_id).join(",");

  if (forceRebuild || idsKey !== lastGridCamIds) {
    lastGridCamIds = idsKey;
    if (!activeCams.length) {
      container.innerHTML = `<div class="card" style="color:var(--muted)">No active cameras. Add or enable cameras first.</div>`;
      return;
    }
    container.innerHTML = activeCams.map(c => `
      <div class="card" style="padding:12px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
          <div><strong>${c.camera_name}</strong> <span style="color:var(--muted); font-size:12px;">(#${c.camera_id} · Floor ${c.floor_id})</span></div>
          <span id="grid-status-${c.camera_id}" class="badge ${c.status === "ONLINE" ? "b-online" : "b-offline"}">${c.status}</span>
        </div>
        <img src="/api/cameras/${c.camera_id}/stream?t=${Date.now()}" style="width:100%; border-radius:6px; background:#000; min-height:200px; object-fit:contain;" />
        <div style="display:flex; justify-content:space-between; align-items:center; margin-top:8px; font-size:12px;">
          <div id="grid-counts-${c.camera_id}">
            IN: <span class="c-green">${c.entries}</span> | OUT: <span class="c-red">${c.exits}</span> | Occ: <span class="c-amber">${c.occupancy}</span> | ${c.avg_latency_ms || 0}ms
          </div>
          <div class="actions">
            <button id="grid-pause-${c.camera_id}" onclick="toggleCamPause(${c.camera_id})">${c.paused ? "Play" : "Pause"}</button>
            <button onclick="stepCam(${c.camera_id})">+1</button>
            <button onclick="openGateModal(${c.camera_id})">Lines</button>
          </div>
        </div>
      </div>
    `).join("");
    return;
  }

  // Update stats badges without reloading the <img> MJPEG streams
  for (const c of activeCams) {
    const stEl = document.getElementById(`grid-status-${c.camera_id}`);
    const cntEl = document.getElementById(`grid-counts-${c.camera_id}`);
    const pEl = document.getElementById(`grid-pause-${c.camera_id}`);
    if (stEl) {
      stEl.textContent = c.status;
      stEl.className = `badge ${c.status === "ONLINE" ? "b-online" : "b-offline"}`;
    }
    if (cntEl) {
      cntEl.innerHTML = `IN: <span class="c-green">${c.entries}</span> | OUT: <span class="c-red">${c.exits}</span> | Occ: <span class="c-amber">${c.occupancy}</span> | ${c.avg_latency_ms || 0}ms`;
    }
    if (pEl) {
      pEl.textContent = c.paused ? "Play" : "Pause";
    }
  }
}

async function toggleCamPause(camId) {
  const c = cameras.find(x => x.camera_id === camId);
  const nextPaused = !(c && c.paused);
  await fetch(`/api/cameras/${camId}/pause`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paused: nextPaused }),
  });
  await fetchState();
}

async function stepCam(camId) {
  await fetch(`/api/cameras/${camId}/step`, { method: "POST" });
  await fetchState();
}

async function fetchCompute() {
  const res = await fetch("/api/compute");
  const d = await res.json();
  document.getElementById("cmp-cpu").textContent = `${d.cpu_percent}% (${d.cpu_cores}c)`;
  document.getElementById("cmp-ram").textContent = `${d.process_ram_mb} MB`;
  document.getElementById("cmp-fps").textContent = `${d.total_actual_fps} FPS`;
  document.getElementById("cmp-cap").textContent = `${d.est_max_cams_this_host} cams (~${d.mean_latency_ms}ms)`;

  const tbody = document.getElementById("compute-tbody");
  tbody.innerHTML = (d.cameras || []).length
    ? d.cameras.map(c => `<tr>
        <td><strong>${c.camera_name}</strong> (#${c.camera_id})</td>
        <td>${c.model_name} @ ${c.imgsz}px</td>
        <td>${c.target_fps} / <strong>${c.actual_fps}</strong> FPS</td>
        <td>${c.avg_latency_ms} ms</td>
        <td>${c.core_load_pct}%</td>
        <td>${c.status}</td>
      </tr>`).join("")
    : `<tr><td colspan="6" style="color:var(--muted)">No cameras configured yet.</td></tr>`;
}

function recalcCompute() {
  const cams = Math.max(1, Number(document.getElementById("calc-cams").value) || 1);
  const fps = Math.max(1, Number(document.getElementById("calc-fps").value) || 1);
  const model = document.getElementById("calc-model").value;
  const mbps = Math.max(0.5, Number(document.getElementById("calc-mbps").value) || 2.5);

  const totalFps = cams * fps;
  const l4Throughput = model === "yolo26s" ? 170 : (model === "11n-head" ? 320 : 300);
  const l4Gpus = Math.max(1, Math.ceil(totalFps / l4Throughput));
  const servers = Math.max(1, Math.ceil(l4Gpus / 4));
  const cpuCores = servers * 16;
  const ramGb = servers * 64;
  const bwMbps = Math.round(cams * mbps);
  const estInrLakhs = (servers * 3.0 + l4Gpus * 2.5).toFixed(1);

  document.getElementById("calc-output").innerHTML = `
    <div class="card"><div class="kpi-label">Total Inference</div><div class="kpi-val c-green" style="font-size:20px">${totalFps} FPS</div></div>
    <div class="card"><div class="kpi-label">LAN Bandwidth</div><div class="kpi-val" style="font-size:20px">${bwMbps} Mbps</div></div>
    <div class="card"><div class="kpi-label">NVIDIA L4 GPUs</div><div class="kpi-val c-amber" style="font-size:20px">${l4Gpus}× L4</div></div>
    <div class="card"><div class="kpi-label">Edge CPU / RAM</div><div class="kpi-val" style="font-size:18px">${cpuCores}c / ${ramGb} GB</div></div>
    <div class="card"><div class="kpi-label">Est. Hardware</div><div class="kpi-val c-green" style="font-size:18px">~₹${estInrLakhs}L</div></div>
  `;
}

async function fetchHistory() {
  const [dbRes, ffRes, evRes] = await Promise.all([
    fetch("/api/health/db"),
    fetch("/api/reports/footfall"),
    fetch("/api/events?limit=50"),
  ]);
  const db = await dbRes.json();
  const ff = await ffRes.json();
  const ev = await evRes.json();

  document.getElementById("db-info").textContent = db.enabled
    ? `${db.db_path} | Events: ${db.counting_events} | History Snapshots: ${db.occupancy_history}`
    : "SQLite persistence disabled";

  const ffBody = document.getElementById("footfall-tbody");
  ffBody.innerHTML = (ff.floors || []).length
    ? ff.floors.map(f => `<tr><td>Floor ${f.FloorId}</td><td class="c-green">${f.TotalIn}</td><td class="c-red">${f.TotalOut}</td><td class="c-green">${f.CurrentlyInside ?? 0}</td><td class="c-amber"><strong>${f.NetOccupancy ?? Math.max(0, f.TotalIn - f.TotalOut)}</strong></td><td>${f.TotalEvents}</td></tr>`).join("")
    : `<tr><td colspan="6" style="color:var(--muted)">No events recorded yet.</td></tr>`;

  const evBody = document.getElementById("events-tbody");
  evBody.innerHTML = (ev.events || []).length
    ? ev.events.map(e => {
        const cls = (e.EventType === "ENTRY" || e.EventType === "TRANSFER_IN") ? "b-online" : "b-offline";
        const localTime = new Date(e.EventTimestamp).toLocaleString();
        return `<tr>
          <td>${localTime}</td>
          <td>Cam ${e.CameraId}</td>
          <td>Floor ${e.FloorId}</td>
          <td>Zone ${e.ZoneId}</td>
          <td>${e.TrackingId}</td>
          <td><span class="badge ${cls}">${e.EventType}</span></td>
          <td><code>${e.EventId.slice(0, 8)}...</code></td>
        </tr>`;
      }).join("")
    : `<tr><td colspan="7" style="color:var(--muted)">No counting events recorded yet.</td></tr>`;
}

if (window.location.hash === "#grid") {
  switchTab("grid");
} else if (window.location.hash === "#history") {
  switchTab("history");
} else if (window.location.hash === "#compute") {
  switchTab("compute");
}
fetchState().then(() => { if (activeTab === "grid") renderLiveGrid(true); });
setInterval(() => {
  fetchState().then(() => { if (activeTab === "grid") renderLiveGrid(false); });
  if (activeTab === "history") fetchHistory();
  if (activeTab === "compute") fetchCompute();
}, 2000);
