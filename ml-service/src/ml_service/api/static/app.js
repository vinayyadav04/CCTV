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
  const dedupEl = document.getElementById("topo-dedup");
  if (dedupEl) dedupEl.textContent = occData.deduplicated_active_visitors ?? 0;

  if (liveCamId !== null) {
    const lc = cameras.find(x => x.camera_id === liveCamId);
    if (lc) {
      document.getElementById("live-counts-badge").textContent = `IN: ${lc.entries} | OUT: ${lc.exits} | Occ: ${lc.occupancy}`;
      document.getElementById("live-pause-btn").textContent = lc.paused ? "Play" : "Pause";
    }
  }
  populateFloorFilters();
  renderCameraTable();
}

function populateFloorFilters() {
  const floors = [...new Set(cameras.map(c => c.floor_id))].sort((a, b) => a - b);
  for (const id of ["live-floor-filter", "grid-floor-filter"]) {
    const el = document.getElementById(id);
    if (!el) continue;
    const prev = el.value;
    el.innerHTML = `<option value="">All Floors</option>` + floors.map(f => `<option value="${f}">Floor ${f}</option>`).join("");
    if (prev && floors.map(String).includes(prev)) el.value = prev;
  }
}

function renderCameraTable() {
  const q = (document.getElementById("live-search")?.value || "").trim().toLowerCase();
  const floorVal = document.getElementById("live-floor-filter")?.value || "";
  const filtered = cameras.filter(c => {
    if (floorVal && String(c.floor_id) !== floorVal) return false;
    if (q && !c.camera_name.toLowerCase().includes(q) && !String(c.camera_id).includes(q)) return false;
    return true;
  });
  const tbody = document.getElementById("camera-tbody");
  tbody.innerHTML = filtered.map(c => {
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
    document.getElementById("f-user").value = "";
    document.getElementById("f-pass").value = "";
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
    document.getElementById("f-user").value = "";
    document.getElementById("f-pass").value = "";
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
  const rtsp_username = document.getElementById("f-user").value.trim();
  const rtsp_password = document.getElementById("f-pass").value;
  const statusEl = document.getElementById("test-status");
  const imgEl = document.getElementById("test-preview");
  statusEl.textContent = "Testing connection...";
  imgEl.style.display = "none";
  const res = await fetch("/api/cameras/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rtsp_url: url, rtsp_username, rtsp_password }),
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
    rtsp_username: document.getElementById("f-user").value.trim(),
    rtsp_password: document.getElementById("f-pass").value,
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

function openBulkModal() {
  document.getElementById("nvr-status").textContent = "";
  document.getElementById("csv-status").textContent = "";
  openModal("bulk-modal");
}

async function submitBulkNvr() {
  const st = document.getElementById("nvr-status");
  st.textContent = "Generating channels...";
  const payload = {
    brand: document.getElementById("nvr-brand").value,
    nvr_ip: document.getElementById("nvr-ip").value.trim(),
    port: Number(document.getElementById("nvr-port").value) || 554,
    floor_id: Number(document.getElementById("nvr-floor").value) || 1,
    username: document.getElementById("nvr-user").value.trim(),
    password: document.getElementById("nvr-pass").value,
    start_channel: Number(document.getElementById("nvr-start").value) || 1,
    end_channel: Number(document.getElementById("nvr-end").value) || 16,
    name_prefix: document.getElementById("nvr-prefix").value.trim() || "NVR Cam",
    inference_fps: Number(document.getElementById("nvr-fps").value) || 5,
  };
  const res = await fetch("/api/cameras/bulk-nvr", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    st.textContent = data.detail || "Failed to generate channels.";
    return;
  }
  st.textContent = `Added ${data.added_count} cameras!`;
  await fetchState();
}

async function uploadBulkCsv() {
  const inp = document.getElementById("csv-file");
  const st = document.getElementById("csv-status");
  if (!inp.files || !inp.files.length) return alert("Select a CSV file first.");
  st.textContent = "Importing CSV...";
  const form = new FormData();
  form.append("file", inp.files[0]);
  const res = await fetch("/api/cameras/import-csv", { method: "POST", body: form });
  const data = await res.json();
  if (!res.ok) {
    st.textContent = data.detail || "CSV import failed.";
    return;
  }
  st.textContent = `Imported ${data.added_count} cameras!`;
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
      use_floor_plane: false,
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
      <label style="display:flex; align-items:center; gap:6px; margin-top:6px;">
        <input type="checkbox" style="width:auto;" ${z.use_floor_plane ? "checked" : ""}
          onchange="gateZones[${idx}].use_floor_plane=this.checked;" />
        3D Floor-Plane Perspective (4-pt Homography)
      </label>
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
  document.getElementById("tab-topology").style.display = tab === "topology" ? "block" : "none";
  document.getElementById("tab-history").style.display = tab === "history" ? "block" : "none";
  document.getElementById("tab-compute").style.display = tab === "compute" ? "block" : "none";
  document.getElementById("tab-btn-live").className = tab === "live" ? "tab-link primary" : "tab-link";
  document.getElementById("tab-btn-grid").className = tab === "grid" ? "tab-link primary" : "tab-link";
  document.getElementById("tab-btn-topology").className = tab === "topology" ? "tab-link primary" : "tab-link";
  document.getElementById("tab-btn-history").className = tab === "history" ? "tab-link primary" : "tab-link";
  document.getElementById("tab-btn-compute").className = tab === "compute" ? "tab-link primary" : "tab-link";
  if (tab === "grid") {
    renderLiveGrid(true);
  } else {
    stopGridPolling();
    document.getElementById("live-grid-container").innerHTML = "";
    lastGridCamIds = "";
  }
  if (tab === "topology") fetchTopology();
  if (tab === "history") fetchHistory();
  if (tab === "compute") { fetchCompute(); recalcCompute(); }
}

let lastGridCamIds = "";
let gridPage = 1;
let gridTimers = {};
let gridWs = null;
let gridBlobUrls = {};

function stopGridPolling() {
  for (const cid of Object.keys(gridTimers)) {
    clearTimeout(gridTimers[cid]);
  }
  gridTimers = {};
  if (gridWs) {
    try { gridWs.close(); } catch (_) {}
    gridWs = null;
  }
  for (const url of Object.values(gridBlobUrls)) {
    URL.revokeObjectURL(url);
  }
  gridBlobUrls = {};
}

function ensureGridWebSocket(camIds) {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  if (gridWs && gridWs.readyState === WebSocket.OPEN) {
    gridWs.send(JSON.stringify({ subscribe: camIds, fps: 4 }));
    return;
  }
  if (gridWs && gridWs.readyState === WebSocket.CONNECTING) return;

  gridWs = new WebSocket(`${proto}//${location.host}/ws/grid`);
  gridWs.binaryType = "arraybuffer";
  gridWs.onopen = () => {
    if (activeTab === "grid") {
      gridWs.send(JSON.stringify({ subscribe: camIds, fps: 4 }));
    }
  };
  gridWs.onmessage = (ev) => {
    if (!(ev.data instanceof ArrayBuffer) || ev.data.byteLength <= 4) return;
    const view = new DataView(ev.data);
    const camId = view.getUint32(0, false);
    const imgEl = document.getElementById(`grid-img-${camId}`);
    if (!imgEl) return;
    const blob = new Blob([ev.data.slice(4)], { type: "image/jpeg" });
    const nextUrl = URL.createObjectURL(blob);
    if (gridBlobUrls[camId]) URL.revokeObjectURL(gridBlobUrls[camId]);
    gridBlobUrls[camId] = nextUrl;
    imgEl.src = nextUrl;
  };
  gridWs.onerror = () => {
    // Fallback to snapshot polling if WS fails
    for (const cid of camIds) pollGridTile(cid);
  };
}

function changeGridPage(delta) {
  gridPage = Math.max(1, gridPage + delta);
  renderLiveGrid(true);
}

function pollGridTile(camId) {
  if (activeTab !== "grid") return;
  const imgEl = document.getElementById(`grid-img-${camId}`);
  if (!imgEl) return;
  const cam = cameras.find(x => x.camera_id === camId);
  if (!cam || cam.status !== "ONLINE") {
    gridTimers[camId] = setTimeout(() => pollGridTile(camId), 1000);
    return;
  }
  const loader = new Image();
  loader.onload = () => {
    if (activeTab === "grid" && document.getElementById(`grid-img-${camId}`)) {
      imgEl.src = loader.src;
      gridTimers[camId] = setTimeout(() => pollGridTile(camId), 200);
    }
  };
  loader.onerror = () => {
    if (activeTab === "grid" && document.getElementById(`grid-img-${camId}`)) {
      gridTimers[camId] = setTimeout(() => pollGridTile(camId), 800);
    }
  };
  loader.src = `/api/cameras/${camId}/snapshot?raw=false&t=${Date.now()}`;
}

function renderLiveGrid(forceRebuild = false) {
  const container = document.getElementById("live-grid-container");
  const cols = Number(document.getElementById("grid-cols").value) || 2;
  const pageSize = Number(document.getElementById("grid-page-size").value) || 6;
  const onlineOnly = document.getElementById("grid-online-only").checked;
  const q = (document.getElementById("grid-search")?.value || "").trim().toLowerCase();
  const floorVal = document.getElementById("grid-floor-filter")?.value || "";
  container.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;

  let activeCams = cameras.filter(c => c.is_active);
  if (onlineOnly) activeCams = activeCams.filter(c => c.status === "ONLINE");
  if (floorVal) activeCams = activeCams.filter(c => String(c.floor_id) === floorVal);
  if (q) activeCams = activeCams.filter(c => c.camera_name.toLowerCase().includes(q) || String(c.camera_id).includes(q));

  const totalPages = Math.max(1, Math.ceil(activeCams.length / pageSize));
  if (gridPage > totalPages) gridPage = totalPages;
  const pageEl = document.getElementById("grid-page-info");
  if (pageEl) pageEl.textContent = `Page ${gridPage} / ${totalPages} (${activeCams.length} cams)`;

  const start = (gridPage - 1) * pageSize;
  const visibleCams = activeCams.slice(start, start + pageSize);
  const visibleIds = visibleCams.map(c => c.camera_id);
  const idsKey = visibleIds.join(",");

  if (forceRebuild || idsKey !== lastGridCamIds) {
    stopGridPolling();
    lastGridCamIds = idsKey;
    if (!visibleCams.length) {
      container.innerHTML = `<div class="card" style="color:var(--muted)">No matching active cameras.</div>`;
      return;
    }
    container.innerHTML = visibleCams.map(c => `
      <div class="card" style="padding:12px;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
          <div><strong>${c.camera_name}</strong> <span style="color:var(--muted); font-size:12px;">(#${c.camera_id} · Floor ${c.floor_id})</span></div>
          <span id="grid-status-${c.camera_id}" class="badge ${c.status === "ONLINE" ? "b-online" : "b-offline"}">${c.status}</span>
        </div>
        <img id="grid-img-${c.camera_id}" style="width:100%; border-radius:6px; background:#000; min-height:200px; object-fit:contain;" />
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
    ensureGridWebSocket(visibleIds);
    return;
  }

  ensureGridWebSocket(visibleIds);

  // Update stats badges without reloading images
  for (const c of visibleCams) {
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
        const trackDisplay = e.GlobalTrackId ? `G:${e.GlobalTrackId} (L:${e.TrackingId})` : `${e.TrackingId}`;
        return `<tr>
          <td>${localTime}</td>
          <td>Cam ${e.CameraId}</td>
          <td>Floor ${e.FloorId}</td>
          <td>Zone ${e.ZoneId}</td>
          <td>${trackDisplay}</td>
          <td><span class="badge ${cls}">${e.EventType}</span></td>
          <td><code>${e.EventId.slice(0, 8)}...</code></td>
        </tr>`;
      }).join("")
    : `<tr><td colspan="7" style="color:var(--muted)">No counting events recorded yet.</td></tr>`;
}

let topologyState = { links: [], homographies: [] };
let homoPoints = [];
let homoSnapImg = null;

async function fetchTopology() {
  const res = await fetch("/api/topology");
  topologyState = await res.json();
  renderTopologyUI();
}

function renderTopologyUI() {
  const opts = cameras.map(c => `<option value="${c.camera_id}">Cam ${c.camera_id} — ${c.camera_name}</option>`).join("");
  for (const id of ["topo-src", "topo-dst", "homo-cam"]) {
    const el = document.getElementById(id);
    const prev = el.value;
    el.innerHTML = opts;
    if (prev && cameras.some(c => String(c.camera_id) === prev)) el.value = prev;
  }
  document.getElementById("topo-link-count").textContent = (topologyState.links || []).length;
  document.getElementById("topo-homo-count").textContent = (topologyState.homographies || []).length;

  const lBody = document.getElementById("topo-links-tbody");
  lBody.innerHTML = (topologyState.links || []).length
    ? topologyState.links.map((l, idx) => `<tr>
        <td>Cam ${l.source_camera_id} ${l.bidirectional ? "↔" : "→"} Cam ${l.target_camera_id}</td>
        <td><span class="badge b-online">${l.link_type}</span></td>
        <td>${l.min_travel_sec}–${l.max_travel_sec}s</td>
        <td><button class="danger" onclick="deleteTopologyLink(${idx})">Remove</button></td>
      </tr>`).join("")
    : `<tr><td colspan="4" style="color:var(--muted)">No camera links configured yet.</td></tr>`;

  const hBody = document.getElementById("homo-tbody");
  hBody.innerHTML = (topologyState.homographies || []).length
    ? topologyState.homographies.map((h, idx) => `<tr>
        <td>Cam ${h.camera_id}</td>
        <td>${h.zone_group}</td>
        <td><button class="danger" onclick="deleteHomography(${idx})">Remove</button></td>
      </tr>`).join("")
    : `<tr><td colspan="3" style="color:var(--muted)">No floor homographies calibrated yet.</td></tr>`;

  loadHomoSnapshot();
}

async function saveTopologyState() {
  const res = await fetch("/api/topology", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(topologyState),
  });
  topologyState = await res.json();
  renderTopologyUI();
}

async function addTopologyLink() {
  const src = Number(document.getElementById("topo-src").value);
  const dst = Number(document.getElementById("topo-dst").value);
  if (!src || !dst || src === dst) return alert("Select two different cameras.");
  topologyState.links = topologyState.links || [];
  topologyState.links.push({
    source_camera_id: src,
    target_camera_id: dst,
    link_type: document.getElementById("topo-type").value,
    min_travel_sec: Number(document.getElementById("topo-min-t").value) || 0,
    max_travel_sec: Number(document.getElementById("topo-max-t").value) || 25,
    bidirectional: document.getElementById("topo-bidir").checked,
  });
  await saveTopologyState();
}

async function deleteTopologyLink(idx) {
  topologyState.links.splice(idx, 1);
  await saveTopologyState();
}

async function linkAllSameFloorOverlapping() {
  if (cameras.length < 2) return alert("Need at least 2 cameras.");
  topologyState.links = topologyState.links || [];
  const exists = (a, b) => topologyState.links.some(
    l => (l.source_camera_id === a && l.target_camera_id === b) || (l.bidirectional && l.source_camera_id === b && l.target_camera_id === a)
  );
  let added = 0;
  for (let i = 0; i < cameras.length; i++) {
    for (let j = i + 1; j < cameras.length; j++) {
      if (cameras[i].floor_id !== cameras[j].floor_id) continue;
      const a = cameras[i].camera_id;
      const b = cameras[j].camera_id;
      if (!exists(a, b)) {
        topologyState.links.push({
          source_camera_id: a,
          target_camera_id: b,
          link_type: "OVERLAPPING",
          min_travel_sec: 0.0,
          max_travel_sec: 2.0,
          bidirectional: true,
        });
        added++;
      }
    }
  }
  if (added > 0) {
    await saveTopologyState();
  }
}

function loadHomoSnapshot() {
  const camId = document.getElementById("homo-cam").value;
  if (!camId) return;
  const img = new Image();
  img.onload = () => { homoSnapImg = img; drawHomoCanvas(); };
  img.src = `/api/cameras/${camId}/snapshot?raw=true&t=${Date.now()}`;
}

function drawHomoCanvas() {
  const canvas = document.getElementById("homo-canvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (homoSnapImg) {
    ctx.drawImage(homoSnapImg, 0, 0, canvas.width, canvas.height);
  } else {
    ctx.fillStyle = "#111";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
  const pts = homoPoints.map(([nx, ny]) => [nx * canvas.width, ny * canvas.height]);
  if (pts.length > 1) {
    ctx.strokeStyle = "#32d583";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    if (pts.length === 4) ctx.closePath();
    ctx.stroke();
  }
  pts.forEach(([x, y], i) => {
    ctx.fillStyle = "#3b82f6";
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.font = "bold 12px sans-serif";
    ctx.fillText(`P${i + 1}`, x + 8, y - 6);
  });
  document.getElementById("homo-hint").textContent =
    homoPoints.length < 4
      ? `Click 4 floor reference corners on the snapshot (${homoPoints.length}/4 selected).`
      : "4 points selected! Verify Floor X,Y coords and click Save Floor Calibration.";
}

document.getElementById("homo-canvas").addEventListener("click", (ev) => {
  if (homoPoints.length >= 4) return;
  const canvas = ev.target;
  const rect = canvas.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
  homoPoints.push([Number(nx.toFixed(4)), Number(ny.toFixed(4))]);
  drawHomoCanvas();
});

function resetHomoPoints() {
  homoPoints = [];
  drawHomoCanvas();
}

async function saveCameraHomography() {
  const camId = Number(document.getElementById("homo-cam").value);
  if (!camId || homoPoints.length !== 4) return alert("Click 4 floor points on the camera snapshot first.");
  const floorPts = [0, 1, 2, 3].map(i => {
    const parts = (document.getElementById(`hf-${i}`).value || "0,0").split(",").map(Number);
    return [parts[0] || 0, parts[1] || 0];
  });
  const zoneGroup = document.getElementById("homo-group").value.trim() || "default";
  topologyState.homographies = (topologyState.homographies || []).filter(h => h.camera_id !== camId);
  topologyState.homographies.push({
    camera_id: camId,
    zone_group: zoneGroup,
    image_points: homoPoints,
    floor_points: floorPts,
  });
  homoPoints = [];
  await saveTopologyState();
}

async function deleteHomography(idx) {
  topologyState.homographies.splice(idx, 1);
  await saveTopologyState();
}

if (window.location.hash === "#grid") {
  switchTab("grid");
} else if (window.location.hash === "#topology") {
  switchTab("topology");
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
