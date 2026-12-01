/** Main UI Controller for AegisEO Disaster Assessment & Response System. */

import { computeGeoreference, fetchScenarios, runAssessment } from "./api.js";
import { GISMapViewer } from "./gis_map.js";
import { UAVVideoPlayer } from "./uav_player.js";

const state = {
  scenarios: [],
  edgeProfiles: {},
  assessment: null,
  activeFrameIndex: 0,
  selectedDetection: null,
  playTimer: null,
};

const els = {
  scenarioSelect: document.getElementById("scenarioSelect"),
  edgeProfileSelect: document.getElementById("edgeProfileSelect"),
  confSlider: document.getElementById("confSlider"),
  confValue: document.getElementById("confValue"),
  runPipelineBtn: document.getElementById("runPipelineBtn"),
  themeToggleBtn: document.getElementById("themeToggleBtn"),
  statusAnnouncer: document.getElementById("statusAnnouncer"),

  kpiTrapped: document.getElementById("kpiTrapped"),
  kpiTrappedSub: document.getElementById("kpiTrappedSub"),
  kpiBuildings: document.getElementById("kpiBuildings"),
  kpiRoadsSub: document.getElementById("kpiRoadsSub"),
  kpiMpe: document.getElementById("kpiMpe"),
  kpiMpeBadge: document.getElementById("kpiMpeBadge"),
  kpiFps: document.getElementById("kpiFps"),
  kpiLatencySub: document.getElementById("kpiLatencySub"),
  kpiSatDelta: document.getElementById("kpiSatDelta"),
  kpiSatCloud: document.getElementById("kpiSatCloud"),

  uavCanvas: document.getElementById("uavCanvas"),
  uavTelemetryLine: document.getElementById("uavTelemetryLine"),
  uavPlayBtn: document.getElementById("uavPlayBtn"),
  uavPrevBtn: document.getElementById("uavPrevBtn"),
  uavNextBtn: document.getElementById("uavNextBtn"),
  uavScrubber: document.getElementById("uavScrubber"),
  uavFrameCounter: document.getElementById("uavFrameCounter"),
  toggleBoxes: document.getElementById("toggleBoxes"),
  downloadFrameBtn: document.getElementById("downloadFrameBtn"),
  frameDetectionButtons: document.getElementById("frameDetectionButtons"),

  gisCanvas: document.getElementById("gisCanvas"),
  isroMissionLine: document.getElementById("isroMissionLine"),
  satLayerSelect: document.getElementById("satLayerSelect"),
  layerRoads: document.getElementById("layerRoads"),
  layerFov: document.getElementById("layerFov"),
  layerRoutes: document.getElementById("layerRoutes"),
  mapZoomInBtn: document.getElementById("mapZoomInBtn"),
  mapZoomOutBtn: document.getElementById("mapZoomOutBtn"),
  mapResetBtn: document.getElementById("mapResetBtn"),
  mapSelectionReadout: document.getElementById("mapSelectionReadout"),

  agentTraceList: document.getElementById("agentTraceList"),
  pipelineLatencyNote: document.getElementById("pipelineLatencyNote"),
  resourceForm: document.getElementById("resourceForm"),
  resTeams: document.getElementById("resTeams"),
  resBoats: document.getElementById("resBoats"),
  resAmbulances: document.getElementById("resAmbulances"),
  resHelicopters: document.getElementById("resHelicopters"),
  resKits: document.getElementById("resKits"),
  reserveSummary: document.getElementById("reserveSummary"),
  deploymentsContainer: document.getElementById("deploymentsContainer"),

  accuracyPassBadge: document.getElementById("accuracyPassBadge"),
  accMpe: document.getElementById("accMpe"),
  accRmse: document.getElementById("accRmse"),
  accP95: document.getElementById("accP95"),
  accMax: document.getElementById("accMax"),
  accuracyTableBody: document.getElementById("accuracyTableBody"),
  georefCalcForm: document.getElementById("georefCalcForm"),
  georefOutputBox: document.getElementById("georefOutputBox"),

  classFilterSelect: document.getElementById("classFilterSelect"),
  searchRecordsInput: document.getElementById("searchRecordsInput"),
  filterClassResetBtn: document.getElementById("filterClassResetBtn"),
  downloadGeojsonLink: document.getElementById("downloadGeojsonLink"),
  downloadCsvLink: document.getElementById("downloadCsvLink"),
  recordsTableBody: document.getElementById("recordsTableBody"),
};

const uavPlayer = new UAVVideoPlayer(els.uavCanvas, handleSelectDetection);
const gisMap = new GISMapViewer(els.gisCanvas, handleSelectDetection);

function announce(message) {
  els.statusAnnouncer.textContent = message;
}

function makeEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

function setupTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function activateTab(targetTab) {
    for (const tab of tabs) {
      const active = tab === targetTab;
      tab.setAttribute("aria-selected", active ? "true" : "false");
      tab.tabIndex = active ? 0 : -1;
    }
    for (const panel of panels) {
      panel.hidden = panel.id !== targetTab.getAttribute("aria-controls");
    }
    targetTab.focus();
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateTab(tab));
    tab.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") activateTab(tabs[(idx + 1) % tabs.length]);
      else if (e.key === "ArrowLeft") activateTab(tabs[(idx - 1 + tabs.length) % tabs.length]);
      else if (e.key === "Home") activateTab(tabs[0]);
      else if (e.key === "End") activateTab(tabs[tabs.length - 1]);
    });
  });
}

function handleSelectDetection(det) {
  state.selectedDetection = det;
  if (det.frame_index !== undefined && det.frame_index !== state.activeFrameIndex) {
    state.activeFrameIndex = det.frame_index;
    els.uavScrubber.value = String(det.frame_index);
  }
  syncVisualizers();
  populateGeorefFormFromDetection(det);
  els.mapSelectionReadout.textContent =
    `Selected ${det.id} (${det.object_class} — ${det.label}): ` +
    `Georeferenced (${det.lat.toFixed(6)}, ${det.lon.toFixed(6)}), ` +
    `Slant Range ${det.slant_range_m} m, Uncertainty ±${det.estimated_uncertainty_m} m.`;
  announce(`Selected ${det.object_class} ${det.label}`);
}

function populateGeorefFormFromDetection(det) {
  if (!state.assessment || !det) return;
  const frame = state.assessment.frames[det.frame_index] || state.assessment.frames[0];
  const tel = frame.telemetry;
  const intr = state.assessment.scenario.intrinsics;

  document.getElementById("geoLat").value = tel.lat;
  document.getElementById("geoLon").value = tel.lon;
  document.getElementById("geoAlt").value = tel.altitude_m;
  document.getElementById("geoGnd").value = tel.ground_elevation_m;
  document.getElementById("geoYaw").value = tel.yaw_deg;
  document.getElementById("geoPitch").value = tel.pitch_deg;
  document.getElementById("geoRoll").value = tel.roll_deg;
  document.getElementById("geoFocal").value = intr.focal_length_mm;
  document.getElementById("geoK1").value = intr.k1;
  document.getElementById("geoBoxX").value = det.bbox.x;
  document.getElementById("geoBoxY").value = det.bbox.y;
  document.getElementById("geoBoxW").value = det.bbox.w;
  document.getElementById("geoBoxH").value = det.bbox.h;
  document.getElementById("geoGtLat").value = det.gt_lat ?? "";
  document.getElementById("geoGtLon").value = det.gt_lon ?? "";
}

function syncVisualizers() {
  if (!state.assessment) return;
  const frames = state.assessment.frames;
  const idx = Math.max(0, Math.min(frames.length - 1, state.activeFrameIndex));
  state.activeFrameIndex = idx;
  const frame = frames[idx];

  els.uavScrubber.max = String(Math.max(0, frames.length - 1));
  els.uavScrubber.value = String(idx);
  els.uavFrameCounter.textContent = `${idx + 1} / ${frames.length}`;
  els.uavTelemetryLine.textContent =
    `${frame.frame_id} | GNSS (${frame.telemetry.lat.toFixed(5)}, ${frame.telemetry.lon.toFixed(5)}) | ` +
    `Alt ${frame.telemetry.altitude_m} m | Yaw ${frame.telemetry.yaw_deg}° Pitch ${frame.telemetry.pitch_deg}°`;

  uavPlayer.setState({
    frame,
    scenario: state.assessment.scenario,
    edgeTelemetry: state.assessment.edge_telemetry,
    showBoxes: els.toggleBoxes.checked,
    selectedId: state.selectedDetection ? state.selectedDetection.id : null,
  });

  gisMap.setState({
    data: state.assessment,
    activeFrameIndex: idx,
    selectedId: state.selectedDetection ? state.selectedDetection.id : null,
    satLayer: els.satLayerSelect.value,
    showRoads: els.layerRoads.checked,
    showFov: els.layerFov.checked,
    showRoutes: els.layerRoutes.checked,
  });

  renderFrameDetectionChips(frame);
}

function renderFrameDetectionChips(frame) {
  els.frameDetectionButtons.replaceChildren();
  for (const det of frame.detections) {
    const btn = makeEl(
      "button",
      `det-chip ${state.selectedDetection && state.selectedDetection.id === det.id ? "active" : ""}`,
      `${det.object_class}: ${det.label} (${Math.round(det.confidence * 100)}%)`
    );
    btn.type = "button";
    btn.addEventListener("click", () => handleSelectDetection(det));
    els.frameDetectionButtons.appendChild(btn);
  }
}

function renderAssessment(data) {
  state.assessment = data;
  state.activeFrameIndex = 0;

  const firstDet = data.frames[0]?.detections[0] || data.georef_records[0] || null;
  state.selectedDetection = firstDet;
  if (firstDet) populateGeorefFormFromDetection(firstDet);

  // KPI strip
  const totalTrapped = data.ranked_sectors.reduce((acc, s) => acc + s.trapped_people, 0);
  const totalBuildings = data.ranked_sectors.reduce((acc, s) => acc + s.damaged_buildings, 0);
  const roadMetric = data.agent_trace[1]?.metrics || { blocked: 0, restricted: 0 };
  els.kpiTrapped.textContent = String(totalTrapped);
  els.kpiTrappedSub.textContent = `Across ${data.ranked_sectors.length} prioritized sectors`;
  els.kpiBuildings.textContent = String(totalBuildings);
  els.kpiRoadsSub.textContent = `${roadMetric.blocked} blocked, ${roadMetric.restricted} restricted roads`;

  els.kpiMpe.textContent = `${data.accuracy.mean_positional_error_m} m`;
  els.kpiMpeBadge.textContent = data.accuracy.meets_target
    ? `PASS (<= ${data.accuracy.target_mpe_m} m)`
    : `EXCEEDS ${data.accuracy.target_mpe_m} m`;
  els.kpiMpeBadge.className = `kpi-badge ${data.accuracy.meets_target ? "" : "fail"}`;

  els.kpiFps.textContent = `${data.edge_telemetry.fps} FPS`;
  els.kpiLatencySub.textContent = `${data.edge_telemetry.latency_ms} ms | ${data.edge_telemetry.power_w} W (${data.edge_telemetry.precision})`;

  els.kpiSatDelta.textContent = `+${data.scenario.satellite.temporal_change_pct}%`;
  els.kpiSatCloud.textContent = `${data.scenario.satellite.cloud_cover_pct}% cloud (SAR active)`;
  els.isroMissionLine.textContent = data.scenario.satellite.isro_mission;

  // Export links
  const qs = `scenario=${encodeURIComponent(data.scenario.id)}&conf=${encodeURIComponent(data.config.conf_threshold)}&profile=${encodeURIComponent(data.config.edge_profile_id)}`;
  els.downloadGeojsonLink.href = `/api/export/geojson?${qs}`;
  els.downloadCsvLink.href = `/api/export/csv?${qs}`;

  renderAgentTrace(data);
  renderDeployments(data);
  renderAccuracyPanel(data.accuracy);
  renderRecordsTable();
  syncVisualizers();

  announce(
    `Assessment completed for ${data.scenario.title}. Mean positional error ${data.accuracy.mean_positional_error_m} metres.`
  );
}

function renderAgentTrace(data) {
  els.pipelineLatencyNote.textContent = `5-Agent Orchestration completed in ${data.pipeline_latency_ms} ms`;
  els.agentTraceList.replaceChildren();

  for (const step of data.agent_trace) {
    const li = makeEl("li", "agent-card");
    const top = makeEl("div", "agent-card-top");
    top.appendChild(makeEl("span", "", `${step.step}. ${step.agent}`));
    top.appendChild(makeEl("span", "agent-role", step.role));
    li.appendChild(top);
    li.appendChild(makeEl("p", "agent-summary", step.summary));
    li.appendChild(makeEl("div", "agent-handoff", `Handoff -> ${step.handoff_to}`));
    els.agentTraceList.appendChild(li);
  }
}

function renderDeployments(data) {
  const rem = data.remaining_resources;
  els.reserveSummary.textContent =
    `Reserve remaining: ${rem.rescue_teams} teams, ${rem.boats} boats, ` +
    `${rem.ambulances} ambulances, ${rem.helicopters} helis, ${rem.medical_kits} kits`;

  els.deploymentsContainer.replaceChildren();
  for (const dep of data.deployments) {
    const card = makeEl("article", "deployment-card");
    const head = makeEl("div", "deployment-head");
    head.appendChild(makeEl("strong", "", `Priority #${dep.rank}: ${dep.sector_name}`));
    const tierClass = dep.priority_tier.startsWith("P1")
      ? "tier-p1"
      : dep.priority_tier.startsWith("P2")
        ? "tier-p2"
        : "tier-p3";
    head.appendChild(makeEl("span", `tier-badge ${tierClass}`, `${dep.priority_tier} (${dep.urgency_score}/100)`));
    card.appendChild(head);

    const pills = makeEl("div", "asset-pills");
    const a = dep.allocated_assets;
    pills.appendChild(makeEl("span", "asset-pill", `Teams: ${a.rescue_teams}`));
    pills.appendChild(makeEl("span", "asset-pill", `Boats: ${a.boats}`));
    pills.appendChild(makeEl("span", "asset-pill", `Ambulances: ${a.ambulances}`));
    pills.appendChild(makeEl("span", "asset-pill", `Helicopters: ${a.helicopters}`));
    pills.appendChild(makeEl("span", "asset-pill", `Med Kits: ${a.medical_kits}`));
    pills.appendChild(makeEl("span", "asset-pill", `ETA: ${dep.eta_min} min (${dep.route_distance_m} m)`));
    card.appendChild(pills);

    card.appendChild(makeEl("p", "agent-summary", dep.explanation));
    els.deploymentsContainer.appendChild(card);
  }
}

function renderAccuracyPanel(acc) {
  els.accMpe.textContent = `${acc.mean_positional_error_m} m`;
  els.accRmse.textContent = `${acc.rmse_m} m`;
  els.accP95.textContent = `${acc.p95_error_m} m`;
  els.accMax.textContent = `${acc.max_error_m} m`;

  els.accuracyPassBadge.textContent = acc.meets_target
    ? `PASS <= ${acc.target_mpe_m} m`
    : `FAIL > ${acc.target_mpe_m} m`;
  els.accuracyPassBadge.className = `status-pill ${acc.meets_target ? "" : "fail"}`;

  els.accuracyTableBody.replaceChildren();
  for (const row of acc.per_object) {
    const tr = document.createElement("tr");
    tr.appendChild(makeEl("td", "mono-text", row.id));
    tr.appendChild(makeEl("td", "", row.object_class));
    tr.appendChild(makeEl("td", "mono-text", `${row.error_m} m`));
    tr.appendChild(makeEl("td", "", row.within_target ? "PASS" : "FAIL"));
    els.accuracyTableBody.appendChild(tr);
  }
}

function renderRecordsTable() {
  if (!state.assessment) return;
  const clsFilter = els.classFilterSelect.value;
  const q = els.searchRecordsInput.value.trim().toLowerCase();

  els.recordsTableBody.replaceChildren();
  const records = state.assessment.georef_records.filter((r) => {
    if (clsFilter !== "all" && r.object_class !== clsFilter) return false;
    if (q) {
      const hay = `${r.id} ${r.cluster_id} ${r.label} ${r.damage_state}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  for (const r of records) {
    const tr = document.createElement("tr");
    tr.appendChild(makeEl("td", "mono-text", r.id));
    tr.appendChild(makeEl("td", "", r.cluster_id));
    tr.appendChild(makeEl("td", "", r.object_class));
    tr.appendChild(makeEl("td", "", r.label));
    tr.appendChild(makeEl("td", "", r.damage_state));
    tr.appendChild(makeEl("td", "mono-text", `${Math.round(r.confidence * 100)}%`));
    tr.appendChild(makeEl("td", "mono-text", `[${r.bbox.x}, ${r.bbox.y}, ${r.bbox.w}, ${r.bbox.h}]`));
    tr.appendChild(makeEl("td", "mono-text", r.lat.toFixed(6)));
    tr.appendChild(makeEl("td", "mono-text", r.lon.toFixed(6)));
    tr.appendChild(makeEl("td", "mono-text", `${r.estimated_uncertainty_m} m`));
    tr.appendChild(makeEl("td", "mono-text", r.timestamp));
    els.recordsTableBody.appendChild(tr);
  }
}

async function triggerAssessment(useFormResources = false) {
  const scenarioId = els.scenarioSelect.value;
  const profileId = els.edgeProfileSelect.value;
  const conf = parseFloat(els.confSlider.value);

  const payload = {
    scenario_id: scenarioId,
    edge_profile_id: profileId,
    conf_threshold: conf,
  };

  if (useFormResources) {
    payload.resources = {
      rescue_teams: parseInt(els.resTeams.value, 10) || 0,
      boats: parseInt(els.resBoats.value, 10) || 0,
      ambulances: parseInt(els.resAmbulances.value, 10) || 0,
      helicopters: parseInt(els.resHelicopters.value, 10) || 0,
      medical_kits: parseInt(els.resKits.value, 10) || 0,
    };
  }

  const data = await runAssessment(payload);
  if (!useFormResources) {
    const r = data.config.resources;
    els.resTeams.value = r.rescue_teams;
    els.resBoats.value = r.boats;
    els.resAmbulances.value = r.ambulances;
    els.resHelicopters.value = r.helicopters;
    els.resKits.value = r.medical_kits;
  }
  renderAssessment(data);
}

function togglePlay() {
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
    els.uavPlayBtn.textContent = "Play Feed";
    return;
  }
  els.uavPlayBtn.textContent = "Pause Feed";
  state.playTimer = setInterval(() => {
    if (!state.assessment) return;
    const total = state.assessment.frames.length;
    state.activeFrameIndex = (state.activeFrameIndex + 1) % total;
    syncVisualizers();
  }, 1400);
}

async function init() {
  setupTabs();

  const meta = await fetchScenarios();
  state.scenarios = meta.scenarios;
  state.edgeProfiles = meta.edge_profiles;

  for (const s of meta.scenarios) {
    const opt = makeEl("option", "", `${s.title} (${s.disaster_type})`);
    opt.value = s.id;
    els.scenarioSelect.appendChild(opt);
  }
  for (const [pid, prof] of Object.entries(meta.edge_profiles)) {
    const opt = makeEl("option", "", prof.name);
    opt.value = pid;
    els.edgeProfileSelect.appendChild(opt);
  }

  els.confSlider.addEventListener("input", () => {
    els.confValue.textContent = parseFloat(els.confSlider.value).toFixed(2);
  });

  els.scenarioSelect.addEventListener("change", () => triggerAssessment(false));
  els.runPipelineBtn.addEventListener("click", () => triggerAssessment(true));

  els.resourceForm.addEventListener("submit", (e) => {
    e.preventDefault();
    triggerAssessment(true);
  });

  els.uavPlayBtn.addEventListener("click", togglePlay);
  els.uavPrevBtn.addEventListener("click", () => {
    if (!state.assessment) return;
    const total = state.assessment.frames.length;
    state.activeFrameIndex = (state.activeFrameIndex - 1 + total) % total;
    syncVisualizers();
  });
  els.uavNextBtn.addEventListener("click", () => {
    if (!state.assessment) return;
    const total = state.assessment.frames.length;
    state.activeFrameIndex = (state.activeFrameIndex + 1) % total;
    syncVisualizers();
  });
  els.uavScrubber.addEventListener("input", () => {
    state.activeFrameIndex = parseInt(els.uavScrubber.value, 10) || 0;
    syncVisualizers();
  });
  els.toggleBoxes.addEventListener("change", syncVisualizers);

  els.downloadFrameBtn.addEventListener("click", () => {
    const link = document.createElement("a");
    link.download = `annotated_${state.assessment?.scenario.id || "uav"}_frame${state.activeFrameIndex + 1}.png`;
    link.href = els.uavCanvas.toDataURL("image/png");
    link.click();
  });

  els.satLayerSelect.addEventListener("change", syncVisualizers);
  els.layerRoads.addEventListener("change", syncVisualizers);
  els.layerFov.addEventListener("change", syncVisualizers);
  els.layerRoutes.addEventListener("change", syncVisualizers);
  els.mapZoomInBtn.addEventListener("click", () => gisMap.adjustZoom(1.2));
  els.mapZoomOutBtn.addEventListener("click", () => gisMap.adjustZoom(0.83));
  els.mapResetBtn.addEventListener("click", () => gisMap.resetView());

  els.classFilterSelect.addEventListener("change", renderRecordsTable);
  els.searchRecordsInput.addEventListener("input", renderRecordsTable);
  els.filterClassResetBtn.addEventListener("click", () => {
    els.classFilterSelect.value = "all";
    els.searchRecordsInput.value = "";
    renderRecordsTable();
  });

  els.themeToggleBtn.addEventListener("click", () => {
    const isLight = document.body.classList.toggle("theme-light");
    els.themeToggleBtn.setAttribute("aria-pressed", isLight ? "true" : "false");
    els.themeToggleBtn.textContent = isLight ? "Tactical Dark Mode" : "High-Contrast Light";
  });

  els.georefCalcForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const intr = state.assessment?.scenario.intrinsics || {};
    const gtLatVal = document.getElementById("geoGtLat").value.trim();
    const gtLonVal = document.getElementById("geoGtLon").value.trim();

    try {
      const res = await computeGeoreference({
        telemetry: {
          lat: parseFloat(document.getElementById("geoLat").value),
          lon: parseFloat(document.getElementById("geoLon").value),
          altitude_m: parseFloat(document.getElementById("geoAlt").value),
          ground_elevation_m: parseFloat(document.getElementById("geoGnd").value),
          yaw_deg: parseFloat(document.getElementById("geoYaw").value),
          pitch_deg: parseFloat(document.getElementById("geoPitch").value),
          roll_deg: parseFloat(document.getElementById("geoRoll").value),
        },
        intrinsics: {
          ...intr,
          focal_length_mm: parseFloat(document.getElementById("geoFocal").value),
          k1: parseFloat(document.getElementById("geoK1").value),
        },
        bbox: {
          x: parseFloat(document.getElementById("geoBoxX").value),
          y: parseFloat(document.getElementById("geoBoxY").value),
          w: parseFloat(document.getElementById("geoBoxW").value),
          h: parseFloat(document.getElementById("geoBoxH").value),
        },
        gt_lat: gtLatVal ? parseFloat(gtLatVal) : null,
        gt_lon: gtLonVal ? parseFloat(gtLonVal) : null,
      });
      const g = res.georeferenced;
      const errTxt = res.positional_error_m !== null
        ? ` | Measured Error vs Ground Truth: ${res.positional_error_m} m (${res.within_10m_target ? "PASS <= 10m" : "EXCEEDS 10m"})`
        : "";
      els.georefOutputBox.textContent =
        `Ground Coordinates: (${g.lat}, ${g.lon}) | Slant Range: ${g.slant_range_m} m | ` +
        `1-Sigma Uncertainty: ±${g.estimated_uncertainty_m} m${errTxt}`;
    } catch (err) {
      els.georefOutputBox.textContent = `Validation Error: ${err.message}`;
    }
  });

  await triggerAssessment(false);
}

init().catch((err) => {
  announce(`Initialization error: ${err.message}`);
  els.mapSelectionReadout.textContent = `Error: ${err.message}`;
});
