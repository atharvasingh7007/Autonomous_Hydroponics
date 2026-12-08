/**
 * Hydroponics AI — Web Application Controller
 * Handles multi-modal perception, Bayesian nutrient intelligence, and L1 IoT control.
 */

const API_BASE = "";
let currentSelectedSample = null;
let currentUploadedBlob = null;
let activeMediaStream = null;
let lastDiagnosisReport = null;

// =========================================================
// Tab Navigation
// =========================================================

function switchTab(targetTabId) {
  const tabs = document.querySelectorAll(".nav-tab");
  const panes = document.querySelectorAll(".tab-pane");

  tabs.forEach((tab) => {
    if (tab.dataset.tab === targetTabId) {
      tab.classList.add("active");
    } else {
      tab.classList.remove("active");
    }
  });

  panes.forEach((pane) => {
    if (pane.id === targetTabId) {
      pane.classList.add("active");
    } else {
      pane.classList.remove("active");
    }
  });

  if (targetTabId === "tab-cases") {
    loadCases();
  } else if (targetTabId === "tab-report") {
    loadModelReport();
  }
}

document.getElementById("navTabs").addEventListener("click", (e) => {
  const tabBtn = e.target.closest(".nav-tab");
  if (tabBtn && tabBtn.dataset.tab) {
    switchTab(tabBtn.dataset.tab);
  }
});

// =========================================================
// Telemetry & Sensor Live Feed
// =========================================================

async function fetchLatestSensors() {
  try {
    const res = await fetch(`${API_BASE}/api/sensors/latest`);
    if (!res.ok) return;
    const data = await res.json();
    const s = data.sensors || {};
    const d = data.derived || {};

    if (s.tds !== undefined) {
      document.getElementById("valTds").innerHTML = `${s.tds.toFixed(1)} <small>ppm</small>`;
      const stTds = document.getElementById("statusTds");
      if (stTds) {
        if (s.tds < 350) {
          stTds.textContent = "Low / Dry";
          stTds.className = "sensor-status badge badge-warning";
        } else {
          stTds.textContent = "Target OK";
          stTds.className = "sensor-status badge badge-success";
        }
      }
    }
    if (s.ph !== undefined) {
      document.getElementById("valPh").textContent = s.ph.toFixed(2);
      const stPh = document.getElementById("statusPh");
      if (stPh) {
        if (s.ph >= 9.5 || s.ph <= 3.2) {
          stPh.textContent = "Probe Off / Railed";
          stPh.className = "sensor-status badge badge-warning";
        } else if (s.ph < 5.5 || s.ph > 6.5) {
          stPh.textContent = "Out of Band";
          stPh.className = "sensor-status badge badge-danger";
        } else {
          stPh.textContent = "Target OK";
          stPh.className = "sensor-status badge badge-success";
        }
      }
    }
    if (s.water_c !== undefined) {
      document.getElementById("valWaterTemp").innerHTML = `${s.water_c.toFixed(1)} <small>°C</small>`;
    }
    if (s.air_c !== undefined) {
      document.getElementById("valAirTemp").innerHTML = `${s.air_c.toFixed(1)} <small>°C</small>`;
    }
    if (s.rh !== undefined) {
      document.getElementById("valRh").innerHTML = `${s.rh.toFixed(1)} <small>%</small>`;
    }
    if (d.dli !== undefined) {
      document.getElementById("valDli").innerHTML = `${d.dli.toFixed(1)} <small>mol/m²/d</small>`;
      document.getElementById("valPpfd").textContent = `${d.ppfd ? d.ppfd.toFixed(1) : 0} µmol/m²/s`;
    }
  } catch (err) {
    console.debug("Sensor fetch:", err);
  }
}

async function checkSystemHealth() {
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    if (!res.ok) return;
    const h = await res.json();
    const pill = document.getElementById("systemStatusPill");
    const label = document.getElementById("systemStatusLabel");
    const devBadge = document.getElementById("deviceStatusBadge");

    label.textContent = `Active: Unified-12 ONNX (T=${h.temperature})`;
    if (h.device_connected) {
      devBadge.textContent = "ESP32 Controller Online";
      devBadge.className = "badge badge-success";
    } else {
      devBadge.textContent = "IoT Device Simulated";
      devBadge.className = "badge badge-info";
    }
  } catch (err) {
    console.warn("Health check error:", err);
  }
}

// =========================================================
// Sample Carousel & File Dropzone
// =========================================================

async function loadSamplesManifest() {
  const carousel = document.getElementById("samplesCarousel");
  try {
    const res = await fetch(`${API_BASE}/api/samples`);
    if (!res.ok) throw new Error("Failed to load samples");
    const samples = await res.json();

    if (!samples || samples.length === 0) {
      carousel.innerHTML = '<span class="hint-text">No samples found in manifest.</span>';
      return;
    }

    carousel.innerHTML = "";
    samples.forEach((sample, idx) => {
      const chip = document.createElement("div");
      chip.className = `sample-chip ${idx === 0 ? "active" : ""}`;
      chip.dataset.sampleId = sample.id;
      chip.innerHTML = `
        <img src="${API_BASE}/api/samples/${sample.id}/image" alt="${sample.title}" class="sample-thumb" loading="lazy">
        <span class="sample-chip-title">${sample.title}</span>
      `;
      chip.addEventListener("click", () => selectSample(sample, chip));
      carousel.appendChild(chip);

      if (idx === 0) {
        selectSample(sample, chip);
      }
    });
  } catch (err) {
    carousel.innerHTML = `<span class="hint-text text-danger">Error loading samples: ${err.message}</span>`;
  }
}

function selectSample(sample, chipElement) {
  document.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));
  if (chipElement) chipElement.classList.add("active");

  currentSelectedSample = sample;
  currentUploadedBlob = null;

  // Update preview
  const preview = document.getElementById("previewImage");
  preview.src = `${API_BASE}/api/samples/${sample.id}/image`;
  document.getElementById("dropZonePrompt").style.display = "none";
  document.getElementById("previewContainer").style.display = "flex";

  // Auto-populate default position & stage
  if (sample.default_position) {
    document.getElementById("selectPosition").value = sample.default_position;
  }
  if (sample.default_stage) {
    document.getElementById("selectStage").value = sample.default_stage;
  }
}

// Dropzone file handling
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");

dropZone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) {
    handleFileUpload(e.target.files[0]);
  }
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.style.borderColor = "var(--color-accent)";
});

dropZone.addEventListener("dragleave", () => {
  dropZone.style.borderColor = "var(--border-color)";
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.style.borderColor = "var(--border-color)";
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    handleFileUpload(e.dataTransfer.files[0]);
  }
});

function handleFileUpload(file) {
  currentSelectedSample = null;
  currentUploadedBlob = file;
  document.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));

  const reader = new FileReader();
  reader.onload = (e) => {
    document.getElementById("previewImage").src = e.target.result;
    document.getElementById("dropZonePrompt").style.display = "none";
    document.getElementById("previewContainer").style.display = "flex";
  };
  reader.readAsDataURL(file);
}

document.getElementById("btnRemoveImage").addEventListener("click", (e) => {
  e.stopPropagation();
  currentSelectedSample = null;
  currentUploadedBlob = null;
  document.getElementById("previewImage").src = "";
  document.getElementById("previewContainer").style.display = "none";
  document.getElementById("dropZonePrompt").style.display = "block";
  document.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));
});

// Webcam Integration
const btnStartCamera = document.getElementById("btnStartCamera");
const btnCaptureCamera = document.getElementById("btnCaptureCamera");
const cameraVideo = document.getElementById("cameraVideo");

btnStartCamera.addEventListener("click", async () => {
  try {
    activeMediaStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    cameraVideo.srcObject = activeMediaStream;
    cameraVideo.style.display = "block";
    btnCaptureCamera.style.display = "inline-flex";
    btnStartCamera.style.display = "none";
  } catch (err) {
    alert("Unable to access camera: " + err.message);
  }
});

btnCaptureCamera.addEventListener("click", () => {
  if (!activeMediaStream) return;
  const canvas = document.createElement("canvas");
  canvas.width = cameraVideo.videoWidth || 640;
  canvas.height = cameraVideo.videoHeight || 480;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(cameraVideo, 0, 0, canvas.width, canvas.height);

  canvas.toBlob((blob) => {
    handleFileUpload(blob);
    // Stop tracks
    activeMediaStream.getTracks().forEach((t) => t.stop());
    activeMediaStream = null;
    cameraVideo.style.display = "none";
    btnCaptureCamera.style.display = "none";
    btnStartCamera.style.display = "inline-flex";
  }, "image/jpeg");
});

document.getElementById("btnFetchStream").addEventListener("click", async () => {
  try {
    const res = await fetch(`${API_BASE}/api/stream`);
    if (!res.ok) throw new Error("No frame available from IoT camera.");
    const blob = await res.blob();
    handleFileUpload(blob);
  } catch (err) {
    alert(err.message);
  }
});

// Scenario buttons
document.querySelectorAll(".scenario-buttons .btn").forEach((btn) => {
  btn.addEventListener("click", (e) => {
    document.querySelectorAll(".scenario-buttons .btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const sc = btn.dataset.scenario;
    // Set manual overrides matching scenario
    if (sc === "normal") {
      document.getElementById("overridePh").value = "6.0";
      document.getElementById("overrideTds").value = "750";
      document.getElementById("overrideWaterTemp").value = "21.0";
    } else if (sc === "low_tds") {
      document.getElementById("overridePh").value = "6.1";
      document.getElementById("overrideTds").value = "480";
      document.getElementById("overrideWaterTemp").value = "21.0";
    } else if (sc === "high_ph") {
      document.getElementById("overridePh").value = "7.45";
      document.getElementById("overrideTds").value = "750";
      document.getElementById("overrideWaterTemp").value = "21.0";
    } else if (sc === "hot_water") {
      document.getElementById("overridePh").value = "6.2";
      document.getElementById("overrideTds").value = "750";
      document.getElementById("overrideWaterTemp").value = "27.8";
    } else if (sc === "high_humidity") {
      document.getElementById("overridePh").value = "6.0";
      document.getElementById("overrideTds").value = "750";
      document.getElementById("overrideWaterTemp").value = "21.0";
    }
  });
});

// =========================================================
// Pipeline Execution
// =========================================================

document.getElementById("btnRunAnalyze").addEventListener("click", async () => {
  const btn = document.getElementById("btnRunAnalyze");
  const btnText = document.getElementById("btnAnalyzeText");
  const spinner = document.getElementById("analyzeSpinner");

  const position = document.getElementById("selectPosition").value;
  const stage = document.getElementById("selectStage").value;
  const litres = parseFloat(document.getElementById("inputLitres").value) || 100.0;

  // Check overrides
  const overPh = document.getElementById("overridePh").value;
  const overTds = document.getElementById("overrideTds").value;
  const overTemp = document.getElementById("overrideWaterTemp").value;
  let overrides = null;
  if (overPh || overTds || overTemp) {
    overrides = {};
    if (overPh) overrides.ph = parseFloat(overPh);
    if (overTds) overrides.tds = parseFloat(overTds);
    if (overTemp) overrides.water_c = parseFloat(overTemp);
  }

  btn.disabled = true;
  btnText.textContent = "Running ONNX Inference & Bayesian Engine...";
  spinner.style.display = "inline-block";

  try {
    let reportData = null;

    if (currentSelectedSample && !currentUploadedBlob) {
      // Analyze sample endpoint
      let url = `${API_BASE}/api/analyze-sample/${currentSelectedSample.id}?leaf_position=${position}&stage=${stage}&reservoir_litres=${litres}`;
      if (overrides) {
        url += `&override_sensors=${encodeURIComponent(JSON.stringify(overrides))}`;
      }
      const res = await fetch(url, { method: "POST" });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Diagnosis failed");
      }
      reportData = await res.json();
    } else if (currentUploadedBlob) {
      // Upload file endpoint
      const formData = new FormData();
      formData.append("file", currentUploadedBlob, "leaf_upload.jpg");
      formData.append("leaf_position", position);
      formData.append("stage", stage);
      formData.append("reservoir_litres", litres);
      if (overrides) {
        formData.append("override_sensors", JSON.stringify(overrides));
      }

      const res = await fetch(`${API_BASE}/api/analyze`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Upload analysis failed");
      }
      reportData = await res.json();
    } else {
      throw new Error("Please select a sample image or upload a photo first.");
    }

    lastDiagnosisReport = reportData;
    renderResults(reportData);
    switchTab("tab-results");
  } catch (err) {
    alert("Analysis Error: " + err.message);
  } finally {
    btn.disabled = false;
    btnText.textContent = "Run Multi-Modal Diagnosis";
    spinner.style.display = "none";
  }
});

// =========================================================
// Render Diagnosis Results
// =========================================================

function renderResults(rep) {
  document.getElementById("noResultsNotice").style.display = "none";
  document.getElementById("resultsContent").style.display = "block";

  // 0. Guardrail Check (Tomato-Leaf-Only Verification)
  const g = rep.guardrail;
  const gAlert = document.getElementById("guardrailAlert");
  const gRejected = Boolean(g && g.passed === false);
  if (gAlert) {
    if (gRejected) {
      gAlert.style.display = "flex";
      document.getElementById("guardrailAlertTitle").textContent = g.is_plant
        ? "⛔ Guardrail Blocked — Non-Tomato Plant Detected"
        : "⛔ Guardrail Blocked — Not a Plant Leaf";
      document.getElementById("guardrailAlertDetail").textContent = g.reason || "Input rejected by tomato-leaf guardrail.";
      document.getElementById("guardrailBadges").innerHTML = `<span class="badge badge-danger">REJECTED</span>`;
    } else {
      gAlert.style.display = "none";
    }
  }

  // 1. Image Quality Alert
  const q = rep.image_quality;
  const qAlert = document.getElementById("qualityAlert");
  const qTitle = document.getElementById("qualityAlertTitle");
  const qDetail = document.getElementById("qualityAlertDetail");
  const qBadges = document.getElementById("qualityBadges");
  const extraWarns = (rep.limits && rep.limits.warnings) ? rep.limits.warnings : [];

  if (q.passed && !gRejected) {
    qAlert.className = "alert";
    qTitle.textContent = "✓ Image Quality & Tomato Leaf Gate Passed";
    const tomScore = g && g.tomato_confidence ? `, Tomato Match: ${(g.tomato_confidence * 100).toFixed(0)}%` : "";
    const warnSuffix = extraWarns.length ? ` | Note: ${extraWarns.join("; ")}` : "";
    qDetail.textContent = `Laplacian Sharpness: ${q.blur_score.toFixed(1)}, Leaf Area: ${(q.leaf_present_ratio * 100).toFixed(1)}%${tomScore}, Luminance: ${q.brightness.toFixed(0)}${warnSuffix}`;
  } else {
    qAlert.className = "alert alert-warning";
    qTitle.textContent = gRejected ? "⛔ Input Rejected Before Diagnosis" : "⚠ Image Quality Warning";
    qDetail.textContent = extraWarns.length ? extraWarns.join("; ") : "Suboptimal lighting or focus.";
  }
  qBadges.innerHTML = `<span class="badge ${q.passed && !gRejected ? "badge-success" : "badge-warning"}">${gRejected ? "BLOCKED" : (q.passed ? "GATE PASSED" : "REVIEW ADVISED")}</span>`;

  // 2. Primary Disease Card
  const d = rep.disease;
  const disTitle = document.getElementById("diseasePrimaryTitle");
  const disPill = document.getElementById("diseaseConfPill");
  const disBadge = document.getElementById("diseaseBadge");
  const careBox = document.getElementById("careProtocolBox");

  if (gRejected) {
    disTitle.textContent = "Blocked — Not a Tomato Leaf";
    disTitle.style.color = "var(--color-danger)";
    disPill.textContent = g.reason || "Provide a clear photo of a tomato leaf.";
    disBadge.textContent = "GUARDRAIL BLOCKED";
    disBadge.className = "badge badge-danger";
    careBox.style.display = "none";
  } else if (d.is_disease && d.name) {
    disTitle.textContent = d.name.replace(/_/g, " ");
    disTitle.style.color = "var(--color-danger)";
    disPill.textContent = `Pathogen Identified • Calibrated Probability: ${(d.confidence * 100).toFixed(1)}%`;
    disBadge.textContent = "PATHOGEN DETECTED";
    disBadge.className = "badge badge-danger";

    // Show care steps
    careBox.style.display = "block";
    document.getElementById("careSummary").textContent = d.disclaimer;
    const stepsList = document.getElementById("careStepsList");
    stepsList.innerHTML = "";
    (d.cure_steps || []).forEach((step) => {
      const li = document.createElement("li");
      li.textContent = step;
      stepsList.appendChild(li);
    });
    const srcLink = document.getElementById("careSourceLink");
    if (d.source_url) {
      srcLink.href = d.source_url;
      srcLink.style.display = "inline";
    } else {
      srcLink.style.display = "none";
    }
  } else {
    disTitle.textContent = "No Pathogen Detected";
    disTitle.style.color = "var(--color-accent)";
    disPill.textContent = `Leaf tissue healthy or primarily nutritional • Top candidate: ${d.top3 && d.top3[0] ? d.top3[0].class.replace(/_/g, " ") : "healthy"}`;
    disBadge.textContent = "NO DISEASE";
    disBadge.className = "badge badge-success";
    careBox.style.display = "none";
  }

  // Render Top-3 candidate bars
  const candBars = document.getElementById("candidateBars");
  candBars.innerHTML = "";
  if (gRejected) {
    candBars.innerHTML = '<p class="hint-text">Vision percentages suppressed because input did not pass tomato-leaf verification.</p>';
  } else {
    (d.top3 || []).forEach((c) => {
      const pct = (c.prob * 100).toFixed(1);
      const item = document.createElement("div");
      item.className = "candidate-bar-item";
      item.innerHTML = `
        <div class="bar-meta">
          <span>${c.class.replace(/_/g, " ")}</span>
          <span><strong>${pct}%</strong></span>
        </div>
        <div class="bar-track">
          <div class="bar-fill ${c.class.toLowerCase().includes("healthy") ? "accent" : "danger"}" style="width: ${pct}%"></div>
        </div>
      `;
      candBars.appendChild(item);
    });
  }

  // 3. Nutrient Deficiency Likelihood Card
  const n = rep.nutrient;
  document.getElementById("nutrientTopValue").textContent = gRejected
    ? "Blocked — Guardrail Rejected"
    : (n.top === "healthy" ? "Healthy (No Deficiency)" : `${n.top} Deficiency`);
  document.getElementById("nutrientConfidencePill").textContent = `Confidence: ${n.confidence.toUpperCase()}`;
  document.getElementById("nutrientSeverityPill").textContent = gRejected
    ? "Severity: N/A"
    : `Severity: ${n.severity.tier.toUpperCase()} (Index: ${n.severity.index_0_100})`;

  const hypBars = document.getElementById("hypothesisBars");
  hypBars.innerHTML = "";
  if (gRejected) {
    hypBars.innerHTML = '<p class="hint-text">Nutrient diagnosis suppressed. Capture or upload a clear tomato leaf image.</p>';
  } else {
    const sortedHyp = Object.entries(n.probability_pct || {}).sort((a, b) => b[1] - a[1]);
    sortedHyp.forEach(([hyp, prob]) => {
      const isTop = hyp === n.top;
      const item = document.createElement("div");
      item.className = "hyp-bar-item";
      item.innerHTML = `
        <div class="bar-meta">
          <span style="${isTop ? 'font-weight: bold; color: var(--color-accent);' : ''}">${hyp}</span>
          <span><strong>${prob.toFixed(1)}%</strong></span>
        </div>
        <div class="bar-track">
          <div class="bar-fill ${isTop ? 'accent' : 'info'}" style="width: ${Math.min(100, prob)}%"></div>
        </div>
      `;
      hypBars.appendChild(item);
    });
  }

  // Supporting evidence
  const evList = document.getElementById("evidenceList");
  evList.innerHTML = "";
  if (n.reasons && n.reasons.length > 0) {
    n.reasons.forEach((r) => {
      const li = document.createElement("li");
      li.textContent = r;
      evList.appendChild(li);
    });
  } else {
    evList.innerHTML = "<li>All visual and environmental features align with balanced baseline.</li>";
  }

  // 4. Recommended Action List (with L1 Approve button)
  const actList = document.getElementById("actionsList");
  actList.innerHTML = "";
  const actions = rep.action.actions || [];

  if (actions.length === 0) {
    actList.innerHTML = '<p class="hint-text">No action required. Maintain current reservoir schedule.</p>';
  } else {
    actions.forEach((act) => {
      const actCard = document.createElement("div");
      actCard.className = "action-item-card";

      let mathHtml = "";
      if (act.type === "RAISE_STRENGTH") {
        mathHtml = `
          <div class="action-math">
            Target Adjustment: +${act.delta_ppm || 0} ppm (from ${act.from_ppm} to ${act.to_ppm} ppm)<br>
            Dispense Stock: <strong>${act.ml_each_stock_A_and_B || 0} ml</strong> Stock A and Stock B into ${act.reservoir_litres || 100}L reservoir.
          </div>
        `;
      } else if (act.type === "PH_CORRECT") {
        mathHtml = `<div class="action-math">Dose pH ${act.direction} solution to restore 5.5 - 6.5 target range.</div>`;
      }

      let btnHtml = "";
      if (act.type === "RAISE_STRENGTH" || act.type === "PH_CORRECT" || act.type === "DILUTE") {
        btnHtml = `
          <button type="button" class="btn btn-sm btn-primary" id="btnApproveAct_${act.action_id}" onclick="approveAction(${act.action_id}, '${rep.case.id}')">
            Approve & Queue Dose
          </button>
        `;
      }

      actCard.innerHTML = `
        <div class="action-details">
          <h4>${act.type.replace(/_/g, " ")}</h4>
          <p>${act.reason || act.note || "Recommended corrective step"}</p>
          ${mathHtml}
        </div>
        <div>
          ${btnHtml}
        </div>
      `;
      actList.appendChild(actCard);
    });
  }

  // 5. Case Badge
  document.getElementById("caseIdBadge").textContent = `Case: ${rep.case.id} (${rep.case.status})`;
}

// =========================================================
// L1 Autonomy Human Approval Handler
// =========================================================

async function approveAction(actionId, caseId) {
  const btn = document.getElementById(`btnApproveAct_${actionId}`);
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Queueing...";
  }

  try {
    const res = await fetch(`${API_BASE}/api/cases/${caseId}/approve-action/${actionId}`, {
      method: "POST",
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Approval failed");
    }
    const data = await res.json();
    alert(`✓ ACTION APPROVED (L1 Autonomy)\nCommand queued for ESP32/Pi execution!\nCommand ID: ${data.details.command_id}`);

    if (btn) {
      btn.className = "btn btn-sm btn-secondary";
      btn.textContent = "✓ Approved & Queued";
    }
    // Refresh cases in background
    loadCases();
  } catch (err) {
    alert("Approval error: " + err.message);
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Approve & Queue Dose";
    }
  }
}

// =========================================================
// Cases & Re-check Follow-up
// =========================================================

async function loadCases(filter = null) {
  const tbody = document.getElementById("casesTableBody");
  try {
    let url = `${API_BASE}/api/cases`;
    if (filter && filter !== "all") {
      url += `?status_filter=${filter}`;
    }
    const res = await fetch(url);
    if (!res.ok) throw new Error("Failed to load cases");
    const cases = await res.json();

    if (!cases || cases.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" class="text-center text-muted">No cases registered yet.</td></tr>';
      return;
    }

    tbody.innerHTML = "";
    cases.forEach((c) => {
      const tr = document.createElement("tr");
      const dt = new Date(c.created_at).toLocaleString();
      let statusBadge = "badge-info";
      if (c.status === "RESOLVED") statusBadge = "badge-success";
      else if (c.status === "NEEDS_HUMAN") statusBadge = "badge-danger";
      else if (c.status === "WAIT") statusBadge = "badge-warning";

      tr.innerHTML = `
        <td><strong>${c.id}</strong></td>
        <td>${dt}</td>
        <td>${c.stage}</td>
        <td>${c.leaf_position}</td>
        <td>${c.initial_diagnosis_top || "-"}</td>
        <td><span class="badge ${statusBadge}">${c.status}</span></td>
        <td>
          <button class="btn btn-sm btn-outline" onclick="openRecheckModal('${c.id}')">Upload Re-check</button>
        </td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="7" class="text-danger">Error: ${err.message}</td></tr>`;
  }
}

document.querySelectorAll(".cases-filters .btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".cases-filters .btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    loadCases(btn.dataset.caseFilter);
  });
});

function openRecheckModal(caseId) {
  document.getElementById("recheckCaseId").value = caseId;
  document.getElementById("recheckFileInput").value = "";
  document.getElementById("recheckModal").style.display = "flex";
}

document.getElementById("btnCloseRecheckModal").addEventListener("click", () => {
  document.getElementById("recheckModal").style.display = "none";
});

document.getElementById("btnCancelRecheck").addEventListener("click", () => {
  document.getElementById("recheckModal").style.display = "none";
});

document.getElementById("btnSubmitRecheck").addEventListener("click", async () => {
  const caseId = document.getElementById("recheckCaseId").value;
  const fileInput = document.getElementById("recheckFileInput");
  if (!fileInput.files || !fileInput.files[0]) {
    alert("Please choose a follow-up leaf photo first.");
    return;
  }

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  const btn = document.getElementById("btnSubmitRecheck");
  btn.disabled = true;
  btn.textContent = "Evaluating Follow-Up...";

  try {
    const res = await fetch(`${API_BASE}/api/cases/${caseId}/recheck`, {
      method: "POST",
      body: formData,
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Re-check failed");
    }
    const report = await res.json();
    alert(`✓ FOLLOW-UP EVALUATION COMPLETE\nCase Status: ${report.case.status}\nTop Diagnosis: ${report.nutrient.top}`);
    document.getElementById("recheckModal").style.display = "none";
    renderResults(report);
    switchTab("tab-results");
  } catch (err) {
    alert("Re-check Error: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Follow-Up Evaluation";
  }
});

// =========================================================
// Model Report Tab
// =========================================================

async function loadModelReport() {
  const viewer = document.getElementById("markdownViewer");
  try {
    const res = await fetch(`${API_BASE}/api/model-report`);
    if (!res.ok) throw new Error("Failed to load model report");
    const data = await res.json();
    viewer.textContent = data.markdown || "No markdown report found.";
  } catch (err) {
    viewer.textContent = "Failed to load model report: " + err.message;
  }
}

// =========================================================
// Initialization
// =========================================================

// =========================================================
// Live Canopy Stream Handlers
// =========================================================

function initLiveStream() {
  const streamImg = document.getElementById("liveStreamImg");
  const btnLiveDiagnose = document.getElementById("btnDiagnoseLive");
  const btnRefresh = document.getElementById("btnRefreshStream");
  const btnToggleManual = document.getElementById("btnToggleManualUpload");
  const manualSection = document.getElementById("manualInputSection");
  const toggleText = document.getElementById("toggleSamplesText");
  const liveClock = document.getElementById("liveClock");

  // Clock in HUD
  setInterval(() => {
    if (liveClock) {
      const now = new Date();
      liveClock.textContent = now.toLocaleTimeString();
    }
  }, 1000);

  // Toggle manual upload / samples
  if (btnToggleManual && manualSection) {
    btnToggleManual.addEventListener("click", () => {
      const isHidden = manualSection.style.display === "none";
      manualSection.style.display = isHidden ? "block" : "none";
      if (toggleText) {
        toggleText.textContent = isHidden ? "Hide Samples ▴" : "Samples / Upload ▾";
      }
    });
  }

  // Refresh stream manually
  if (btnRefresh && streamImg) {
    btnRefresh.addEventListener("click", () => {
      streamImg.src = `${API_BASE}/api/live-stream?t=${Date.now()}`;
    });
  }

  // Stream watchdog: If MJPEG stream drops, reconnect cleanly after 1 second
  let reconnectTimer = null;
  if (streamImg) {
    streamImg.onerror = () => {
      console.warn("Live stream interrupted, auto-reconnecting in 1s...");
      if (reconnectTimer) clearTimeout(reconnectTimer);
      reconnectTimer = setTimeout(() => {
        streamImg.src = `${API_BASE}/api/live-stream?t=${Date.now()}`;
      }, 1000);
    };

    streamImg.onload = () => {
      const fpsBadge = document.getElementById("hudStreamFps");
      if (fpsBadge) fpsBadge.textContent = "20 FPS • Smooth Video";
    };
  }

  // Diagnose live frame button
  if (btnLiveDiagnose) {
    btnLiveDiagnose.addEventListener("click", async () => {
      const btnText = document.getElementById("btnDiagnoseLiveText");
      const spinner = document.getElementById("analyzeSpinnerLive");

      try {
        btnLiveDiagnose.disabled = true;
        if (btnText) btnText.textContent = "Capturing Live Frame...";
        if (spinner) spinner.style.display = "inline-block";

        const frameRes = await fetch(`${API_BASE}/api/stream?t=${Date.now()}`);
        if (!frameRes.ok) throw new Error("Unable to capture current live frame from camera.");
        const blob = await frameRes.blob();

        currentUploadedBlob = blob;
        currentSelectedSample = null;

        if (btnText) btnText.textContent = "Running Multi-Modal AI...";
        // Trigger the primary analysis workflow
        const mainAnalyzeBtn = document.getElementById("btnRunAnalyze");
        if (mainAnalyzeBtn) {
          mainAnalyzeBtn.click();
        }
      } catch (err) {
        alert("Live capture error: " + err.message);
      } finally {
        btnLiveDiagnose.disabled = false;
        if (btnText) btnText.textContent = "Diagnose Live Frame Now";
        if (spinner) spinner.style.display = "none";
      }
    });
  }
}

window.addEventListener("DOMContentLoaded", () => {
  checkSystemHealth();
  fetchLatestSensors();
  loadSamplesManifest();
  initLiveStream();

  // Poll sensor data and health check every 2.5 seconds
  setInterval(fetchLatestSensors, 2500);
  setInterval(checkSystemHealth, 5000);
});

// Expose functions for inline HTML event handlers
window.switchTab = switchTab;
window.selectSample = selectSample;
window.approveAction = approveAction;
window.openRecheckModal = openRecheckModal;
