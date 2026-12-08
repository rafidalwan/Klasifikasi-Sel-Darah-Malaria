"use strict";

const $ = (id) => document.getElementById(id);
const pct = new Intl.NumberFormat("id-ID", { style: "percent", maximumFractionDigits: 1 });
const num = new Intl.NumberFormat("id-ID", { maximumFractionDigits: 0 });
const ACCEPTED = ["image/png", "image/jpeg"];
const EXT = /\.(png|jpe?g)$/i;

const ICONS = {
  parasitized: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="2"/><path d="M12 7v6m0 3.5v.01" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/></svg>',
  uninfected: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="2"/><path d="m8 12.5 2.7 2.7L16.5 9" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  inconclusive: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="2"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.4 2.3c-.6.3-.9.8-.9 1.4V14m0 2.8v.01" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg>',
};

const COPY = {
  parasitized: {
    label: "Parasitized",
    pill: "Indikasi parasit terdeteksi",
    badge: "Parasitized",
    text: "Model mengklasifikasikan citra sebagai Parasitized (terdeteksi indikasi parasit pada citra).",
  },
  uninfected: {
    label: "Uninfected",
    pill: "Tidak tampak indikasi parasit",
    badge: "Uninfected",
    text: "Model mengklasifikasikan citra sebagai Uninfected (tidak terdeteksi indikasi parasit pada citra).",
  },
  inconclusive: {
    label: "Tidak meyakinkan — perlu peninjauan manusia",
    pill: "Perlu tinjauan manual",
    badge: "Tidak meyakinkan",
    text: "Model kurang yakin untuk mengklasifikasikan citra ini. Minta peninjauan tenaga laboratorium yang kompeten.",
  },
};

const state = {
  blob: null,
  batchQueue: [],
  previewUrl: null,
  stages: null,      // { preprocessed, clahe, segmentation, cam_overlay }
  camGrid: null,
  lastResult: null,
  viewMode: "orig",  // "orig" | "clahe" | "segmentation" | "preprocessed"
  showCam: false,
  zoom: false,
  reference: null,
  sourceLabel: "Unggahan",
  blindMode: false,
  blindGuess: null,
  sessionFilter: "all",
  seq: 0,
  maxBytes: 5 * 1024 * 1024,
  thresholds: null,
  supportedInput: null,
  modelInfo: null,
  demoSamples: [],
  session: [],
};

function setStatus(text, busy = false) {
  $("status").textContent = text;
  $("status").classList.toggle("is-busy", busy);
}

function showError(message) {
  $("file-error").textContent = message;
  $("file-error").hidden = !message;
}

function setStageState(st, label) {
  $("eyepiece").dataset.state = st;
  const badge = $("stage-badge");
  badge.dataset.state = st;
  badge.textContent = label;
}

function resetDomainBox() {
  const s = state.supportedInput;
  $("chk-size").dataset.ok = "neutral";
  $("chk-aspect").dataset.ok = "neutral";
  $("chk-border").dataset.ok = "neutral";
  $("chk-stain").dataset.ok = "neutral";
  $("chk-size-val").textContent = s ? `${s.min_side_px}–${s.max_side_px} px` : "32–492 px";
  $("chk-aspect-val").textContent = s ? `≤ ${s.max_aspect_ratio.toLocaleString("id-ID")}` : "≤ 2,85";
  $("chk-border-val").textContent = s ? `≥ ${pct.format(s.min_border_dark_fraction)}` : "≥ 48%";
  $("chk-stain-val").textContent = "Eritrosit";
}

function updateLoupeUI() {
  const hasImg = Boolean(state.previewUrl);
  const hasStages = Boolean(state.stages);
  $("btn-view-orig").disabled = !hasImg;
  $("btn-view-clahe").disabled = !hasStages;
  $("btn-view-seg").disabled = !hasStages;
  $("btn-view-64").disabled = !hasStages;
  $("btn-cam").disabled = !state.camGrid;
  $("btn-zoom").disabled = !hasImg;

  $("btn-view-orig").setAttribute("aria-pressed", String(state.viewMode === "orig"));
  $("btn-view-clahe").setAttribute("aria-pressed", String(state.viewMode === "clahe"));
  $("btn-view-seg").setAttribute("aria-pressed", String(state.viewMode === "segmentation"));
  $("btn-view-64").setAttribute("aria-pressed", String(state.viewMode === "preprocessed"));
  $("btn-cam").setAttribute("aria-pressed", String(state.showCam));
  $("btn-zoom").setAttribute("aria-pressed", String(state.zoom));

  const inner = $("eyepiece-inner");
  inner.classList.toggle("is-zoomed", state.zoom);
  inner.classList.toggle("is-pixelated", state.viewMode === "preprocessed");

  if (hasImg) {
    if (state.viewMode !== "orig" && state.stages && state.stages[state.viewMode]) {
      $("preview").src = state.stages[state.viewMode];
    } else {
      $("preview").src = state.previewUrl;
    }
  }
  $("cam-canvas").hidden = !state.showCam || !state.camGrid;
  $("cam-caption").hidden = !state.showCam || !state.camGrid;
}

function drawCam(grid) {
  const canvas = $("cam-canvas");
  const ctx = canvas.getContext("2d");
  const n = grid.length;
  const off = document.createElement("canvas");
  off.width = n;
  off.height = n;
  const octx = off.getContext("2d");
  const imgData = octx.createImageData(n, n);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const v = Math.max(0, Math.min(1, grid[y][x]));
      const idx = (y * n + x) * 4;
      const a = v < 0.18 ? 0 : Math.min(235, Math.round((v - 0.18) / 0.82 * 235));
      imgData.data[idx] = Math.round(255 * Math.min(1, v * 1.35));
      imgData.data[idx + 1] = Math.round(210 * Math.pow(v, 1.8));
      imgData.data[idx + 2] = Math.round(140 * (1 - v));
      imgData.data[idx + 3] = a;
    }
  }
  octx.putImageData(imgData, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
}

function clearResult() {
  $("result").hidden = true;
  $("dip-section").hidden = true;
  state.stages = null;
  state.camGrid = null;
  state.lastResult = null;
  state.viewMode = "orig";
  state.showCam = false;
  setStageState(state.blob ? "loaded" : "empty", state.blob ? "Spesimen siap" : "Menunggu spesimen");
  updateLoupeUI();
}

function resetBlindChoice() {
  state.blindGuess = null;
  document.querySelectorAll(".blind-choice").forEach((b) => b.classList.remove("is-picked"));
  $("blind-selected").textContent = "Belum dipilih (opsional, atau klik tombol tebakan untuk langsung menganalisis).";
}

function resetAll() {
  state.seq++;
  if (state.previewUrl && state.previewUrl.startsWith("blob:")) URL.revokeObjectURL(state.previewUrl);
  Object.assign(state, {
    blob: null, batchQueue: [], previewUrl: null, stages: null, camGrid: null, lastResult: null,
    viewMode: "orig", showCam: false, zoom: false,
    reference: null, sourceLabel: "Unggahan",
  });
  resetBlindChoice();
  $("file").value = "";
  $("preview").hidden = true;
  $("preview").removeAttribute("src");
  $("eyepiece-empty").hidden = false;
  $("file-meta").textContent = "";
  $("analyze").disabled = true;
  $("analyze").textContent = "Analisis citra";
  document.querySelectorAll(".sample").forEach((b) => b.setAttribute("aria-pressed", "false"));
  showError("");
  setStatus("");
  resetDomainBox();
  clearResult();
}

/** Validate on the client for fast feedback; the server re-validates every upload. */
async function selectImage(blob, { reference = null, sourceLabel = "Unggahan" } = {}) {
  resetAll();
  const typeOk = ACCEPTED.includes(blob.type) || (blob.name && EXT.test(blob.name));
  if (!typeOk) return showError("Format tidak didukung. Gunakan berkas PNG, JPG, atau JPEG.");
  if (blob.size === 0) return showError("Berkas kosong. Pilih citra PNG atau JPG.");
  if (blob.size > state.maxBytes) {
    return showError(`Ukuran berkas melebihi batas ${num.format(state.maxBytes / 1048576)} MB. Perkecil atau potong citra.`);
  }

  const dataUrl = await blobToDataUrl(blob);
  const img = $("preview");
  try {
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = reject;
      img.src = dataUrl;
    });
  } catch {
    img.removeAttribute("src");
    return showError("Berkas tidak dapat dibaca atau rusak. Ekspor ulang citra lalu unggah kembali.");
  }

  const w = img.naturalWidth;
  const h = img.naturalHeight;
  const aspect = Math.max(w, h) / Math.max(Math.min(w, h), 1);
  if (state.supportedInput) {
    const s = state.supportedInput;
    const sizeOk = Math.min(w, h) >= s.min_side_px && Math.max(w, h) <= s.max_side_px;
    const aspectOk = aspect <= s.max_aspect_ratio;
    $("chk-size").dataset.ok = String(sizeOk);
    $("chk-size-val").textContent = `${w}×${h} px`;
    $("chk-aspect").dataset.ok = String(aspectOk);
    $("chk-aspect-val").textContent = aspect.toLocaleString("id-ID", { maximumFractionDigits: 2 });
  }

  Object.assign(state, { blob, previewUrl: dataUrl, reference, sourceLabel });
  img.alt = "Pratinjau citra sel yang dipilih";
  img.hidden = false;
  $("eyepiece-empty").hidden = true;
  setStageState("loaded", "Spesimen siap");
  $("file-meta").textContent = `${w} × ${h} px · ${num.format(Math.max(1, blob.size / 1024))} KB`;
  $("analyze").disabled = false;
  updateLoupeUI();
  setStatus(state.blindMode ? "Pilih tebakan manual Anda atau klik Analisis citra." : "Citra siap. Pilih Analisis citra atau tekan Enter.");
}

async function handleFileSelection(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  if (files.length === 1) {
    await selectImage(files[0], { sourceLabel: "Berkas lokal" });
    return;
  }
  await runBatchItems(files.map((f, idx) => ({ blob: f, sourceLabel: `Batch #${idx + 1}`, reference: null })));
}

async function runBatchItems(items) {
  if (!items.length) return;
  const mySeq = ++state.seq;
  showError("");
  $("analyze").disabled = true;

  let succeeded = 0;
  let failed = 0;
  let lastErr = "";

  for (let i = 0; i < items.length; i++) {
    if (mySeq !== state.seq) return;
    const it = items[i];
    setStatus(`Menganalisis batch spesimen ${i + 1} dari ${items.length}…`, true);
    try {
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": it.blob.type || "image/png" },
        body: it.blob,
      });
      const body = await res.json().catch(() => null);
      if (res.ok && body && !body.error) {
        const dataUrl = await blobToDataUrl(it.blob);
        state.previewUrl = dataUrl;
        state.blob = it.blob;
        state.reference = it.reference || null;
        state.sourceLabel = it.sourceLabel;
        $("preview").src = dataUrl;
        $("preview").hidden = false;
        $("eyepiece-empty").hidden = true;
        if (body.domain_checks) {
          $("file-meta").textContent = `${body.domain_checks.width} × ${body.domain_checks.height} px · ${num.format(Math.max(1, it.blob.size / 1024))} KB`;
        }
        renderResult(body, { focusResult: i === items.length - 1 });
        succeeded++;
      } else {
        failed++;
        lastErr = body?.error?.message || `HTTP ${res.status}`;
      }
    } catch (err) {
      failed++;
      lastErr = err?.message || "Gagal terhubung ke server.";
    }
  }
  if (mySeq !== state.seq) return;
  setStatus(`Batch selesai (${succeeded} dari ${items.length} spesimen berhasil dianalisis).`);
  if (failed > 0) {
    showError(`${failed} berkas gagal diproses (${lastErr}).`);
  }
  $("analyze").disabled = !state.blob;
  refreshOpsMetrics();
}

function blobToDataUrl(blob) {
  return new Promise((resolve) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.readAsDataURL(blob);
  });
}

async function analyze() {
  if (!state.blob || $("analyze").disabled) return;
  const mySeq = ++state.seq;
  clearResult();
  showError("");
  $("analyze").disabled = true;
  setStatus("Menjalankan pipeline pengolahan citra & model CNN…", true);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 20000);
  let res, body;
  try {
    res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": state.blob.type || "application/octet-stream" },
      body: state.blob,
      signal: controller.signal,
    });
    body = await res.json().catch(() => null);
  } catch (err) {
    body = null;
    res = { ok: false, status: err.name === "AbortError" ? 504 : 0 };
  } finally {
    clearTimeout(timer);
  }
  if (mySeq !== state.seq) return;

  $("analyze").disabled = !state.blob;
  if (!res.ok || !body || body.error) {
    const msg = body?.error?.message
      || (res.status === 504 ? "Analisis melebihi batas waktu. Coba lagi."
        : res.status === 0 ? "Tidak dapat terhubung ke layanan analisis. Periksa koneksi lalu coba lagi."
          : "Analisis gagal karena kesalahan layanan. Coba lagi beberapa saat.");
    setStatus("");
    showError(msg);
    $("analyze").textContent = "Coba analisis lagi";
    return;
  }
  $("analyze").textContent = "Analisis citra";
  setStatus("");
  renderResult(body, { focusResult: true });
  refreshOpsMetrics();
}

function renderResult(r, { focusResult = true, recordSession = true } = {}) {
  state.lastResult = r;
  const isOod = Boolean(r.out_of_domain?.length);
  const copy = COPY[r.status];
  const box = $("result");
  box.dataset.status = r.status;
  setStageState(r.status, isOod ? "Di luar domain" : copy.badge);
  $("result-icon").innerHTML = ICONS[r.status];
  const kickerEl = document.querySelector(".result-kicker");
  if (kickerEl) kickerEl.textContent = isOod ? "Gerbang validasi domain" : "Hasil klasifikasi model";
  $("result-label").textContent = isOod ? "Citra di luar domain pelatihan" : copy.label;
  $("result-pill").textContent = isOod ? "Klasifikasi tidak dijalankan" : copy.pill;
  $("result-text").textContent = isOod
    ? "Citra tidak memenuhi karakteristik sel darah merah tunggal berlatar gelap pewarnaan Giemsa. Sistem menghentikan klasifikasi Parasitized / Uninfected agar tidak menghasilkan prediksi keliru."
    : copy.text;

  const bf = $("blind-feedback");
  if (state.blindGuess) {
    const match = state.blindGuess === r.status;
    bf.hidden = false;
    bf.textContent = isOod
      ? `Uji Buta: Penilaian manual Anda (${COPY[state.blindGuess].badge}), namun citra ditolak oleh gerbang domain.`
      : (match
        ? `Uji Buta: Penilaian manual Anda (${COPY[state.blindGuess].badge}) COCOK dengan hasil model (${copy.badge}).`
        : `Uji Buta: Penilaian manual Anda (${COPY[state.blindGuess].badge}) berbeda dengan hasil model (${copy.badge}).`);
  } else {
    bf.hidden = true;
  }

  state.stages = isOod ? null : (r.pipeline_stages || (r.preprocessed_preview ? { preprocessed: r.preprocessed_preview } : null));
  state.camGrid = isOod ? null : (r.cam_grid || null);
  if (isOod) {
    state.viewMode = "orig";
    state.showCam = false;
  }
  if (state.camGrid) drawCam(state.camGrid);
  updateLoupeUI();

  if (!isOod && state.stages && state.stages.clahe) {
    $("img-stage-prep").src = state.stages.preprocessed;
    $("img-stage-clahe").src = state.stages.clahe;
    $("img-stage-seg").src = state.stages.segmentation;
    $("img-stage-cam").src = state.stages.cam_overlay;
    $("dip-section").hidden = false;
  } else {
    $("dip-section").hidden = true;
  }

  if (!isOod && r.image_features) {
    const f = r.image_features;
    $("feat-area").textContent = pct.format(f.cell_area_ratio);
    $("feat-circ").textContent = f.circularity.toLocaleString("id-ID", { minimumFractionDigits: 3 });
    $("feat-inc").textContent = `${pct.format(f.inclusion_ratio)} (${f.inclusion_Regions} lokus)`;
    $("feat-lap").textContent = f.laplacian_variance.toLocaleString("id-ID", { maximumFractionDigits: 1 });
    $("feat-rgb").textContent = f.mean_rgb.map((v) => Math.round(v)).join(" / ");
  }

  if (isOod) {
    $("tta-summary").textContent = "Tidak dijalankan";
  } else if (r.tta) {
    const a = r.tta.angles;
    $("tta-summary").textContent = `σ = ${pct.format(r.tta.std)} (${r.tta.consistent ? "Stabil" : "Varians tinggi"})`;
    $("feat-tta").textContent = [a["0°"], a["90°"], a["180°"], a["270°"]].map((v) => pct.format(v)).join(" · ");
  } else {
    $("tta-summary").textContent = "—";
  }

  if (r.domain_checks) {
    const dc = r.domain_checks;
    $("chk-size").dataset.ok = String(dc.size_ok);
    $("chk-size-val").textContent = `${dc.width}×${dc.height} px`;
    $("chk-aspect").dataset.ok = String(dc.aspect_ok);
    $("chk-aspect-val").textContent = dc.aspect_ratio.toLocaleString("id-ID", { maximumFractionDigits: 2 });
    $("chk-border").dataset.ok = String(dc.border_ok);
    $("chk-border-val").textContent = pct.format(dc.border_dark_fraction);
    const stainPass = (dc.fg_ok !== false) && (dc.stain_ok !== false);
    $("chk-stain").dataset.ok = String(stainPass);
    $("chk-stain-val").textContent = stainPass ? "Sesuai" : "Tidak sesuai";
  }

  const pPar = r.scores.Parasitized;
  const pUn = r.scores.Uninfected;
  const confDt = $("confidence").closest(".score").querySelector("dt");
  if (isOod) {
    confDt.textContent = "Status prediksi";
    $("confidence").textContent = "Di luar domain";
  } else {
    confDt.textContent =
      r.status === "inconclusive" ? "Skor tertinggi (di bawah ambang)" : `Skor keyakinan model untuk ${copy.label}`;
    $("confidence").textContent = pct.format(r.confidence);
  }
  $("timing").textContent = isOod
    ? `${num.format(r.processing_ms)} ms (validasi domain)`
    : `${num.format(r.processing_ms)} ms (model ${r.inference_ms.toLocaleString("id-ID", { maximumFractionDigits: 1 })} ms)`;

  const specEl = document.querySelector(".spectrum");
  const barsEl = document.querySelector(".bars");
  if (specEl) specEl.hidden = isOod;
  if (barsEl) barsEl.hidden = isOod;

  if (!isOod) {
    $("spectrum-pin").style.left = `${pPar * 100}%`;
    $("bar-par").style.width = `${pPar * 100}%`;
    $("bar-uninf").style.width = `${pUn * 100}%`;
    $("val-par").textContent = pct.format(pPar);
    $("val-uninf").textContent = pct.format(pUn);
    const t = state.thresholds;
    if (t) {
      $("zone-uninf").style.width = `${t.uninfected_max_score * 100}%`;
      $("zone-inc").style.width = `${(t.parasitized_min_score - t.uninfected_max_score) * 100}%`;
      $("zone-par").style.width = `${(1 - t.parasitized_min_score) * 100}%`;
      $("mark-high").style.left = `${t.parasitized_min_score * 100}%`;
      $("mark-low").style.left = `${t.uninfected_max_score * 100}%`;
      $("bars-note").textContent =
        `Garis penanda pada skor Parasitized: hasil Parasitized bila ≥ ${pct.format(t.parasitized_min_score)}, ` +
        `Uninfected bila ≤ ${pct.format(t.uninfected_max_score)}. Di antaranya: tidak meyakinkan. ` +
        "Skor adalah keyakinan model, bukan probabilitas klinis.";
    }
  }

  const ood = $("ood");
  ood.replaceChildren();
  if (r.out_of_domain?.length) {
    const head = document.createElement("li");
    head.textContent = "Citra di luar karakteristik yang didukung model:";
    head.style.listStyle = "none";
    head.style.marginLeft = "-1rem";
    head.style.fontWeight = "700";
    ood.append(head);
    r.out_of_domain.forEach((issue) => {
      const li = document.createElement("li");
      li.textContent = issue;
      ood.append(li);
    });
  }
  ood.hidden = !r.out_of_domain?.length;

  $("reference").hidden = !state.reference;
  if (state.reference) $("reference").textContent = `Label dataset untuk citra contoh ini: ${state.reference} (hanya untuk evaluasi demo).`;
  $("result-model").textContent = `Versi model ${r.model_version}`;

  if (recordSession) {
    recordSessionItem(r);
  }

  box.hidden = false;
  if (focusResult) box.focus({ preventScroll: true });
}

function recordSessionItem(r) {
  state.session.unshift({
    index: state.session.length + 1,
    time: new Date().toLocaleTimeString("id-ID", { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
    source: state.sourceLabel,
    reference: state.reference,
    blindGuess: state.blindGuess,
    status: r.status,
    scorePar: r.scores.Parasitized,
    scoreUninf: r.scores.Uninfected,
    inclusionRatio: r.image_features?.inclusion_ratio ?? 0,
    inDomain: !r.out_of_domain?.length,
    inferenceMs: r.inference_ms,
    modelVersion: r.model_version,
    previewUrl: state.previewUrl,
    blob: state.blob,
    metaText: $("file-meta").textContent,
    rawResult: r,
  });
  renderSession();
}

function renderSession() {
  const card = $("session-card");
  card.hidden = state.session.length === 0;
  $("session-count").textContent = String(state.session.length);

  const nPar = state.session.filter((s) => s.status === "parasitized").length;
  const nUninf = state.session.filter((s) => s.status === "uninfected").length;
  const nInc = state.session.filter((s) => s.status === "inconclusive").length;
  const blindItems = state.session.filter((s) => s.blindGuess);
  const blindAgree = blindItems.filter((s) => s.blindGuess === s.status).length;

  $("session-kpis").innerHTML = `
    <div class="kpi-box"><span>Total Spesimen</span><strong>${state.session.length}</strong></div>
    <div class="kpi-box"><span>Parasitized</span><strong style="color:var(--par)">${nPar}</strong></div>
    <div class="kpi-box"><span>Uninfected</span><strong style="color:var(--uninf)">${nUninf}</strong></div>
    <div class="kpi-box"><span>Perlu Tinjauan</span><strong style="color:var(--warn)">${nInc}</strong></div>
    <div class="kpi-box"><span>Kesepakatan Uji Buta</span><strong>${blindItems.length ? pct.format(blindAgree / blindItems.length) : "—"}</strong></div>
  `;

  const tbody = $("session-tbody");
  tbody.replaceChildren();
  const filtered = state.session.filter((item) => state.sessionFilter === "all" || item.status === state.sessionFilter);
  filtered.forEach((item) => {
    const tr = document.createElement("tr");
    const badgeClass = item.status === "parasitized" ? "badge-par" : item.status === "uninfected" ? "badge-uninf" : "badge-inc";
    const statusText = !item.inDomain ? "Di luar domain" : COPY[item.status].badge;
    const blindText = item.blindGuess
      ? (!item.inDomain ? `Ditolak OOD (${COPY[item.blindGuess].badge})`
        : (item.blindGuess === item.status ? `Cocok (${COPY[item.blindGuess].badge})` : `Beda (${COPY[item.blindGuess].badge})`))
      : "—";
    tr.innerHTML = `
      <td>${item.index}</td>
      <td>${item.time}</td>
      <td>${item.source}</td>
      <td><span class="badge-sm ${badgeClass}">${statusText}</span></td>
      <td>${item.inDomain ? pct.format(item.scorePar) : "—"}</td>
      <td>${item.inDomain ? pct.format(item.inclusionRatio) : "—"}</td>
      <td>${blindText}</td>
      <td>${item.inferenceMs.toLocaleString("id-ID", { maximumFractionDigits: 1 })} ms</td>`;
    tr.addEventListener("click", () => {
      if (item.previewUrl) {
        state.blob = item.blob || null;
        state.previewUrl = item.previewUrl;
        state.reference = item.reference;
        state.sourceLabel = item.source;
        state.blindGuess = item.blindGuess;
        state.viewMode = "orig";
        state.showCam = false;
        $("file-meta").textContent = item.metaText || "";
        $("analyze").disabled = !state.blob;
        $("preview").src = item.previewUrl;
        $("preview").hidden = false;
        $("eyepiece-empty").hidden = true;
        renderResult(item.rawResult, { focusResult: true, recordSession: false });
      }
    });
    tbody.append(tr);
  });
}

function preparePrintReport() {
  const now = new Date();
  $("prt-doc-id").textContent = `SKR-${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, "0")}${String(now.getDate()).padStart(2, "0")}-${String(state.session.length || 1).padStart(3, "0")}`;
  $("prt-date").textContent = now.toLocaleString("id-ID", { dateStyle: "medium", timeStyle: "short" });
  $("prt-model").textContent = state.modelInfo ? `${state.modelInfo.version} (T=${(state.modelInfo.calibration?.temperature || 1).toLocaleString("id-ID", { maximumFractionDigits: 3 })})` : "malaria-cnn-1.0.0";
  if (state.thresholds) {
    $("prt-thresholds").textContent = `≤ ${pct.format(state.thresholds.uninfected_max_score)} / ≥ ${pct.format(state.thresholds.parasitized_min_score)}`;
  }

  // Section I: Active Specimen Details + 5-Stage Visual Strip
  const activeItem = state.lastResult
    ? { rawResult: state.lastResult, previewUrl: state.previewUrl, source: state.sourceLabel, reference: state.reference }
    : state.session[0];

  const specBody = $("prt-specimen-body");
  if (activeItem && activeItem.rawResult) {
    const r = activeItem.rawResult;
    const dc = r.domain_checks || {};
    const f = r.image_features || {};
    const tta = r.tta?.angles || {};
    const st = r.pipeline_stages || {};
    const copy = COPY[r.status];
    const isPrintOod = Boolean(r.out_of_domain?.length);
    const domainStatus = !isPrintOod ? "Sesuai domain pelatihan" : `Di luar domain (${r.out_of_domain.join("; ")})`;

    specBody.innerHTML = `
      <div class="prt-spec-summary">
        <table class="prt-kv-table">
          <tbody>
            <tr><th>Sumber Spesimen</th><td>${activeItem.source}${activeItem.reference ? ` (Label uji: ${activeItem.reference})` : ""}</td></tr>
            <tr><th>Keputusan Model</th><td>${isPrintOod ? "Di luar domain — klasifikasi tidak dijalankan" : copy.label}</td></tr>
            <tr><th>Skor P(Parasitized)</th><td>${isPrintOod ? "Tidak berlaku (di luar domain)" : `${pct.format(r.scores.Parasitized)} (P(Uninfected): ${pct.format(r.scores.Uninfected)})`}</td></tr>
            <tr><th>Konsistensi Rotasi TTA</th><td>${isPrintOod ? "Tidak dijalankan" : `0°: ${pct.format(tta["0°"] ?? 0)} · 90°: ${pct.format(tta["90°"] ?? 0)} · 180°: ${pct.format(tta["180°"] ?? 0)} · 270°: ${pct.format(tta["270°"] ?? 0)} (σ = ${pct.format(r.tta?.std ?? 0)})`}</td></tr>
            <tr><th>Status Domain Input</th><td>${domainStatus}</td></tr>
            <tr><th>Waktu Pemrosesan</th><td>${num.format(r.processing_ms)} ms (Inferensi CNN: ${r.inference_ms.toLocaleString("id-ID", { maximumFractionDigits: 1 })} ms)</td></tr>
          </tbody>
        </table>
        <table class="prt-kv-table">
          <tbody>
            <tr><th>Dimensi &amp; Rasio Sisi</th><td>${dc.width || "—"} × ${dc.height || "—"} px (Rasio: ${(dc.aspect_ratio || 1).toLocaleString("id-ID")} · Tepi gelap: ${pct.format(dc.border_dark_fraction || 0)})</td></tr>
            <tr><th>Luas Area Sel (Otsu)</th><td>${isPrintOod ? "—" : `${pct.format(f.cell_area_ratio || 0)} dari bidang pandang`}</td></tr>
            <tr><th>Sirkularitas (4πA/P²)</th><td>${isPrintOod ? "—" : (f.circularity || 0).toLocaleString("id-ID", { minimumFractionDigits: 3 })}</td></tr>
            <tr><th>Kandidat Inklusi Giemsa</th><td>${isPrintOod ? "—" : `${pct.format(f.inclusion_ratio || 0)} area sel (${f.inclusion_Regions ?? 0} lokus terdeteksi)`}</td></tr>
            <tr><th>Ketajaman (Laplacian)</th><td>${(f.laplacian_variance || 0).toLocaleString("id-ID", { maximumFractionDigits: 1 })}</td></tr>
            <tr><th>Rerata RGB Sitoplasma</th><td>${isPrintOod ? "—" : `R: ${Math.round(f.mean_rgb?.[0] || 0)} · G: ${Math.round(f.mean_rgb?.[1] || 0)} · B: ${Math.round(f.mean_rgb?.[2] || 0)}`}</td></tr>
          </tbody>
        </table>
      </div>
      ${!isPrintOod && st.clahe ? `
      <div class="prt-stages-grid">
        <div class="prt-stage-item">
          <img src="${activeItem.previewUrl}" alt="Spesimen asli">
          <span class="prt-stage-title">0. Citra Spesimen Asli</span>
          <span class="prt-stage-cap">${dc.width || ""}×${dc.height || ""} px RGB</span>
        </div>
        <div class="prt-stage-item">
          <img src="${st.preprocessed}" alt="Normalisasi 64x64">
          <span class="prt-stage-title">1. Normalisasi 64×64</span>
          <span class="prt-stage-cap">Square padding &amp; bilinear</span>
        </div>
        <div class="prt-stage-item">
          <img src="${st.clahe}" alt="CLAHE CIE-LAB">
          <span class="prt-stage-title">2. CLAHE (CIE-LAB)</span>
          <span class="prt-stage-cap">Kontras adaptif kanal L*</span>
        </div>
        <div class="prt-stage-item">
          <img src="${st.segmentation}" alt="Segmentasi Otsu dan Morfologi">
          <span class="prt-stage-title">3. Otsu &amp; Morfologi</span>
          <span class="prt-stage-cap">Kontur sel &amp; lokus inklusi</span>
        </div>
        <div class="prt-stage-item">
          <img src="${st.cam_overlay}" alt="Peta Aktivasi CAM">
          <span class="prt-stage-title">4. Peta Perhatian CAM</span>
          <span class="prt-stage-cap">Aktivasi lapisan konvolusi</span>
        </div>
      </div>` : ""}
    `;
  } else {
    specBody.innerHTML = `<p class="prt-empty">Belum ada spesimen yang dianalisis pada sesi ini.</p>`;
  }

  // Section II: Session Summary & Table
  const chron = [...state.session].reverse();
  $("prt-session-total").textContent = String(chron.length);
  const nPar = chron.filter((s) => s.status === "parasitized").length;
  const nUninf = chron.filter((s) => s.status === "uninfected").length;
  const nInc = chron.filter((s) => s.status === "inconclusive").length;
  const avgMs = chron.length ? chron.reduce((acc, s) => acc + s.inferenceMs, 0) / chron.length : 0;
  const blindItems = chron.filter((s) => s.blindGuess);
  const blindAgree = blindItems.filter((s) => s.blindGuess === s.status).length;

  $("prt-kpis").innerHTML = `
    <div class="prt-kpi"><span>Total Spesimen</span><strong>${chron.length}</strong></div>
    <div class="prt-kpi"><span>Parasitized</span><strong>${nPar} (${chron.length ? pct.format(nPar / chron.length) : "0%"})</strong></div>
    <div class="prt-kpi"><span>Uninfected</span><strong>${nUninf} (${chron.length ? pct.format(nUninf / chron.length) : "0%"})</strong></div>
    <div class="prt-kpi"><span>Perlu Tinjauan</span><strong>${nInc} (${chron.length ? pct.format(nInc / chron.length) : "0%"})</strong></div>
    <div class="prt-kpi"><span>Rerata Inferensi / Uji Buta</span><strong>${avgMs.toLocaleString("id-ID", { maximumFractionDigits: 1 })} ms / ${blindItems.length ? pct.format(blindAgree / blindItems.length) : "—"}</strong></div>
  `;

  const ptbody = $("prt-session-tbody");
  ptbody.replaceChildren();
  if (!chron.length) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td colspan="9" style="text-align:center;font-style:italic;color:#555">Belum ada data spesimen dalam sesi ini.</td>`;
    ptbody.append(tr);
  } else {
    chron.forEach((item) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${item.index}</td>
        <td>${item.time}</td>
        <td>${item.source}</td>
        <td><strong>${item.inDomain ? COPY[item.status].badge : "Di luar domain"}</strong></td>
        <td>${item.inDomain ? pct.format(item.scorePar) : "—"}</td>
        <td>${item.inDomain ? pct.format(item.scoreUninf) : "—"}</td>
        <td>${item.inDomain ? pct.format(item.inclusionRatio) : "—"}</td>
        <td>${item.inDomain ? "Sesuai" : "Luar domain"}</td>
        <td>${item.inferenceMs.toLocaleString("id-ID", { maximumFractionDigits: 1 })}</td>`;
      ptbody.append(tr);
    });
  }

  // Section III: Model Validation Summary
  if (state.modelInfo) {
    const m = state.modelInfo;
    const t = m.test;
    const a = t.at_threshold_0_5;
    const ab = t.abstention;
    const cm = a.confusion_matrix;
    $("prt-eval-summary").innerHTML = `
      <div class="prt-eval-2col">
        <table class="prt-table">
          <thead>
            <tr><th>Metrik Test Set Independen (${num.format(t.n_images)} citra, ${t.n_patients} pasien)</th><th>Nilai</th><th>IK 95% (Bootstrap Pasien)</th></tr>
          </thead>
          <tbody>
            <tr><td>Sensitivitas (Parasitized, ambang 50%)</td><td><strong>${pct.format(a.sensitivity)}</strong></td><td>${pct.format(t.ci95.sensitivity[0])} – ${pct.format(t.ci95.sensitivity[1])}</td></tr>
            <tr><td>Spesifisitas (Uninfected, ambang 50%)</td><td><strong>${pct.format(a.specificity)}</strong></td><td>${pct.format(t.ci95.specificity[0])} – ${pct.format(t.ci95.specificity[1])}</td></tr>
            <tr><td>Precision / F1-Score</td><td><strong>${pct.format(a.precision)} / ${pct.format(a.f1)}</strong></td><td>F1: ${pct.format(t.ci95.f1[0])} – ${pct.format(t.ci95.f1[1])}</td></tr>
            <tr><td>AUROC</td><td><strong>${pct.format(a.auroc)}</strong></td><td>${pct.format(t.ci95.auroc[0])} – ${pct.format(t.ci95.auroc[1])}</td></tr>
            <tr><td>Sensitivitas &amp; Spesifisitas (Aturan Abstensi)</td><td><strong>${pct.format(ab.sensitivity_decided)} &amp; ${pct.format(ab.specificity_decided)}</strong></td><td>Cakupan keputusan: ${pct.format(ab.coverage)}</td></tr>
          </tbody>
        </table>
        <table class="prt-table">
          <thead>
            <tr><th colspan="3">Confusion Matrix &amp; Konfigurasi Pipeline</th></tr>
          </thead>
          <tbody>
            <tr><td>Benar Positif (TP) / Salah Negatif (FN)</td><td colspan="2"><strong>${num.format(cm.tp)} TP</strong> / <strong>${num.format(cm.fn)} FN</strong> (dari 1.012 sel Parasitized)</td></tr>
            <tr><td>Benar Negatif (TN) / Salah Positif (FP)</td><td colspan="2"><strong>${num.format(cm.tn)} TN</strong> / <strong>${num.format(cm.fp)} FP</strong> (dari 2.050 sel Uninfected)</td></tr>
            <tr><td>Arsitektur &amp; Parameter</td><td colspan="2">${m.architecture} (${num.format(m.parameters)} parameter)</td></tr>
            <tr><td>Prapemrosesan Standar</td><td colspan="2">RGB → Square Black Pad → Bilinear 64×64 → Normalisasi Train</td></tr>
            <tr><td>Status Gerbang Eksperimen</td><td colspan="2"><strong>${m.quality_gate.passed_at_0_5 ? "LULUS (Sens ≥ 95% & Spes ≥ 90%)" : "Prototipe Riset"}</strong></td></tr>
          </tbody>
        </table>
      </div>
    `;
  }
}

function triggerPrint() {
  preparePrintReport();
  window.print();
}

function exportSessionCsv() {
  if (!state.session.length) return;
  const header = ["no", "waktu", "sumber", "status_model", "skor_parasitized", "skor_uninfected", "rasio_inklusi", "uji_buta", "dalam_domain", "inferensi_ms", "versi_model"];
  const rows = [...state.session].reverse().map((s) => [
    s.index, s.time, `"${s.source.replace(/"/g, '""')}"`, s.inDomain ? s.status : "out_of_domain",
    s.inDomain ? s.scorePar.toFixed(4) : "", s.inDomain ? s.scoreUninf.toFixed(4) : "", s.inDomain ? s.inclusionRatio.toFixed(4) : "",
    s.blindGuess || "", s.inDomain ? "ya" : "tidak",
    s.inferenceMs.toFixed(1), s.modelVersion,
  ]);
  const csv = [header.join(","), ...rows.map((r) => r.join(","))].join("\r\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `skrining-sesi-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

async function refreshOpsMetrics() {
  try {
    const m = await (await fetch("/api/metrics")).json();
    if (m.latency_ms && m.latency_ms.n > 0) {
      $("header-ops").textContent = `Operasional: ${m.latency_ms.n} uji · p95 ${m.latency_ms.p95} ms`;
    }
  } catch {
    // ignore
  }
}

function renderAbout(m) {
  const t = m.test;
  const a = t.at_threshold_0_5;
  const ab = t.abstention;
  const ci = t.ci95;
  const row = (name, key, src) =>
    `<tr><td>${name}</td><td><strong>${pct.format(src[key])}</strong></td><td>${pct.format(ci[key][0])} – ${pct.format(ci[key][1])}</td></tr>`;
  const cm = a.confusion_matrix;
  $("header-version").textContent = `Model: ${m.version}`;
  $("about-body").innerHTML = `
    <p>Versi <strong>${m.version}</strong> (${m.architecture || "MalariaCNN"} · ${num.format(m.parameters || 1200000)} parameter), dilatih ${new Date(m.trained_at).toLocaleDateString("id-ID", { dateStyle: "long" })}.
       ${m.intended_use}</p>

    <div class="eval-grid">
      <div class="eval-card">
        <h4>Performa pada test set independen (ambang 50%)</h4>
        <p style="margin:0 0 .6rem;font-size:.84rem;color:var(--ink-2)">${num.format(t.n_images)} citra dari ${t.n_patients} pasien yang terpisah dari pelatihan dan validasi (IK 95% bootstrap per pasien).</p>
        <table>
          <thead><tr><th>Metrik</th><th>Nilai</th><th>IK 95%</th></tr></thead>
          <tbody>
            ${row("Sensitivitas Parasitized", "sensitivity", a)}
            ${row("Spesifisitas Uninfected", "specificity", a)}
            ${row("Precision", "precision", a)}
            ${row("F1", "f1", a)}
            ${row("AUROC", "auroc", a)}
          </tbody>
        </table>
      </div>

      <div class="eval-card">
        <h4>Aturan aplikasi (dengan status tidak meyakinkan)</h4>
        <p style="margin:0 0 .6rem;font-size:.84rem;color:var(--ink-2)">Skor terkalibrasi (T = ${(m.calibration?.temperature || 1).toLocaleString("id-ID", { maximumFractionDigits: 3 })}). Ambang keputusan: ≤ ${pct.format(m.thresholds.uninfected_max_score)} Uninfected, ≥ ${pct.format(m.thresholds.parasitized_min_score)} Parasitized.</p>
        <table>
          <thead><tr><th>Metrik operasional</th><th>Nilai</th><th>IK 95%</th></tr></thead>
          <tbody>
            ${row("Citra yang diputuskan", "coverage", ab)}
            ${row("Sensitivitas pada yang diputuskan", "sensitivity_decided", ab)}
            ${row("Spesifisitas pada yang diputuskan", "specificity_decided", ab)}
            ${row("Salah negatif yakin / semua Parasitized", "confident_false_negative_rate", ab)}
          </tbody>
        </table>
      </div>
    </div>

    <div class="eval-grid" style="margin-top:1rem">
      <div class="eval-card">
        <h4>Confusion matrix (test set independen, ambang 50%)</h4>
        <div class="cm-grid" role="table" aria-label="Confusion matrix">
          <div></div>
          <div class="cm-head">Pred. Parasitized</div>
          <div class="cm-head">Pred. Uninfected</div>
          <div class="cm-head">Label Parasitized</div>
          <div class="cm-cell cm-tp"><strong>${num.format(cm.tp)}</strong>Benar positif (TP)</div>
          <div class="cm-cell cm-fn"><strong>${num.format(cm.fn)}</strong>Salah negatif (FN)</div>
          <div class="cm-head">Label Uninfected</div>
          <div class="cm-cell cm-fp"><strong>${num.format(cm.fp)}</strong>Salah positif (FP)</div>
          <div class="cm-cell cm-tn"><strong>${num.format(cm.tn)}</strong>Benar negatif (TN)</div>
        </div>
        <p style="margin:.65rem 0 0;font-size:.82rem;color:var(--ink-2)">
          Gerbang eksperimen internal (sensitivitas ≥ 95% dan spesifisitas ≥ 90%):
          <strong>${m.quality_gate.passed_at_0_5 ? "tercapai (LULUS)" : "belum tercapai"}</strong>. Ini target eksperimen, bukan klaim klinis.
        </p>
      </div>

      <div class="eval-card">
        <h4>Montase analisis kegagalan pada test set independen</h4>
        <p style="margin:0 0 .4rem;font-size:.82rem;color:var(--ink-2)">16 kasus salah negatif terburuk (2 baris atas) dan 16 kasus salah positif terburuk (2 baris bawah) dari 3.062 citra uji:</p>
        <img class="failure-img" src="/api/failures.png" alt="Montase kasus kegagalan model pada test set" loading="lazy">
      </div>
    </div>

    <div class="eval-card" style="margin-top:1rem">
      <h4>Arsitektur pengolahan citra, karakteristik input &amp; batasan model</h4>
      <p style="margin:0 0 .5rem;font-size:.85rem">${m.supported_input.description} Sisi ${m.supported_input.min_side_px}–${m.supported_input.max_side_px} px, rasio sisi ≤ ${m.supported_input.max_aspect_ratio.toLocaleString("id-ID")}. Citra di luar karakteristik ini selalu diberi status tidak meyakinkan.</p>
      <ul style="margin:0;padding-left:1.2rem;font-size:.85rem">${m.limitations.map((l) => `<li>${l}</li>`).join("")}</ul>
    </div>`;
}

function renderSamples(samples) {
  if (!samples.length) return;
  state.demoSamples = samples;
  const row = $("samples-row");
  samples.forEach((s, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sample";
    b.setAttribute("aria-pressed", "false");
    b.setAttribute("aria-label", `Citra contoh ${i + 1}`);
    b.innerHTML = `<img src="/samples/${encodeURIComponent(s.file)}" alt=""><span class="sample-num" aria-hidden="true">${i + 1}</span>`;
    b.addEventListener("click", async () => {
      try {
        const res = await fetch(`/samples/${encodeURIComponent(s.file)}`);
        if (!res.ok) throw new Error();
        const blob = await res.blob();
        await selectImage(blob, { reference: s.label, sourceLabel: `Contoh #${i + 1} (${s.label})` });
        if (state.blob) b.setAttribute("aria-pressed", "true");
      } catch {
        showError("Citra contoh tidak dapat dimuat. Unggah citra sendiri.");
      }
    });
    row.append(b);
  });
  $("samples").hidden = false;
}

async function init() {
  $("file").addEventListener("change", (e) => handleFileSelection(e.target.files));
  $("analyze").addEventListener("click", analyze);
  $("reset").addEventListener("click", () => {
    resetAll();
    $("file").focus();
  });

  state.blindMode = $("blind-mode").checked;
  $("blind-box").hidden = !state.blindMode;
  $("blind-mode").addEventListener("change", (e) => {
    state.blindMode = e.target.checked;
    $("blind-box").hidden = !state.blindMode;
    resetBlindChoice();
  });
  document.querySelectorAll(".blind-choice").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.blindGuess = btn.dataset.guess;
      document.querySelectorAll(".blind-choice").forEach((b) => b.classList.toggle("is-picked", b === btn));
      $("blind-selected").textContent = `Tebakan Anda: ${COPY[state.blindGuess].badge}. Klik Analisis citra untuk membandingkan.`;
      if (state.blob && !$("analyze").disabled && !state.lastResult) analyze();
    });
  });

  const setView = (mode) => {
    state.viewMode = mode;
    updateLoupeUI();
  };
  $("btn-view-orig").addEventListener("click", () => setView("orig"));
  $("btn-view-clahe").addEventListener("click", () => setView("clahe"));
  $("btn-view-seg").addEventListener("click", () => setView("segmentation"));
  $("btn-view-64").addEventListener("click", () => setView("preprocessed"));
  $("btn-cam").addEventListener("click", () => {
    state.showCam = !state.showCam;
    updateLoupeUI();
  });
  $("btn-zoom").addEventListener("click", () => {
    state.zoom = !state.zoom;
    updateLoupeUI();
  });

  document.querySelectorAll(".dip-card").forEach((card) => {
    card.addEventListener("click", () => {
      const st = card.dataset.stage;
      if (st === "cam") {
        state.viewMode = "orig";
        state.showCam = true;
      } else {
        state.viewMode = st;
        state.showCam = false;
      }
      updateLoupeUI();
    });
  });

  $("btn-batch-demo").addEventListener("click", async () => {
    if (!state.demoSamples.length) return;
    const items = [];
    for (let i = 0; i < state.demoSamples.length; i++) {
      const s = state.demoSamples[i];
      const res = await fetch(`/samples/${encodeURIComponent(s.file)}`);
      if (res.ok) {
        items.push({ blob: await res.blob(), reference: s.label, sourceLabel: `Contoh #${i + 1} (${s.label})` });
      }
    }
    await runBatchItems(items);
  });

  document.querySelectorAll(".filter-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.sessionFilter = pill.dataset.filter;
      document.querySelectorAll(".filter-pill").forEach((p) => p.classList.toggle("is-active", p === pill));
      renderSession();
    });
  });
  $("print-report").addEventListener("click", triggerPrint);
  $("print-single").addEventListener("click", triggerPrint);
  window.addEventListener("beforeprint", preparePrintReport);

  $("export-csv").addEventListener("click", exportSessionCsv);
  $("clear-session").addEventListener("click", () => {
    state.session = [];
    renderSession();
  });

  document.addEventListener("keydown", (e) => {
    if (e.target.matches("input, textarea, select") || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "u" || e.key === "U") {
      e.preventDefault();
      $("file").click();
    } else if (e.key === "r" || e.key === "R") {
      e.preventDefault();
      resetAll();
    } else if (e.key === "c" || e.key === "C") {
      if (!$("btn-cam").disabled) {
        e.preventDefault();
        state.showCam = !state.showCam;
        updateLoupeUI();
      }
    } else if (e.key === "Enter" && document.activeElement === document.body && !$("analyze").disabled) {
      e.preventDefault();
      analyze();
    } else if (/^[1-6]$/.test(e.key)) {
      const btn = document.querySelectorAll(".sample")[Number(e.key) - 1];
      if (btn) {
        e.preventDefault();
        btn.click();
      }
    }
  });

  const drop = $("drop");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("is-over")));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    handleFileSelection(e.dataTransfer.files);
  });

  try {
    const cfg = await (await fetch("/api/config")).json();
    state.maxBytes = cfg.max_upload_bytes;
    state.thresholds = cfg.model.thresholds;
    state.supportedInput = cfg.model.supported_input;
    state.modelInfo = cfg.model;
    $("max-mb").textContent = num.format(cfg.max_upload_bytes / 1048576);
    resetDomainBox();
    renderSamples(cfg.demo_samples || []);
    renderAbout(cfg.model);
    refreshOpsMetrics();
  } catch {
    $("about-body").innerHTML = "<p>Informasi model tidak dapat dimuat. Muat ulang halaman.</p>";
    setStatus("Layanan analisis belum siap. Muat ulang halaman beberapa saat lagi.");
  }
}

init();
