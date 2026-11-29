// main.js — Logika 3 Tab UI Google Pixel OS (Prediksi, Dashboard & Riwayat, Info Model AI)
(function () {
  "use strict";

  const healthPill = document.getElementById("healthPill");
  const healthText = document.getElementById("healthText");
  const tabButtons = document.querySelectorAll(".seg-btn");
  const tabPanels = {
    predict: document.getElementById("panel-predict"),
    dashboard: document.getElementById("panel-dashboard"),
    model: document.getElementById("panel-model"),
  };

  // Tab 1 elements
  const form = document.getElementById("predictForm");
  const jumlahBukuInput = document.getElementById("jumlah_buku");
  const lamaPinjamInput = document.getElementById("rata_lama_pinjam");
  const jenisAnggotaSelect = document.getElementById("jenis_anggota");
  const btnSubmit = document.getElementById("btnSubmit");
  const btnReset = document.getElementById("btnReset");
  const hasilEl = document.getElementById("hasil");

  // Tab 2 elements
  const btnRefreshDashboard = document.getElementById("btnRefreshDashboard");
  const kpiTotal = document.getElementById("kpiTotal");
  const kpiLate = document.getElementById("kpiLate");
  const kpiRatio = document.getElementById("kpiRatio");
  const monthlyStatsList = document.getElementById("monthlyStatsList");
  const filterBulan = document.getElementById("filterBulan");
  const filterPrediksi = document.getElementById("filterPrediksi");
  const logsCountLabel = document.getElementById("logsCountLabel");
  const logsTableWrap = document.getElementById("logsTableWrap");
  const btnExportCsv = document.getElementById("btnExportCsv");

  // Tab 3 elements
  const modelProfileGrid = document.getElementById("modelProfileGrid");
  const modelMetricsGrid = document.getElementById("modelMetricsGrid");
  const modelCmGrid = document.getElementById("modelCmGrid");
  const modelComparisonWrap = document.getElementById("modelComparisonWrap");

  let modelInfoLoaded = false;

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatPct(decimalVal) {
    return `${(Number(decimalVal || 0) * 100).toFixed(1)}%`;
  }

  // --- Health Status Pill (GET /health) ---
  async function loadHealth() {
    try {
      const res = await fetch("/health");
      const data = await res.json();
      if (res.ok && data.status === "ok") {
        healthPill.className = "meta-pill status-ok";
        healthText.textContent = `Aktif · ${data.model_version} (thr ${Number(data.threshold).toFixed(2)})`;
      } else {
        healthPill.className = "meta-pill status-down";
        healthText.textContent = "Layanan terdegradasi · Model belum siap";
      }
    } catch (_err) {
      healthPill.className = "meta-pill status-down";
      healthText.textContent = "Server tidak terjangkau";
    }
  }

  // --- Tab Navigation ---
  function switchTab(target) {
    tabButtons.forEach((btn) => {
      const active = btn.dataset.tab === target;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });

    Object.entries(tabPanels).forEach(([key, panel]) => {
      if (panel) {
        panel.hidden = key !== target;
      }
    });

    if (target === "dashboard") {
      loadDashboard();
    } else if (target === "model" && !modelInfoLoaded) {
      loadModelInfo();
    }
  }

  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // --- TAB 1: PREDIKSI ---
  function renderEmpty() {
    hasilEl.className = "pixel-widget";
    hasilEl.innerHTML = `
      <div class="widget-empty">
        <span class="material-symbols-rounded" aria-hidden="true">insights</span>
        <span>Lengkapi data peminjaman di atas, lalu tekan <strong>Prediksi</strong> untuk melihat estimasi ketepatan pengembalian dan saran tindak lanjut.</span>
      </div>
    `;
  }

  function renderError(message) {
    hasilEl.className = "pixel-widget status-error";
    hasilEl.innerHTML = `
      <div class="widget-empty" style="color: inherit;">
        <span class="material-symbols-rounded" style="color: inherit;" aria-hidden="true">error</span>
        <span style="font-weight: 600;">${escapeHtml(message)}</span>
      </div>
    `;
  }

  function renderResult(data, payload) {
    const isLate = data.prediksi === 1;
    const probLatePct = Math.min(100, Math.max(0, Number(data.probabilitas_terlambat ?? data.probabilitas) * 100));
    const confPct = Math.min(100, Math.max(0, Number(data.probabilitas) * 100));
    hasilEl.className = `pixel-widget ${isLate ? "status-high" : "status-low"}`;

    const iconName = isLate ? "history_toggle_off" : "check_circle";
    const actionIcon = isLate ? "notifications_active" : "verified";
    const anggotaText = payload.jenis_anggota === 1 ? "Dosen/Tendik" : "Mahasiswa";
    const thresholdText = Number(data.threshold ?? 0.5).toFixed(2);

    hasilEl.innerHTML = `
      <div class="widget-top">
        <span class="status-pill">
          <span class="material-symbols-rounded" aria-hidden="true">${iconName}</span>
          ${escapeHtml(data.label)}
        </span>
        <span class="class-chip">Kelas ${escapeHtml(data.prediksi)} &middot; Threshold ${thresholdText}</span>
      </div>

      <div class="widget-clock-row">
        <div class="widget-number">${probLatePct.toFixed(1)}%</div>
        <div class="widget-caption">Probabilitas Terlambat<br>Keyakinan kelas ${confPct.toFixed(1)}%</div>
      </div>

      <div class="pixel-progress-track">
        <div class="pixel-progress-fill" style="width: ${probLatePct.toFixed(1)}%;"></div>
      </div>

      <div class="recommendation-box">
        <span class="material-symbols-rounded" aria-hidden="true">${actionIcon}</span>
        <span>${escapeHtml(data.rekomendasi || "Tidak ada rekomendasi tambahan.")}</span>
      </div>

      <div class="summary-chips">
        <div class="summary-chip">
          <span class="chip-label">Jumlah Buku</span>
          <span class="chip-val">${escapeHtml(payload.jumlah_buku)} buku</span>
        </div>
        <div class="summary-chip">
          <span class="chip-label">Rata Pinjam</span>
          <span class="chip-val">${escapeHtml(payload.rata_lama_pinjam)} hari</span>
        </div>
        <div class="summary-chip">
          <span class="chip-label">Anggota</span>
          <span class="chip-val">${anggotaText}</span>
        </div>
        <div class="summary-chip">
          <span class="chip-label">ID Log</span>
          <span class="chip-val">#${escapeHtml(data.log_id ?? "-")}</span>
        </div>
      </div>
    `;
  }

  async function submitPrediction() {
    const bukuVal = jumlahBukuInput.value.trim();
    const lamaVal = lamaPinjamInput.value.trim();

    if (bukuVal === "" || lamaVal === "") {
      renderError("Harap lengkapi Jumlah Buku Dipinjam dan Rata-rata Lama Pinjam.");
      return;
    }

    const payload = {
      jumlah_buku: parseInt(bukuVal, 10),
      rata_lama_pinjam: parseFloat(lamaVal),
      jenis_anggota: parseInt(jenisAnggotaSelect.value, 10),
    };

    btnSubmit.disabled = true;
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        renderError(`Permintaan gagal (${res.status}): ${data.error || "Terjadi kesalahan input."}`);
        return;
      }
      renderResult(data, payload);
    } catch (_err) {
      renderError("Tidak dapat terhubung ke server API. Pastikan layanan Flask sedang berjalan.");
    } finally {
      btnSubmit.disabled = false;
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    submitPrediction();
  });

  btnReset.addEventListener("click", () => {
    form.reset();
    renderEmpty();
    jumlahBukuInput.focus();
  });

  // --- TAB 2: DASHBOARD & RIWAYAT ---
  function updateExportCsvHref() {
    const params = new URLSearchParams({ format: "csv" });
    if (filterBulan.value) params.set("bulan", filterBulan.value);
    if (filterPrediksi.value !== "") params.set("prediksi", filterPrediksi.value);
    btnExportCsv.href = `/api/logs?${params.toString()}`;
  }

  function populateMonthOptions(stats) {
    const prev = filterBulan.value;
    const months = stats.map((s) => s.bulan);
    const options = ['<option value="">Semua Bulan</option>'].concat(
      months.map((m) => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`)
    );
    filterBulan.innerHTML = options.join("");
    if (months.includes(prev)) {
      filterBulan.value = prev;
    }
  }

  function renderMonthlyStats(stats) {
    if (!Array.isArray(stats) || stats.length === 0) {
      kpiTotal.textContent = "0";
      kpiLate.textContent = "0";
      kpiRatio.textContent = "0%";
      monthlyStatsList.innerHTML = '<div class="empty-state">Belum ada riwayat prediksi yang tercatat.</div>';
      return;
    }

    const totalAll = stats.reduce((acc, s) => acc + Number(s.total_permintaan || 0), 0);
    const lateAll = stats.reduce((acc, s) => acc + Number(s.diprediksi_terlambat || 0), 0);
    const ratioAll = totalAll > 0 ? (lateAll / totalAll) * 100 : 0;

    kpiTotal.textContent = String(totalAll);
    kpiLate.textContent = String(lateAll);
    kpiRatio.textContent = `${ratioAll.toFixed(1)}%`;

    monthlyStatsList.innerHTML = stats
      .map((s) => {
        const ratio = Math.min(100, Math.max(0, Number(s.rasio_terlambat_persen || 0)));
        return `
          <div class="monthly-row">
            <div class="monthly-row-top">
              <span class="monthly-title">${escapeHtml(s.bulan)}</span>
              <span class="monthly-meta">
                ${escapeHtml(s.diprediksi_terlambat)} terlambat dari ${escapeHtml(s.total_permintaan)} transaksi
                (${ratio.toFixed(1)}%) &middot; Rata P(Terlambat) ${(Number(s.rata_probabilitas_terlambat || 0) * 100).toFixed(1)}%
              </span>
            </div>
            <div class="pixel-progress-track">
              <div class="pixel-progress-fill" style="width: ${ratio.toFixed(1)}%;"></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderLogsTable(data) {
    const items = data.items || [];
    logsCountLabel.textContent = `${data.total ?? items.length} baris`;

    if (items.length === 0) {
      logsTableWrap.innerHTML = '<div class="empty-state">Tidak ada log prediksi untuk filter yang dipilih.</div>';
      return;
    }

    const rowsHtml = items
      .map((row) => {
        const isLate = Number(row.prediksi) === 1;
        const anggota = Number(row.jenis_anggota) === 1 ? "Dosen/Tendik" : "Mahasiswa";
        const badgeCls = isLate ? "badge-high" : "badge-low";
        const waktuShort = String(row.waktu || "").replace("T", " ");
        const pLate = (Number(row.probabilitas_terlambat ?? row.probabilitas) * 100).toFixed(1);
        return `
          <tr>
            <td>#${escapeHtml(row.id)}</td>
            <td>${escapeHtml(waktuShort)}</td>
            <td>${escapeHtml(row.jumlah_buku)} buku</td>
            <td>${escapeHtml(row.rata_lama_pinjam)} hari</td>
            <td>${anggota}</td>
            <td><span class="badge-pill ${badgeCls}">${escapeHtml(row.label)}</span></td>
            <td>${pLate}%</td>
          </tr>
        `;
      })
      .join("");

    logsTableWrap.innerHTML = `
      <table class="pixel-table">
        <thead>
          <tr>
            <th>ID</th>
            <th>Waktu</th>
            <th>Buku</th>
            <th>Rata Pinjam</th>
            <th>Anggota</th>
            <th>Prediksi</th>
            <th>P(Terlambat)</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    `;
  }

  async function loadLogs() {
    updateExportCsvHref();
    const params = new URLSearchParams({ limit: "50", offset: "0" });
    if (filterBulan.value) params.set("bulan", filterBulan.value);
    if (filterPrediksi.value !== "") params.set("prediksi", filterPrediksi.value);

    try {
      const res = await fetch(`/api/logs?${params.toString()}`);
      const data = await res.json();
      if (!res.ok) {
        logsTableWrap.innerHTML = `<div class="empty-state">${escapeHtml(data.error || "Gagal memuat log.")}</div>`;
        return;
      }
      renderLogsTable(data);
    } catch (_err) {
      logsTableWrap.innerHTML = '<div class="empty-state">Gagal terhubung ke endpoint /api/logs.</div>';
    }
  }

  async function loadDashboard() {
    try {
      const res = await fetch("/api/stats/monthly?limit=12");
      const stats = await res.json();
      if (res.ok) {
        populateMonthOptions(stats);
        renderMonthlyStats(stats);
      } else {
        monthlyStatsList.innerHTML = `<div class="empty-state">${escapeHtml(stats.error || "Gagal memuat statistik.")}</div>`;
      }
    } catch (_err) {
      monthlyStatsList.innerHTML = '<div class="empty-state">Gagal terhubung ke endpoint /api/stats/monthly.</div>';
    }
    await loadLogs();
  }

  filterBulan.addEventListener("change", loadLogs);
  filterPrediksi.addEventListener("change", loadLogs);
  btnRefreshDashboard.addEventListener("click", loadDashboard);

  // --- TAB 3: INFO MODEL AI ---
  function renderModelInfo(info) {
    const ds = info.dataset || {};
    const tm = info.test_metrics || {};
    const cv = info.cv_summary || {};
    const cm = info.confusion_matrix || {};
    const cmp = info.model_comparison || [];

    modelProfileGrid.innerHTML = `
      <div class="info-tile">
        <div class="info-tile-label">Algoritma Terpilih</div>
        <div class="info-tile-val">${escapeHtml(info.selected_model || "-")}</div>
      </div>
      <div class="info-tile">
        <div class="info-tile-label">Versi Model &amp; Threshold</div>
        <div class="info-tile-val">${escapeHtml(info.model_version)} &middot; Threshold ${Number(info.threshold).toFixed(2)}</div>
      </div>
      <div class="info-tile">
        <div class="info-tile-label">Ukuran Dataset (Train / Test)</div>
        <div class="info-tile-val">${escapeHtml(ds.total_rows ?? "-")} baris (${escapeHtml(ds.train_rows ?? "-")} latih / ${escapeHtml(ds.test_rows ?? "-")} uji)</div>
      </div>
      <div class="info-tile">
        <div class="info-tile-label">Validasi Silang &amp; ROC-AUC Test</div>
        <div class="info-tile-val">${escapeHtml(info.cv_folds ?? 5)}-Fold Stratified CV &middot; AUC ${Number(tm.roc_auc || 0).toFixed(4)}</div>
      </div>
    `;

    const metricCards = [
      { key: "accuracy", label: "Accuracy", icon: "check_circle" },
      { key: "precision", label: "Precision", icon: "target" },
      { key: "recall", label: "Recall (Prioritas)", icon: "crisis_alert", accent: true },
      { key: "f1", label: "F1-score", icon: "balance" },
    ];

    modelMetricsGrid.innerHTML = metricCards
      .map((m) => {
        const testVal = formatPct(tm[m.key]);
        const cvMean = cv[m.key] ? formatPct(cv[m.key].mean) : "-";
        const cvStd = cv[m.key] ? `${(cv[m.key].std * 100).toFixed(1)}%` : "-";
        return `
          <div class="kpi-card ${m.accent ? "is-accent" : ""}">
            <div class="kpi-label">
              <span class="material-symbols-rounded" aria-hidden="true">${m.icon}</span>
              ${m.label}
            </div>
            <div class="kpi-value">${testVal}</div>
            <div class="kpi-sub">CV: ${cvMean} (&plusmn;${cvStd})</div>
          </div>
        `;
      })
      .join("");

    modelCmGrid.innerHTML = `
      <div class="cm-cell cm-good">
        <div class="cm-num">${escapeHtml(cm.tn ?? 0)}</div>
        <div class="cm-title">True Negative (TN)</div>
        <div class="cm-desc">Aktual Tepat Waktu, diprediksi Tepat Waktu</div>
      </div>
      <div class="cm-cell cm-err">
        <div class="cm-num">${escapeHtml(cm.fp ?? 0)}</div>
        <div class="cm-title">False Positive (FP)</div>
        <div class="cm-desc">Aktual Tepat Waktu, diberi pengingat tambahan</div>
      </div>
      <div class="cm-cell cm-err">
        <div class="cm-num">${escapeHtml(cm.fn ?? 0)}</div>
        <div class="cm-title">False Negative (FN)</div>
        <div class="cm-desc">Aktual Terlambat, namun terlewat dari deteksi</div>
      </div>
      <div class="cm-cell cm-good">
        <div class="cm-num">${escapeHtml(cm.tp ?? 0)}</div>
        <div class="cm-title">True Positive (TP)</div>
        <div class="cm-desc">Aktual Terlambat, berhasil terdeteksi dini</div>
      </div>
    `;

    if (cmp.length > 0) {
      const rows = cmp
        .map((row) => {
          const isSelected = row.name === info.selected_model;
          return `
            <tr class="${isSelected ? "is-highlighted" : ""}">
              <td>${escapeHtml(row.name)}${isSelected ? " (Aktif)" : ""}</td>
              <td>${formatPct(row.cv_mean?.accuracy)}</td>
              <td>${formatPct(row.cv_mean?.precision)}</td>
              <td>${formatPct(row.cv_mean?.recall)}</td>
              <td>${formatPct(row.cv_mean?.f1)}</td>
              <td>${Number(row.cv_mean?.roc_auc || 0).toFixed(4)}</td>
            </tr>
          `;
        })
        .join("");

      modelComparisonWrap.innerHTML = `
        <table class="pixel-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Accuracy</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1-score</th>
              <th>ROC-AUC</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    } else {
      modelComparisonWrap.innerHTML = '<div class="empty-state">Data perbandingan model belum tersedia.</div>';
    }
  }

  async function loadModelInfo() {
    try {
      const res = await fetch("/api/model-info");
      const data = await res.json();
      if (!res.ok) {
        modelProfileGrid.innerHTML = `<div class="empty-state">${escapeHtml(data.error || "Info model tidak tersedia.")}</div>`;
        return;
      }
      renderModelInfo(data);
      modelInfoLoaded = true;
    } catch (_err) {
      modelProfileGrid.innerHTML = '<div class="empty-state">Gagal terhubung ke endpoint /api/model-info.</div>';
    }
  }

  // Initial load
  loadHealth();
})();
