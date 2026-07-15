(function () {
  "use strict";

  // ========== DOM REFS ==========
  const uploadArea = document.getElementById("uploadArea");
  const fileInput = document.getElementById("fileInput");
  const previewImg = document.getElementById("previewImg");
  const processBtn = document.getElementById("processBtn");
  const spinner = document.getElementById("spinner");
  const placeholder = document.getElementById("placeholder");
  const resultContainer = document.getElementById("resultContainer");
  const resultImg = document.getElementById("resultImg");
  const maskImg = document.getElementById("maskImg");
  const statusContainer = document.getElementById("statusContainer");
  const metricsContainer = document.getElementById("metricsContainer");

  const confSlider = document.getElementById("confSlider");
  const iouSlider = document.getElementById("iouSlider");
  const confVal = document.getElementById("confVal");
  const iouVal = document.getElementById("iouVal");

  let uploadedFile = null;

  // ========== SLIDER UPDATE ==========
  confSlider.addEventListener("input", function () {
    confVal.textContent = parseFloat(this.value).toFixed(2);
  });
  iouSlider.addEventListener("input", function () {
    iouVal.textContent = parseFloat(this.value).toFixed(2);
  });

  // ========== UPLOAD HANDLING ==========
  function handleFile(file) {
    if (!file) return;

    const allowed = ["image/jpeg", "image/png", "image/jpg"];
    if (!allowed.includes(file.type)) {
      alert("Format file tidak didukung. Gunakan JPG atau PNG.");
      return;
    }

    if (file.size > 16 * 1024 * 1024) {
      alert("Ukuran file terlalu besar. Maksimal 16MB.");
      return;
    }

    uploadedFile = file;

    const reader = new FileReader();
    reader.onload = function (e) {
      previewImg.src = e.target.result;
      previewImg.style.display = "block";
      processBtn.disabled = false;
      resultContainer.style.display = "none";
      placeholder.style.display = "block";
    };
    reader.readAsDataURL(file);
  }

  uploadArea.addEventListener("click", function () {
    fileInput.click();
  });

  fileInput.addEventListener("change", function () {
    if (this.files && this.files[0]) {
      handleFile(this.files[0]);
    }
  });

  uploadArea.addEventListener("dragover", function (e) {
    e.preventDefault();
    this.classList.add("dragover");
  });

  uploadArea.addEventListener("dragleave", function (e) {
    e.preventDefault();
    this.classList.remove("dragover");
  });

  uploadArea.addEventListener("drop", function (e) {
    e.preventDefault();
    this.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
      fileInput.files = e.dataTransfer.files;
    }
  });

  // ========== SEGMENTASI NYATA (fetch ke backend Flask + YOLO11-Seg) ==========
  // Menggantikan simulasi berbasis kanvas sebelumnya. Sekarang citra benar-benar
  // dikirim ke endpoint /predict, diproses oleh model YOLO11-Seg di server, dan
  // hasil (overlay + mask + metrik luas) dikembalikan sebagai JSON.
  async function runSegmentation(file, conf, iou) {
    const formData = new FormData();
    formData.append("image", file);
    formData.append("conf", conf);
    formData.append("iou", iou);

    const res = await fetch("/predict", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok || !data.success) {
      throw new Error(data.message || "Analisis gagal di server.");
    }
    return data;
  }

  processBtn.addEventListener("click", async function () {
    if (!uploadedFile) return;

    this.disabled = true;
    spinner.style.display = "block";
    placeholder.style.display = "none";
    resultContainer.style.display = "none";

    const conf = parseFloat(confSlider.value);
    const iou = parseFloat(iouSlider.value);

    try {
      const data = await runSegmentation(uploadedFile, conf, iou);

      // === TAMPILKAN HASIL ===
      resultImg.src = data.result_image + "?t=" + Date.now();
      maskImg.src = data.mask_image + "?t=" + Date.now();

      const statusHtml = data.detected
        ? '<span class="status-badge detected">✅ Luka Terdeteksi</span>'
        : '<span class="status-badge not-detected">⚠️ Tidak Terdeteksi Luka</span>';
      statusContainer.innerHTML = statusHtml;

      const areaCm2 = (data.area_pixels * (0.026 * 0.026)).toFixed(2);

      metricsContainer.innerHTML = `
        <div class="metric-box green">
            <div class="value">${data.area_pixels.toLocaleString("id-ID")}</div>
            <div class="label">🟩 Luas Luka (px²)</div>
        </div>
        <div class="metric-box orange">
            <div class="value">${data.area_percentage.toFixed(2)}%</div>
            <div class="label">📊 Persentase Gambar</div>
        </div>
        <div class="metric-box red">
            <div class="value">${areaCm2} cm²</div>
            <div class="label">📏 Estimasi Luas</div>
        </div>
        <div class="metric-box" style="border-left-color: #6c757d;">
            <div class="value" style="font-size:0.9rem;">Conf: ${data.conf.toFixed(2)} · IoU: ${data.iou.toFixed(2)}</div>
            <div class="label">🎯 Threshold Dipakai</div>
        </div>
        <div class="metric-box" style="border-left-color: #6f42c1;">
            <div class="value" style="font-size:1.1rem;">${data.num_instances}</div>
            <div class="label">🔢 Jumlah Instance Luka</div>
        </div>
      `;

      resultContainer.style.display = "block";
      placeholder.style.display = "none";
    } catch (error) {
      console.error("Error:", error);
      alert("Terjadi kesalahan saat memproses gambar: " + error.message);
      placeholder.style.display = "block";
      resultContainer.style.display = "none";
    } finally {
      this.disabled = false;
      spinner.style.display = "none";
    }
  });

  // ========== PANEL EVALUASI (5 METRIK) — PERSISTEN VIA localStorage ==========
  // Sebelumnya nilai hanya bertahan selama halaman dibuka (in-memory). Sekarang
  // disimpan di localStorage browser, jadi tetap ada walau halaman di-refresh.
  const EVAL_STORAGE_KEY = "dfuEvalMetrics";
  const evalFields = ["evalIoU", "evalDice", "evalPrecision", "evalRecall", "evalMAP"];

  function loadEvalMetrics() {
    try {
      const saved = JSON.parse(localStorage.getItem(EVAL_STORAGE_KEY) || "{}");
      evalFields.forEach((id) => {
        const el = document.getElementById(id);
        if (el && saved[id] !== undefined) el.value = saved[id];
      });
    } catch (e) {
      console.warn("Gagal memuat metrik evaluasi tersimpan:", e);
    }
  }

  function saveEvalMetrics() {
    const data = {};
    evalFields.forEach((id) => {
      const el = document.getElementById(id);
      if (el) data[id] = el.value;
    });
    try {
      localStorage.setItem(EVAL_STORAGE_KEY, JSON.stringify(data));
    } catch (e) {
      console.warn("Gagal menyimpan metrik evaluasi:", e);
    }
  }

  evalFields.forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("change", saveEvalMetrics);
  });

  loadEvalMetrics();

  // ========== INISIALISASI ==========
  console.log("🩺 DFU Wound Segmentation Prototype (terhubung ke backend) siap digunakan!");
})();
