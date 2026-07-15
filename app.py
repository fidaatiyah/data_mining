"""
DFU Wound Segmentation - Web Prototype Backend
================================================
Backend Flask untuk prototype web dari sistem segmentasi dan pengukuran
luas Diabetic Foot Ulcer (DFU) menggunakan model YOLO11-Seg.

Arsitektur mengikuti Bab 3.9 (Implementasi Sistem) pada dokumen skripsi:
- Frontend  : Halaman web (menggantikan aplikasi mobile untuk keperluan prototype)
- Backend   : Python Flask sebagai REST API untuk proses inferensi model
- Model     : YOLO11-Seg (format .pt / PyTorch, via library Ultralytics)
- Output    : Mask segmentasi, luas luka (piksel), persentase luas luka

Cara pakai singkat:
    1. (Opsional) Taruh model hasil training Anda di models/best.pt
       Jika file itu tidak ada, aplikasi otomatis memakai bobot YOLO11-Seg
       pretrained (COCO) sebagai MODE DEMO -> hasil segmentasi TIDAK
       spesifik luka DFU, hanya untuk menunjukkan alur sistem end-to-end.
    2. pip install -r requirements.txt
    3. python app.py
    4. Buka http://localhost:5000 di browser
"""

import os
import uuid
import logging
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dfu-web")

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"
MODEL_DIR = BASE_DIR / "models"
CUSTOM_WEIGHTS = MODEL_DIR / "best.pt"
FALLBACK_WEIGHTS = "yolo11n-seg.pt"  # otomatis diunduh oleh ultralytics jika belum ada

ALLOWED_EXT = {"png", "jpg", "jpeg"}
MAX_CONTENT_LENGTH = 15 * 1024 * 1024  # 15 MB

UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# ---------------------------------------------------------------------------
# Pemuatan model (dilakukan sekali saat server start, bukan setiap request)
# ---------------------------------------------------------------------------
model = None
model_source = None
model_error = None

def load_model():
    global model, model_source, model_error
    try:
        from ultralytics import YOLO
    except ImportError as e:
        model_error = (
            "Library 'ultralytics' belum terpasang. Jalankan: pip install -r requirements.txt"
        )
        logger.error(model_error)
        return

    if CUSTOM_WEIGHTS.exists():
        weights_path = str(CUSTOM_WEIGHTS)
        model_source = "custom"
        logger.info("Memuat model hasil fine-tuning: %s", weights_path)
    else:
        weights_path = FALLBACK_WEIGHTS
        model_source = "fallback"
        logger.warning(
            "models/best.pt tidak ditemukan. Memakai bobot pretrained '%s' "
            "sebagai MODE DEMO (bukan model DFU hasil training skripsi).",
            FALLBACK_WEIGHTS,
        )

    try:
        model = YOLO(weights_path)
    except Exception as e:  # noqa: BLE001
        model_error = f"Gagal memuat model: {e}"
        logger.exception(model_error)


load_model()


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def get_combined_mask(result):
    """
    Menggabungkan seluruh instance mask menjadi satu mask biner (union),
    diresize ke ukuran citra asli, agar area tumpang-tindih antar instance
    tidak dihitung dua kali dan posisi piksel sesuai citra asli.
    Mengembalikan (combined_mask, num_instances).
    """
    orig_h, orig_w = result.orig_shape

    if result.masks is None:
        return np.zeros((orig_h, orig_w), dtype=np.uint8), 0

    masks = result.masks.data.cpu().numpy()  # (N, mask_h, mask_w)
    if len(masks) == 0:
        return np.zeros((orig_h, orig_w), dtype=np.uint8), 0

    combined = np.zeros((orig_h, orig_w), dtype=np.uint8)
    for m in masks:
        m_resized = cv2.resize(
            m.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
        )
        combined = np.logical_or(combined, m_resized > 0.5).astype(np.uint8)

    return combined, int(len(masks))


def compute_wound_area(result):
    """
    Menghitung luas luka berdasarkan mask segmentasi.
    Mengikuti Persamaan 3.1 dan 3.2 pada dokumen skripsi:
        L = sum(M(x,y)) untuk M(x,y) = 1        (3.1)
        P = (L / T) x 100%                       (3.2)
    Mengembalikan (info_dict, combined_mask) agar mask bisa dipakai ulang
    untuk membuat citra masker terpisah.
    """
    orig_h, orig_w = result.orig_shape
    total_pixels = orig_h * orig_w

    combined, num_instances = get_combined_mask(result)
    area_pixels = int(combined.sum())
    area_percentage = round((area_pixels / total_pixels) * 100, 2) if total_pixels else 0.0

    info = {
        "area_pixels": area_pixels,
        "area_percentage": area_percentage,
        "total_pixels": total_pixels,
        "num_instances": num_instances,
    }
    return info, combined


@app.route("/")
def index():
    return render_template(
        "index.html",
        model_source=model_source,
        model_error=model_error,
    )


@app.route("/api/health")
def health():
    return jsonify(
        {
            "status": "ok" if model is not None else "model_not_loaded",
            "model_source": model_source,
            "model_error": model_error,
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"success": False, "message": model_error or "Model belum siap."}), 503

    if "image" not in request.files:
        return jsonify({"success": False, "message": "Tidak ada file citra yang dikirim."}), 400

    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify(
            {"success": False, "message": "Format file harus JPG/JPEG/PNG."}
        ), 400

    # Confidence & IoU threshold bisa diatur dari frontend (slider), dengan
    # fallback ke nilai default skripsi (Tabel 3.4 / konfigurasi inferensi).
    def _parse_float(name, default, lo, hi):
        raw = request.form.get(name, default)
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = default
        return max(lo, min(hi, val))

    conf = _parse_float("conf", 0.25, 0.01, 0.99)
    iou = _parse_float("iou", 0.45, 0.01, 0.99)

    ext = file.filename.rsplit(".", 1)[1].lower()
    uid = uuid.uuid4().hex[:12]
    safe_name = secure_filename(f"{uid}.{ext}")
    upload_path = UPLOAD_DIR / safe_name
    file.save(upload_path)

    try:
        results = model.predict(
            source=str(upload_path), conf=conf, iou=iou, imgsz=640, verbose=False
        )
        result = results[0]

        area_info, combined_mask = compute_wound_area(result)

        # Citra overlay (mask + bounding box di atas citra asli)
        annotated_bgr = result.plot()
        result_name = f"{uid}_result.jpg"
        cv2.imwrite(str(RESULT_DIR / result_name), annotated_bgr)

        # Citra mask biner murni (putih = luka, hitam = latar)
        mask_img = (combined_mask * 255).astype(np.uint8)
        mask_name = f"{uid}_mask.png"
        cv2.imwrite(str(RESULT_DIR / mask_name), mask_img)

    except Exception as e:  # noqa: BLE001
        logger.exception("Inference gagal")
        return jsonify({"success": False, "message": f"Inference gagal: {e}"}), 500

    return jsonify(
        {
            "success": True,
            "model_source": model_source,
            "original_image": f"/uploads/{safe_name}",
            "result_image": f"/results/{result_name}",
            "mask_image": f"/results/{mask_name}",
            "detected": area_info["num_instances"] > 0,
            "conf": conf,
            "iou": iou,
            **area_info,
        }
    )


@app.route("/api/evaluation")
def evaluation():
    """
    Menyajikan hasil lima skenario pengujian model (Tabel 3.5, Bab 3.8
    dokumen skripsi) untuk ditampilkan di halaman web sebagai bukti
    performa model, terpisah dari hasil inferensi per-citra di atas
    (karena metrik seperti IoU/Dice/mAP butuh ground truth dan dihitung
    saat evaluasi di notebook, bukan saat inferensi satu citra tanpa label).
    Sumber data: evaluation_results.json - isi manual dengan angka hasil
    pengujian Anda yang sebenarnya dari notebook/Bab 4 skripsi.
    """
    eval_path = BASE_DIR / "evaluation_results.json"
    if not eval_path.exists():
        return jsonify({"scenarios": [], "note": "evaluation_results.json tidak ditemukan."})

    try:
        import json

        with open(eval_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return jsonify(data)
    except Exception as e:  # noqa: BLE001
        logger.exception("Gagal membaca evaluation_results.json")
        return jsonify({"scenarios": [], "note": f"Gagal membaca data: {e}"}), 500


@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route("/results/<path:filename>")
def serve_result(filename):
    return send_from_directory(RESULT_DIR, filename)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
