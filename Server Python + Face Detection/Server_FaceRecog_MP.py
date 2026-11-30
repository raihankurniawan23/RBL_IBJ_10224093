import os
import sys
import glob
import time
import threading

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

print("[BOOT] Memulai server lokal Meja Pintar & memuat library (OpenCV, YOLO, DeepFace)...", flush=True)

import cv2
import telebot
from flask import Flask, request, jsonify
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS
from ultralytics import YOLO
from deepface import DeepFace

# --- 1. KONFIGURASI TOKEN & MODEL ---
TOKEN_TELEGRAM = "9284389854:AAGIU4XhSeX03jYaMStZ0oKlO4RE01OaMj4"
TOKEN_INFLUXDB = "5LZu80VgWVC-PL-zZWLhNySukQUeMXXbFQ1Kc67IGnVW6r3PFk8aZcCMFgl1h_yn3RmApLZs6ted6QbU3uENsA=="
ORG = "RBL_Project"
BUCKET = "data_meja"
URL_INFLUX = "http://localhost:8086"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_YOLO = os.path.join(BASE_DIR, "best.pt")

# Pengaturan Deteksi & Timeout
CONF_USER_YOLO = 0.6          # Confidence minimal YOLO kelas 'user' saat diverifikasi bersama DeepFace
CONF_USER_FALLBACK = 0.6       # Confidence minimal YOLO jika DeepFace tidak aktif (foto_user tidak ada)
CONF_USER_KEEPALIVE = 0.65      # Confidence minimal 'user' saat sudah online agar timer tidak habis
CONF_NON_USER = 0.6            # Confidence minimal kelas 'non user' untuk peringatan orang asing
WAJIB_YOLO_USER = True          # True = butuh YOLO 'user' + DeepFace cocok untuk aktivasi awal

DEEPFACE_MODEL = "SFace"        # Model DeepFace yang dipakai (sama dengan face_recognition.py)
DEEPFACE_DETECTOR = "opencv"    # Detektor wajah bawaan OpenCV (offline, tanpa download tambahan)
DEEPFACE_INTERVAL_DETIK = 0.35  # Jeda minimal antar pengecekan DeepFace
DEEPFACE_EXPIRE_DETIK = 2.5     # Hasil DeepFace kedaluwarsa jika wajah lama tidak terlihat
DEEPFACE_KONFIRMASI_ASING = 2   # Jumlah hasil DeepFace "STRANGER" beruntun sebelum kirim alert
FRAME_KONFIRMASI_ASING = 5      # Jumlah frame YOLO 'non user' beruntun sebelum kirim alert
COOLDOWN_ASING_DETIK = 30       # Jeda antar notifikasi orang asing (detik)
TIMEOUT_NULL_DETIK = 180        # 3 menit (180 detik) tanpa user -> sistem kembali offline
MATIKAN_KAMERA_SAAT_TIMEOUT = False  # Ubah ke True jika kamera ingin ikut mati saat timeout

influx_client = InfluxDBClient(url=URL_INFLUX, token=TOKEN_INFLUXDB, org=ORG)
write_api = influx_client.write_api(write_options=SYNCHRONOUS)
app = Flask(__name__)
bot = telebot.TeleBot(TOKEN_TELEGRAM)
state_lock = threading.Lock()

# --- 2. STATE GLOBAL SISTEM ---
state = {
    "chat_id": None,
    "kamera_aktif": False,      # Diaktifkan lewat perintah Telegram
    "sistem_aktif": False,      # Baru True jika user terverifikasi (YOLO + DeepFace)
    "last_seen_user": 0.0,      # Pencatat waktu terakhir user terlihat
    "last_notif_asing": 0.0,    # Cooldown notifikasi orang asing
    "suhu": 0.0,
    "cahaya": 0,
    "cmd_lampu": 0,
    "cmd_kipas": 0,
    "notif_panas_terkirim": False
}

# State worker background untuk DeepFace agar tampilan kamera tetap mulus
df_lock = threading.Lock()
df_event = threading.Event()
df_job = {"frame": None, "roi": None, "busy": False}
df_result = {
    "status": "IDLE",           # IDLE | VERIFIED | STRANGER | NO_FACE
    "face_box": None,           # (x, y, w, h) pada koordinat frame penuh
    "confidence": 0.0,
    "distance": 1.0,
    "timestamp": 0.0,
    "seq": 0
}


def kirim_telegram_async(chat_id, teks):
    """Mengirim pesan Telegram di background thread agar loop kamera/Flask tidak terblokir."""
    if not chat_id:
        return

    def _send():
        try:
            bot.send_message(chat_id, teks, parse_mode="Markdown")
        except Exception as e:
            print(f"[WARN] Gagal mengirim pesan Telegram: {e}", flush=True)

    threading.Thread(target=_send, daemon=True).start()


def klasifikasi_label_yolo(raw_label):
    """Menormalisasi nama kelas YOLO menjadi 'user' atau 'non_user'."""
    norm = str(raw_label).strip().lower().replace("_", " ").replace("-", " ")
    if norm == "user":
        return "user"
    return "non_user"


def muat_referensi_deepface():
    """Memuat foto_user.* dan menghasilkan embedding SFace sekali saat startup."""
    ekstensi_valid = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    kandidat = [
        p for p in sorted(glob.glob(os.path.join(BASE_DIR, "foto_user.*")))
        if os.path.splitext(p)[1].lower() in ekstensi_valid
    ]
    if not kandidat:
        print("[WARN] File foto_user.* tidak ditemukan. Verifikasi DeepFace dinonaktifkan (fallback YOLO-only).", flush=True)
        return None

    foto_path = kandidat[0]
    img_ref_bgr = cv2.imread(foto_path)
    if img_ref_bgr is None:
        print(f"[WARN] Gagal membaca {foto_path}. Verifikasi DeepFace dinonaktifkan (fallback YOLO-only).", flush=True)
        return None

    print(f"[INFO] Memuat model DeepFace ({DEEPFACE_MODEL}) & foto referensi: {os.path.basename(foto_path)}...", flush=True)
    try:
        try:
            reps = DeepFace.represent(
                img_path=img_ref_bgr,
                model_name=DEEPFACE_MODEL,
                detector_backend=DEEPFACE_DETECTOR,
                enforce_detection=True,
            )
        except ValueError:
            reps = DeepFace.represent(
                img_path=img_ref_bgr,
                model_name=DEEPFACE_MODEL,
                detector_backend=DEEPFACE_DETECTOR,
                enforce_detection=False,
            )
        ref_embedding = [float(x) for x in reps[0]["embedding"]]
        print(f"[INFO] DeepFace ({DEEPFACE_MODEL}) siap! Dimensi embedding: {len(ref_embedding)}", flush=True)
        return ref_embedding
    except Exception as e:
        print(f"[WARN] Gagal inisialisasi DeepFace ({e}). Menggunakan fallback YOLO-only.", flush=True)
        return None


def verifikasi_wajah_deepface(frame, roi, ref_embedding):
    """Mendeteksi wajah dengan OpenCV dan mencocokkannya ke embedding foto_user."""
    h, w = frame.shape[:2]

    if roi is not None:
        x1, y1, x2, y2 = roi
        pad_x = max(20, int((x2 - x1) * 0.25))
        pad_y = max(20, int((y2 - y1) * 0.25))
        rx1 = max(0, x1 - pad_x)
        ry1 = max(0, y1 - pad_y)
        rx2 = min(w, x2 + pad_x)
        ry2 = min(h, y2 + pad_y)
        crop = frame[ry1:ry2, rx1:rx2]

        if crop.size > 0:
            try:
                hasil = DeepFace.verify(
                    img1_path=crop,
                    img2_path=ref_embedding,
                    model_name=DEEPFACE_MODEL,
                    detector_backend=DEEPFACE_DETECTOR,
                    enforce_detection=True,
                    silent=True,
                )
                area = hasil.get("facial_areas", {}).get("img1", {})
                face_box = None
                if area.get("w") and area.get("h"):
                    face_box = (rx1 + int(area["x"]), ry1 + int(area["y"]), int(area["w"]), int(area["h"]))
                status = "VERIFIED" if hasil.get("verified") else "STRANGER"
                return status, face_box, float(hasil.get("confidence", 0.0)), float(hasil.get("distance", 1.0))
            except ValueError:
                pass

    try:
        hasil = DeepFace.verify(
            img1_path=frame,
            img2_path=ref_embedding,
            model_name=DEEPFACE_MODEL,
            detector_backend=DEEPFACE_DETECTOR,
            enforce_detection=True,
            silent=True,
        )
        area = hasil.get("facial_areas", {}).get("img1", {})
        face_box = None
        if area.get("w") and area.get("h"):
            face_box = (int(area["x"]), int(area["y"]), int(area["w"]), int(area["h"]))
        status = "VERIFIED" if hasil.get("verified") else "STRANGER"
        return status, face_box, float(hasil.get("confidence", 0.0)), float(hasil.get("distance", 1.0))
    except ValueError:
        return "NO_FACE", None, 0.0, 1.0


def deepface_worker(ref_embedding):
    """Worker thread terpisah untuk menjalankan DeepFace tanpa membuat kamera patah-patah."""
    while True:
        df_event.wait()
        with df_lock:
            frame = df_job["frame"]
            roi = df_job["roi"]
            df_job["frame"] = None
            df_job["roi"] = None
            df_event.clear()

        if frame is None:
            with df_lock:
                df_job["busy"] = False
            continue

        try:
            status, face_box, conf_df, dist_df = verifikasi_wajah_deepface(frame, roi, ref_embedding)
        except Exception as e:
            print(f"[WARN] Error DeepFace worker: {e}", flush=True)
            status, face_box, conf_df, dist_df = "NO_FACE", None, 0.0, 1.0

        with df_lock:
            df_result["status"] = status
            df_result["face_box"] = face_box
            df_result["confidence"] = conf_df
            df_result["distance"] = dist_df
            df_result["timestamp"] = time.time()
            df_result["seq"] += 1
            df_job["busy"] = False


# --- 3. HANDLER TELEGRAM BOT ---
@bot.message_handler(commands=['start', 'status'])
def send_welcome(message):
    with state_lock:
        state["chat_id"] = message.chat.id
        status_oled = "ONLINE" if state["sistem_aktif"] else "OFFLINE"
        status_cam = "AKTIF" if state["kamera_aktif"] else "MATI"
        suhu = state["suhu"]
        cahaya = state["cahaya"]
        lampu = "ON" if state["cmd_lampu"] else "OFF"
        kipas = "ON" if state["cmd_kipas"] else "OFF"

    teks = (
        f"🖥️ *Status OLED:* {status_oled} | 📷 *Kamera:* {status_cam}\n"
        f"🌡️ Suhu: {suhu} °C | 💡 Cahaya: {cahaya}\n"
        f"🔌 Lampu: {lampu} | 🌀 Kipas: {kipas}\n\n"
        "*Perintah:*\n"
        "• `aktifkan meja pintar` / `matikan meja pintar`\n"
        "• `nyalakan kipas` / `matikan kipas`\n"
        "• `nyalakan lampu` / `matikan lampu`"
    )
    bot.reply_to(message, teks, parse_mode="Markdown")


@bot.message_handler(func=lambda message: True)
def handle_text_command(message):
    teks = (message.text or "").lower()

    with state_lock:
        state["chat_id"] = message.chat.id

        # 1. Buka Kamera Deteksi User via Telegram
        if any(k in teks for k in ["aktifkan meja", "hidupkan meja", "meja aktif", "mulai meja"]):
            state["kamera_aktif"] = True
            state["last_notif_asing"] = 0.0
            sudah_online = state["sistem_aktif"]
            balasan = (
                "✅ *Kamera aktif dan sistem sudah ONLINE.*"
                if sudah_online
                else "📷 *Kamera deteksi user diaktifkan!* Silakan duduk di depan kamera (menunggu verifikasi YOLO + wajah DeepFace untuk mengaktifkan OLED)."
            )

        elif any(k in teks for k in ["matikan meja", "nonaktifkan meja", "meja offline"]):
            state["kamera_aktif"] = False
            state["sistem_aktif"] = False
            state["cmd_lampu"] = 0
            state["cmd_kipas"] = 0
            state["notif_panas_terkirim"] = False
            balasan = "💤 *Sistem dan kamera dimatikan.* OLED kembali OFFLINE."

        # 2. Kontrol Kipas (Human-in-the-Loop)
        elif any(k in teks for k in ["nyalakan kipas", "hidupkan kipas", "idupin kipas", "kipas on"]):
            if not state["sistem_aktif"]:
                balasan = "⚠️ OLED masih OFFLINE (wajah user belum terverifikasi)."
            else:
                state["cmd_kipas"] = 1
                balasan = "🌀 Perintah diterima! *Kipas dinyalakan.*"

        elif any(k in teks for k in ["matikan kipas", "matiin kipas", "kipas off"]):
            state["cmd_kipas"] = 0
            balasan = "🌀 *Kipas dimatikan.*"

        # 3. Kontrol Lampu
        elif any(k in teks for k in ["nyalakan lampu", "hidupkan lampu", "idupin lampu", "lampu on"]):
            if not state["sistem_aktif"]:
                balasan = "⚠️ OLED masih OFFLINE (wajah user belum terverifikasi)."
            else:
                state["cmd_lampu"] = 1
                balasan = "💡 Perintah diterima! *Lampu belajar dinyalakan.*"

        elif any(k in teks for k in ["matikan lampu", "matiin lampu", "lampu off"]):
            state["cmd_lampu"] = 0
            balasan = "💡 *Lampu belajar dimatikan.*"

        else:
            balasan = "Perintah tidak dikenali. Ketik `aktifkan meja pintar`, `nyalakan kipas`, atau `nyalakan lampu`."

    bot.reply_to(message, balasan, parse_mode="Markdown")


# --- 4. SERVER FLASK (KOMUNIKASI 2 ARAH DENGAN ESP32 & GRAFANA) ---
@app.route('/send_data', methods=['POST'])
def receive_data():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"status": "no data"}), 400

    suhu = float(data.get('suhu', 0))
    cahaya = int(data.get('cahaya', 0))

    kirim_notif_panas = False
    with state_lock:
        state["suhu"] = suhu
        state["cahaya"] = cahaya
        aktif = state["sistem_aktif"]
        cmd_lampu = state["cmd_lampu"]
        cmd_kipas = state["cmd_kipas"]
        chat_id = state["chat_id"]

        # Notifikasi Suhu Panas (Hanya saat sistem online, tanpa menyalakan relay otomatis)
        if aktif:
            if suhu >= 29.5 and cmd_kipas == 0:
                if chat_id and not state["notif_panas_terkirim"]:
                    state["notif_panas_terkirim"] = True
                    kirim_notif_panas = True
            elif suhu < 29.5:
                state["notif_panas_terkirim"] = False

    # Catat log ke InfluxDB untuk Grafana (jangan gagalkan respon ESP32 jika InfluxDB bermasalah)
    try:
        point = Point("kondisi_meja") \
            .field("suhu", suhu) \
            .field("cahaya", cahaya) \
            .field("relay_lampu", cmd_lampu) \
            .field("relay_kipas", cmd_kipas) \
            .field("status_user", 1 if aktif else 0)
        write_api.write(bucket=BUCKET, org=ORG, record=point)
    except Exception as e:
        print(f"[WARN] Gagal menulis ke InfluxDB: {e}", flush=True)

    if kirim_notif_panas:
        kirim_telegram_async(
            chat_id,
            f"🔥 *Peringatan Suhu Panas!* Suhu meja saat ini *{suhu} °C*.\nBalas `nyalakan kipas` jika ingin menghidupkannya."
        )

    print(f"[ESP32] Aktif={aktif} | Suhu={suhu}C | LDR={cahaya} -> Lampu={cmd_lampu}, Kipas={cmd_kipas}", flush=True)

    return jsonify({
        "status": "sukses",
        "aktif": aktif,
        "lampu": cmd_lampu,
        "kipas": cmd_kipas
    }), 200


def run_flask():
    print("[INFO] Server Flask berjalan di port 5000...", flush=True)
    app.run(host='0.0.0.0', port=5000, use_reloader=False, threaded=True)


def run_telegram():
    print("[INFO] Telegram Bot aktif menunggu pesan...", flush=True)
    while True:
        try:
            bot.infinity_polling(timeout=20, long_polling_timeout=10)
        except Exception as e:
            print(f"[WARN] Koneksi Telegram terputus ({e}), mencoba lagi dalam 3 detik...", flush=True)
            time.sleep(3)


def buka_webcam(gunakan_dshow=True):
    """Membuka webcam dengan CAP_DSHOW terlebih dahulu agar tidak hang di Windows."""
    if gunakan_dshow:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(0)


# --- 5. LOOP DETEKSI YOLOv8 + DEEPFACE (AKTIF SETELAH PERINTAH TELEGRAM) ---
def run_yolo_controller(model, ref_embedding):
    cap = None
    fail_read_count = 0
    non_user_streak = 0
    df_stranger_streak = 0
    last_df_submit = 0.0
    last_seen_df_seq = 0
    gunakan_dshow = True
    pakai_deepface = ref_embedding is not None
    print("[INFO] Controller kamera siap. Kirim 'aktifkan meja pintar' ke Telegram untuk mulai.", flush=True)

    while True:
        with state_lock:
            kamera_aktif = state["kamera_aktif"]

        # Jika belum diaktifkan lewat Telegram, pastikan kamera tertutup
        if not kamera_aktif:
            if cap is not None:
                cap.release()
                cv2.destroyAllWindows()
                cap = None
                print("[KAMERA] Webcam ditutup.", flush=True)
            fail_read_count = 0
            non_user_streak = 0
            df_stranger_streak = 0
            with df_lock:
                df_result["status"] = "IDLE"
                df_result["face_box"] = None
                df_result["timestamp"] = 0.0
                last_seen_df_seq = df_result["seq"]
            time.sleep(0.3)
            continue

        # Buka webcam saat perintah Telegram diterima
        if cap is None:
            print("[KAMERA] Membuka webcam untuk verifikasi user & wajah...", flush=True)
            cap = buka_webcam(gunakan_dshow=gunakan_dshow)
            if not cap.isOpened():
                print("[ERROR] Webcam gagal dibuka. Mencoba ulang dalam 2 detik...", flush=True)
                cap.release()
                cap = None
                gunakan_dshow = not gunakan_dshow
                time.sleep(2)
                continue
            print("[KAMERA] Webcam aktif.", flush=True)

        ret, frame = cap.read()
        if not ret:
            fail_read_count += 1
            if fail_read_count == 1 or fail_read_count % 20 == 0:
                print(f"[ERROR] Gagal membaca frame dari webcam ({fail_read_count}x).", flush=True)
            if fail_read_count >= 30:
                cap.release()
                cap = None
                fail_read_count = 0
                gunakan_dshow = not gunakan_dshow
            time.sleep(0.1)
            continue

        fail_read_count = 0

        # 1. Jalankan deteksi YOLO (kelas 'user' dan 'non user')
        results = model(frame, conf=0.50, verbose=False)
        boxes = results[0].boxes

        user_yolo_verified = False
        user_yolo_fallback = False
        user_yolo_present = False
        non_user_yolo_detected = False
        best_roi = None
        best_roi_conf = -1.0

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            raw_label = (
                model.names.get(cls_id, str(cls_id))
                if isinstance(model.names, dict)
                else model.names[cls_id]
            )
            jenis = klasifikasi_label_yolo(raw_label)

            if conf > best_roi_conf:
                best_roi_conf = conf
                best_roi = (x1, y1, x2, y2)

            if jenis == "user":
                if conf >= CONF_USER_FALLBACK:
                    user_yolo_fallback = True
                if conf >= CONF_USER_YOLO:
                    user_yolo_verified = True
                if conf >= CONF_USER_KEEPALIVE:
                    user_yolo_present = True
                    warna = (0, 200, 255)
                    label_box = f"YOLO: USER ({conf:.2f})"
                else:
                    warna = (0, 165, 255)
                    label_box = f"YOLO: USER? ({conf:.2f})"
            else:
                if conf >= CONF_NON_USER:
                    non_user_yolo_detected = True
                warna = (0, 100, 255)
                label_box = f"YOLO: NON USER ({conf:.2f})"

            cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 2)
            cv2.putText(
                frame, label_box, (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, warna, 2
            )

        now = time.time()

        # 2. Kirim frame ke worker DeepFace jika YOLO mendeteksi objek/orang
        df_status = "DISABLED"
        df_face_box = None
        df_conf = 0.0
        if pakai_deepface:
            if len(boxes) > 0 and (now - last_df_submit >= DEEPFACE_INTERVAL_DETIK):
                with df_lock:
                    if not df_job["busy"]:
                        df_job["frame"] = frame.copy()
                        df_job["roi"] = best_roi
                        df_job["busy"] = True
                        last_df_submit = now
                        df_event.set()

            with df_lock:
                df_seq = df_result["seq"]
                raw_df_status = df_result["status"]
                df_ts = df_result["timestamp"]
                raw_face_box = df_result["face_box"]
                df_conf = df_result["confidence"]

            if len(boxes) == 0 or (now - df_ts > DEEPFACE_EXPIRE_DETIK):
                df_status = "NO_FACE"
                df_face_box = None
                if len(boxes) == 0:
                    df_stranger_streak = 0
            else:
                df_status = raw_df_status
                df_face_box = raw_face_box
                if df_seq != last_seen_df_seq:
                    last_seen_df_seq = df_seq
                    if df_status == "STRANGER":
                        df_stranger_streak += 1
                    else:
                        df_stranger_streak = 0

        # Gambar kotak wajah hasil DeepFace jika tersedia
        if df_face_box is not None:
            fx, fy, fw, fh = df_face_box
            if df_status == "VERIFIED":
                warna_df = (0, 255, 0)
                teks_df = f"WAJAH USER ({df_conf:.0f}%)"
            else:
                warna_df = (0, 0, 255)
                teks_df = f"WAJAH ASING! ({df_conf:.0f}%)"
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), warna_df, 2)
            cv2.rectangle(frame, (fx, max(0, fy - 24)), (fx + fw, fy), warna_df, -1)
            cv2.putText(
                frame, teks_df, (fx + 4, max(16, fy - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
            )

        # 3. Evaluasi gabungan YOLO + DeepFace untuk transisi state sistem
        kirim_online = False
        kirim_asing = False
        kirim_offline = False
        sisa_timeout = None

        with state_lock:
            chat_id = state["chat_id"]
            sedang_aktif = state["sistem_aktif"]

            if pakai_deepface:
                deepface_ok = (df_status == "VERIFIED")
                deepface_stranger = (df_status == "STRANGER")
                aktivasi_ok = (deepface_ok and user_yolo_verified) if WAJIB_YOLO_USER else deepface_ok
                keepalive_ok = deepface_ok or (user_yolo_present and not deepface_stranger)
            else:
                deepface_ok = False
                aktivasi_ok = user_yolo_fallback
                keepalive_ok = user_yolo_present

            if aktivasi_ok or (sedang_aktif and keepalive_ok):
                state["last_seen_user"] = now
                non_user_streak = 0
                df_stranger_streak = 0
                if not sedang_aktif and aktivasi_ok:
                    state["sistem_aktif"] = True
                    kirim_online = True
            else:
                if non_user_yolo_detected and not user_yolo_present and not deepface_ok:
                    non_user_streak += 1
                else:
                    non_user_streak = 0

                asing_yolo = (non_user_streak >= FRAME_KONFIRMASI_ASING)
                asing_deepface = (pakai_deepface and df_stranger_streak >= DEEPFACE_KONFIRMASI_ASING)

                if asing_yolo or asing_deepface:
                    if now - state["last_notif_asing"] >= COOLDOWN_ASING_DETIK:
                        state["last_notif_asing"] = now
                        kirim_asing = True
                        non_user_streak = 0
                        df_stranger_streak = 0
                        # ── MODIFIKASI: Langsung matikan sistem saat wajah asing terdeteksi ──
                        # State sistem_aktif=False akan dikembalikan ke ESP32 pada polling
                        # /send_data berikutnya sebagai "aktif: false" (notifikasi offline ke ESP)
                        if state["sistem_aktif"]:
                            state["sistem_aktif"] = False
                            state["cmd_lampu"] = 0
                            state["cmd_kipas"] = 0
                            state["notif_panas_terkirim"] = False
                            kirim_offline = True  # Tandai juga sebagai offline agar log tercatat

                if sedang_aktif:
                    elapsed = now - state["last_seen_user"]
                    sisa_timeout = max(0, int(TIMEOUT_NULL_DETIK - elapsed))
                    if elapsed >= TIMEOUT_NULL_DETIK:
                        state["sistem_aktif"] = False
                        state["cmd_lampu"] = 0
                        state["cmd_kipas"] = 0
                        state["notif_panas_terkirim"] = False
                        if MATIKAN_KAMERA_SAAT_TIMEOUT:
                            state["kamera_aktif"] = False
                        kirim_offline = True

            status_sekarang = state["sistem_aktif"]

        # Kirim notifikasi & log di luar lock
        if kirim_online:
            print("[SISTEM] User & wajah terverifikasi -> Sistem ONLINE!", flush=True)
            kirim_telegram_async(
                chat_id,
                "✅ *Wajah User Terverifikasi!* Sistem Meja Pintar sekarang *ONLINE* dan layar OLED aktif."
            )

        if kirim_asing:
            print("[PERINGATAN] Orang Asing Dideteksi! -> Sistem langsung OFFLINE (ESP diberi aktif=false).", flush=True)
            kirim_telegram_async(
                chat_id,
                "🚨 *Peringatan! Wajah Asing Terdeteksi!*\n"
                "Wajah tidak dikenal ditemukan di depan meja pintar.\n"
                "⚠️ Sistem otomatis *OFFLINE* — relay lampu & kipas dimatikan.\n"
                "ESP32 akan menerima status `aktif: false` pada polling berikutnya.\n"
                "Ketik `aktifkan meja pintar` untuk mengaktifkan kembali setelah verifikasi ulang."
            )

        if kirim_offline:
            # Pesan offline akibat timeout (bukan karena wajah asing — itu sudah ditangani di kirim_asing)
            if not kirim_asing:
                print(f"[SISTEM] Tidak ada user selama {TIMEOUT_NULL_DETIK} detik -> Sistem OFFLINE.", flush=True)
                pesan_off = (
                    f"⏳ *Tidak ada user terdeteksi selama {TIMEOUT_NULL_DETIK // 60} menit.*\n"
                    "Sistem Meja Pintar kembali *OFFLINE* dan relay dimatikan."
                )
                if not MATIKAN_KAMERA_SAAT_TIMEOUT:
                    pesan_off += " (Kamera tetap standby; ketik `matikan meja` untuk menutup kamera)."
                kirim_telegram_async(chat_id, pesan_off)

        # Tampilkan status di jendela OpenCV
        if status_sekarang:
            if sisa_timeout is not None:
                teks_status = f"STATUS: ONLINE (User tdk terlihat, offline dlm {sisa_timeout}s)"
                warna_status = (0, 200, 255)
            else:
                teks_status = "STATUS: ONLINE (User Aktif)"
                warna_status = (0, 255, 0)
        else:
            teks_status = "STATUS: OFFLINE (Menunggu Verifikasi User + Wajah)"
            warna_status = (0, 0, 255)

        cv2.putText(frame, teks_status, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, warna_status, 2)
        if pakai_deepface:
            cv2.putText(
                frame, f"DeepFace ({DEEPFACE_MODEL}): {df_status}", (12, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2
            )
        cv2.imshow("Server Meja Pintar - YOLO + DeepFace (Tekan 'q' untuk tutup kamera)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[KAMERA] Tombol 'q' ditekan -> kamera dan sistem dimatikan.", flush=True)
            with state_lock:
                state["kamera_aktif"] = False
                state["sistem_aktif"] = False
                state["cmd_lampu"] = 0
                state["cmd_kipas"] = 0
                state["notif_panas_terkirim"] = False
                chat_id_q = state["chat_id"]
            kirim_telegram_async(chat_id_q, "💤 *Kamera ditutup dari laptop.* Sistem kembali OFFLINE.")


if __name__ == '__main__':
    print(f"[INFO] Memuat model YOLOv8 dari: {MODEL_YOLO}", flush=True)
    if not os.path.exists(MODEL_YOLO):
        print(f"[ERROR] File model tidak ditemukan di: {MODEL_YOLO}", flush=True)
        sys.exit(1)

    model_yolo = YOLO(MODEL_YOLO)
    print(f"[INFO] Model YOLOv8 berhasil dimuat! Kelas model: {model_yolo.names}", flush=True)

    ref_embedding = muat_referensi_deepface()
    if ref_embedding is not None:
        t_df = threading.Thread(target=deepface_worker, args=(ref_embedding,), daemon=True)
        t_df.start()

    t_bot = threading.Thread(target=run_telegram, daemon=True)
    t_bot.start()

    t_flask = threading.Thread(target=run_flask, daemon=True)
    t_flask.start()

    try:
        run_yolo_controller(model_yolo, ref_embedding)
    except KeyboardInterrupt:
        print("\n[INFO] Server dihentikan oleh pengguna.", flush=True)
        cv2.destroyAllWindows()
