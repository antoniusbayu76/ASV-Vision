import cv2
import torch
import numpy as np
import sys, os
import serial
import time

# =========================
# PATH YOLOv5
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLOV5_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "yolov5"))
sys.path.insert(0, YOLOV5_PATH)

from models.common import DetectMultiBackend
from utils.general import non_max_suppression, scale_boxes
from utils.augmentations import letterbox
from utils.torch_utils import select_device

# =========================
# KONFIGURASI
# =========================
WEIGHTS = "../model/best_model.pt"
CAMERA_ID = 0        # 0 = webcam default

IMG_SIZE = 640
CONF_THRES = 0.45
IOU_THRES = 0.45

# ==== CLASS ID (SESUAI data.yaml) ====
GREEN_ID = 0
RED_ID   = 1

# =========================
# SERIAL ARDUINO
# =========================
USE_ARDUINO = True
SERIAL_PORT = "COM3"
BAUDRATE = 9600
SERIAL_DELAY = 0.05

# =========================
# PARAMETER MANUVER
# =========================
areaLurus = 20
areaBelokTipis = 40
areaBelokBesar = 40

# =========================
# LOAD MODEL
# =========================
device = select_device("cpu")
model = DetectMultiBackend(WEIGHTS, device=device)
model.eval()

# =========================
# VIDEO INPUT (KAMERA)
# =========================
cap = cv2.VideoCapture(CAMERA_ID)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # kurangi latency

if not cap.isOpened():
    print("❌ Kamera tidak bisa dibuka")
    sys.exit(1)

# =========================
# SERIAL INIT
# =========================
ser = None
last_cmd = None

if USE_ARDUINO:
    try:
        ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=0)
        time.sleep(2)
        print("✅ Arduino terhubung")
    except Exception as e:
        print("⚠️ Arduino tidak terhubung:", e)
        ser = None

# =========================
# ZONA MANUVER
# =========================
batasLurus = {"+": areaLurus, "-": -areaLurus}
batasBelokTipis = {
    "+kanan": areaLurus + areaBelokTipis,
    "-kiri": -(areaLurus + areaBelokTipis)
}
batasBelokBesar = {
    "+kanan": areaLurus + areaBelokTipis + areaBelokBesar,
    "-kiri": -(areaLurus + areaBelokTipis + areaBelokBesar)
}

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    frametengah = w // 2

    # ===== ROI SETENGAH BAWAH =====
    roi_y_start = h // 2
    roi = frame[roi_y_start:h, 0:w]

    # reset posisi
    cxM = cyM = None
    cxH = cyH = None

    # ===== PREPROCESS =====
    img = letterbox(roi, IMG_SIZE, stride=32, auto=True)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)

    img = torch.from_numpy(img).to(device)
    img = img.float() / 255.0
    img = img.unsqueeze(0)

    # ===== INFERENCE =====
    pred = model(img)
    pred = non_max_suppression(pred, CONF_THRES, IOU_THRES)[0]

    # ===== DETEKSI =====
    if pred is not None and len(pred):
        pred[:, :4] = scale_boxes(
            img.shape[2:], pred[:, :4], roi.shape
        ).round()

        # offset ke frame asli
        pred[:, [1, 3]] += roi_y_start

        for *xyxy, conf, cls in pred:
            x1, y1, x2, y2 = map(int, xyxy)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            if int(cls) == RED_ID:
                cxM, cyM = cx, cy
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 2)
                cv2.putText(frame, f"MERAH {conf:.2f}",
                            (x1, max(0, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

            elif int(cls) == GREEN_ID:
                cxH, cyH = cx, cy
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(frame, f"HIJAU {conf:.2f}",
                            (x1, max(0, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    # ===== LOGIKA MANUVER =====
    if cxM is not None or cxH is not None:
        if cxM is None:
            cxM, cyM = w + 5, h // 2
        if cxH is None:
            cxH, cyH = -5, h // 2

        cv2.line(frame, (cxM, cyM), (cxH, cyH), (255,255,255), 2)

        cxDOT = (cxM + cxH) // 2
        cyDOT = (cyM + cyH) // 2
        cv2.circle(frame, (cxDOT, cyDOT), 8, (255,0,0), -1)

        cv2.line(frame, (frametengah, 0), (frametengah, h), (0,255,255), 2)

        cx_offset = cxDOT - frametengah
        cmd = None

        if batasLurus['-'] < cx_offset < batasLurus['+']:
            cmd = 'a'
        elif cx_offset < batasBelokBesar['-kiri']:
            cmd = 'f'
        elif cx_offset > batasBelokBesar['+kanan']:
            cmd = 'g'
        elif cx_offset < batasBelokTipis['-kiri']:
            cmd = 'b'
        elif cx_offset > batasBelokTipis['+kanan']:
            cmd = 'c'

        if USE_ARDUINO and ser is not None:
            if cmd and cmd != last_cmd:
                ser.write(cmd.encode())
                last_cmd = cmd
                time.sleep(SERIAL_DELAY)

        if cmd:
            cv2.putText(frame, f"CMD: {cmd}", (20,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

    # ===== DISPLAY =====
    cv2.imshow("YOLO Maneuver - Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# CLEANUP
# =========================
cap.release()
if ser:
    ser.close()
cv2.destroyAllWindows()
