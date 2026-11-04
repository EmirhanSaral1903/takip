

import time
from datetime import datetime, timezone, timedelta

import cv2
import numpy as np
import torch
# Try multiple import locations for YOLO to be resilient across ultralytics versions
try:
    from ultralytics import YOLO  # type: ignore
except Exception:
    try:
        from ultralytics.yolo.engine import YOLO
    except Exception:
        # Provide a clear error if the YOLO class cannot be imported
        raise ImportError(
            "Could not import YOLO from the ultralytics package. "
            "Ensure 'ultralytics' is installed (pip install ultralytics) and available in PYTHONPATH."
        )

# ----------------------------- Ayarlar --------------------------------------
CAM_INDEX = 0
CAM_W, CAM_H = 1280, 720

MODEL_PATH = "yolov8s.pt"      # hiz gerekiyorsa "yolov8n.pt"
IMG_SIZE = 640
CONF_THRES = 0.35              # yanlis pozitifleri azaltmak icin 0.30 -> 0.35
IOU_THRES = 0.5
MAX_DET = 20
MIN_BOX_AREA = 1200            # px^2; bundan kucuk kutular yok sayilir
TRACKER_CFG = "bytetrack.yaml"

# Her N karede bir inference. 1 = her kare (en dogru takip).
# CPU'da FPS dusukse 2 yap: hiz ~2x artar, kutular ara karelerde sabit kalir.
FRAME_SKIP = 1

# Sadece belirli siniflar icin ornek:
# ALLOWED_CLASSES = {"person", "cell phone", "cup", "bottle", "laptop"}
ALLOWED_CLASSES = None

START_FULLSCREEN = True
SEEKER_SIZE = 200

# ----------------------------- Renkler (BGR) --------------------------------
C_TARGET = (255, 220, 0)       # cyan   - normal hedef
C_SELECT = (0, 230, 255)       # sari   - secili hedef
C_LOCK   = (60, 60, 255)       # kirmizi- kilitli hedef
C_TEXT   = (235, 235, 235)     # beyaz  - panel metni
C_TITLE  = (0, 230, 255)       # sari   - panel basligi
C_GRID   = (60, 90, 60)        # soluk  - grid
C_PANEL  = (20, 20, 20)        # panel arkaplani
FONT = cv2.FONT_HERSHEY_SIMPLEX
FS = 0.45                      # font olcegi

# ----------------------------- Saat dilimleri --------------------------------
try:
    from zoneinfo import ZoneInfo
    TZ_US = ZoneInfo("America/New_York")
    TZ_TR = ZoneInfo("Europe/Istanbul")
except Exception:
    TZ_US = timezone(timedelta(hours=-4))  # EDT sabit ofset (DST izlenmez)
    TZ_TR = timezone(timedelta(hours=3))   # Turkiye kalici UTC+3

# ----------------------------- Durum ----------------------------------------
state = {"selected_id": None, "locked": False, "targets": []}

# Ham ByteTrack ID -> ekranda gosterilen sirali ID
id_map = {}


def display_id_for(raw_id, active_raw_ids):
    """Ham ID'ye en kucuk bos sirali numarayi ata; kaybolanlari temizle."""
    for r in list(id_map):
        if r not in active_raw_ids:
            del id_map[r]
    if raw_id not in id_map:
        used = set(id_map.values())
        n = 1
        while n in used:
            n += 1
        id_map[raw_id] = n
    return id_map[raw_id]


def on_mouse(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    for t in state["targets"]:
        x1, y1, x2, y2 = t["box"]
        if x1 <= x <= x2 and y1 <= y <= y2:
            state["selected_id"] = t["id"]
            state["locked"] = False
            break


def draw_grid(frame):
    h, w = frame.shape[:2]
    step = max(60, w // 16)
    for x in range(0, w, step):
        cv2.line(frame, (x, 0), (x, h), C_GRID, 1, cv2.LINE_AA)
    for y in range(0, h, step):
        cv2.line(frame, (0, y), (w, y), C_GRID, 1, cv2.LINE_AA)
    cx, cy = w // 2, h // 2
    cv2.line(frame, (cx - 16, cy), (cx + 16, cy), C_TEXT, 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - 16), (cx, cy + 16), C_TEXT, 1, cv2.LINE_AA)


def draw_corner_box(frame, box, color, thickness=2, corner=16):
    x1, y1, x2, y2 = box
    for (px, py, dx, dy) in [
        (x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)
    ]:
        cv2.line(frame, (px, py), (px + dx * corner, py), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (px, py), (px, py + dy * corner), color, thickness, cv2.LINE_AA)


def draw_label(frame, text, x, y, color):
    """Koyu arkaplanli okunabilir etiket."""
    (tw, th), _ = cv2.getTextSize(text, FONT, FS, 1)
    y = max(th + 4, y)
    cv2.rectangle(frame, (x, y - th - 4), (x + tw + 6, y + 3), C_PANEL, -1)
    cv2.putText(frame, text, (x + 3, y - 1), FONT, FS, color, 1, cv2.LINE_AA)


def panel(frame, x, y, lines, title=None):
    pad, lh = 8, 19
    all_lines = ([title] if title else []) + lines
    w = max(cv2.getTextSize(l, FONT, FS, 1)[0][0] for l in all_lines) + 2 * pad
    h = len(all_lines) * lh + 2 * pad
    sub = frame[y:y + h, x:x + w]
    if sub.size:
        overlay = np.zeros_like(sub)
        overlay[:] = C_PANEL
        frame[y:y + h, x:x + w] = cv2.addWeighted(sub, 0.25, overlay, 0.75, 0)
    cy = y + pad + 12
    if title:
        cv2.putText(frame, title, (x + pad, cy), FONT, FS, C_TITLE, 1, cv2.LINE_AA)
        cy += lh
    for l in lines:
        cv2.putText(frame, l, (x + pad, cy), FONT, FS, C_TEXT, 1, cv2.LINE_AA)
        cy += lh
    return w, h


def main():
    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    model = YOLO(MODEL_PATH)
    model.fuse()  # conv+bn birlestirme: kucuk ama bedava hiz kazanci

    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    if not cap.isOpened():
        raise SystemExit(f"Kamera acilamadi (index={CAM_INDEX})")

    win = "UAV TRACKER"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    fullscreen = START_FULLSCREEN
    if fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback(win, on_mouse)

    prev_t = time.time()
    fps = 0.0
    frame_no = 0
    last_targets = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        clean = frame.copy()
        frame_no += 1

        # ---------------- Tespit + takip ----------------
        if frame_no % FRAME_SKIP == 0:
            results = model.track(
                frame, persist=True, conf=CONF_THRES, iou=IOU_THRES,
                imgsz=IMG_SIZE, device=device, half=use_cuda,
                max_det=MAX_DET, tracker=TRACKER_CFG, verbose=False
            )[0]

            targets = []
            raw_ids = []
            if results.boxes is not None and results.boxes.id is not None:
                ids = results.boxes.id.int().tolist()
                boxes = results.boxes.xyxy.int().tolist()
                confs = results.boxes.conf.tolist()
                clss = results.boxes.cls.int().tolist()
                # once aktif ham ID listesi (id_map temizligi icin)
                for i, b, c, k in zip(ids, boxes, confs, clss):
                    name = model.names[k]
                    if ALLOWED_CLASSES and name not in ALLOWED_CLASSES:
                        continue
                    if (b[2] - b[0]) * (b[3] - b[1]) < MIN_BOX_AREA:
                        continue
                    raw_ids.append(i)
                    targets.append({"raw": i, "box": b, "conf": c, "cls": name})
                for t in targets:
                    t["id"] = display_id_for(t["raw"], raw_ids)
            last_targets = targets
        else:
            targets = last_targets  # ara karede son sonuclar

        state["targets"] = targets
        ids_now = [t["id"] for t in targets]

        if state["selected_id"] not in ids_now and not state["locked"]:
            state["selected_id"] = ids_now[0] if ids_now else None

        # ---------------- Cizim ----------------
        draw_grid(frame)
        sel = next((t for t in targets if t["id"] == state["selected_id"]), None)

        for t in targets:
            x1, y1, x2, y2 = t["box"]
            is_sel = sel is not None and t["id"] == sel["id"]
            if is_sel and state["locked"]:
                color = C_LOCK
            elif is_sel:
                color = C_SELECT
            else:
                color = C_TARGET
            draw_corner_box(frame, t["box"], color, 2)
            draw_label(frame, f"{t['cls'].upper()} {t['id']}", x1, y1 - 6, color)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.drawMarker(frame, (cx, cy), color, cv2.MARKER_CROSS, 14, 1)

        # ---------------- Paneller ----------------
        now_utc = datetime.now(timezone.utc)
        t_us = now_utc.astimezone(TZ_US).strftime("%H:%M:%S")
        t_tr = now_utc.astimezone(TZ_TR).strftime("%H:%M:%S")

        panel(frame, 10, 10, [
            f"Targets : {len(targets)}",
            f"Mode    : {'TRACKING' if state['locked'] else 'SCAN'}",
        ], title="TARGET SELECTOR")

        panel(frame, w - 175, 10, [
            f"US  : {t_us}",
            f"TR  : {t_tr}",
            f"FPS : {fps:4.1f}",
        ])

        if sel:
            x1, y1, x2, y2 = sel["box"]
            panel(frame, 10, 95, [
                f"ID     : {sel['id']}",
                f"Class  : {sel['cls']}",
                f"Conf   : {sel['conf'] * 100:3.0f}%",
                f"Size   : {x2 - x1}x{y2 - y1}px",
                f"Pos XY : {(x1 + x2) // 2},{(y1 + y2) // 2}",
            ], title="TARGET TRACKING")

            pad_px = 24
            cx1, cy1 = max(0, x1 - pad_px), max(0, y1 - pad_px)
            cx2, cy2 = min(w, x2 + pad_px), min(h, y2 + pad_px)
            crop = clean[cy1:cy2, cx1:cx2]
            if crop.size:
                seeker = cv2.resize(crop, (SEEKER_SIZE, SEEKER_SIZE))
                sx, sy = w - SEEKER_SIZE - 12, h - SEEKER_SIZE - 42
                frame[sy:sy + SEEKER_SIZE, sx:sx + SEEKER_SIZE] = seeker
                border = C_LOCK if state["locked"] else C_SELECT
                cv2.rectangle(frame, (sx, sy),
                              (sx + SEEKER_SIZE, sy + SEEKER_SIZE), border, 2)
                scx, scy = sx + SEEKER_SIZE // 2, sy + SEEKER_SIZE // 2
                cv2.line(frame, (scx - 12, scy), (scx + 12, scy), border, 1)
                cv2.line(frame, (scx, scy - 12), (scx, scy + 12), border, 1)
                draw_label(frame, "SEEKER VIEW", sx, sy - 6, C_TITLE)

        # ---------------- Durum cubugu ----------------
        locked = state["locked"]
        status = "STATUS: LOCKED" if locked else "STATUS: SEARCHING"
        cv2.rectangle(frame, (0, h - 28), (w, h), C_PANEL, -1)
        cv2.putText(frame, status, (10, h - 9), FONT, FS,
                    C_LOCK if locked else C_SELECT, 1, cv2.LINE_AA)
        cv2.putText(frame,
                    "[TAB] Next   [L] Lock   [F] Fullscreen   [Q] Quit",
                    (w // 2 - 170, h - 9), FONT, FS, C_TEXT, 1, cv2.LINE_AA)

        # ---------------- FPS ----------------
        t_now = time.time()
        dt = t_now - prev_t
        prev_t = t_now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == 9 and ids_now:  # TAB
            if state["selected_id"] in ids_now:
                nxt = (ids_now.index(state["selected_id"]) + 1) % len(ids_now)
            else:
                nxt = 0
            state["selected_id"] = ids_now[nxt]
            state["locked"] = False
        elif key == ord("l") and state["selected_id"] is not None:
            state["locked"] = not state["locked"]
        elif key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(
                win, cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
            )

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()