import argparse
import csv
import math
import os
import sys
import threading
import time
from collections import deque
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
CAM_HFOV_DEG = 60.0            # yatay gorus acisi; aci hesabi icin (kameraya gore ayarla)

MODEL_PATH = "yolov8s.pt"      # hiz gerekiyorsa "yolov8n.pt" (CLI: --model)
IMG_SIZE = 640                 # hiz gerekiyorsa 480 (CLI: --imgsz)
CONF_THRES = 0.35              # yanlis pozitifleri azaltmak icin 0.30 -> 0.35
IOU_THRES = 0.5
MAX_DET = 20
MIN_BOX_AREA = 1200            # px^2; bundan kucuk kutular yok sayilir
TRACKER_CFG = "bytetrack.yaml"

# Kilitli hedef kaybolunca bu kadar kare beklenir; hedef geri gelmezse secim birakilir.
LOST_GRACE_FRAMES = 30

TRAIL_LEN = 40                 # iz cizgisi icin tutulan nokta sayisi
SPEED_WINDOW_S = 0.5           # hiz hesabinda geriye bakilan sure (sn)
ZOOM_FACTOR = 2.0              # Z tusu ile dijital yakinlastirma
RECORD_DIR = "kayitlar"        # R tusu ile kaydedilen video + CSV klasoru

# C tusu ile donulen sinif filtreleri (ad, siniflar; None = hepsi)
CLASS_PRESETS = [
    ("ALL", None),
    ("PERSON", {"person"}),
    ("VEHICLE", {"car", "truck", "bus", "motorcycle", "bicycle"}),
    ("AIR", {"airplane", "bird", "kite"}),
]

START_FULLSCREEN = True
SEEKER_SIZE = 200              # 1280x720 icin taban boyut; yuksek cozunurlukte olceklenir

# ----------------------------- Renkler (BGR) --------------------------------
C_TARGET = (255, 220, 0)       # cyan   - normal hedef
C_SELECT = (0, 230, 255)       # sari   - secili hedef
C_LOCK   = (60, 60, 255)       # kirmizi- kilitli hedef
C_TEXT   = (235, 235, 235)     # beyaz  - panel metni
C_TITLE  = (0, 230, 255)       # sari   - panel basligi
C_GRID   = (60, 90, 60)        # soluk  - grid
C_PANEL  = (20, 20, 20)        # panel arkaplani
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Font ve panel olcegi karede yuksekliğe gore ayarlanir (720p = 1.0, 1080p = 1.5)
BASE_FS = 0.45
ui = {"scale": 1.0, "fs": BASE_FS, "lh": 19, "pad": 8, "off": 12, "bar": 28, "seeker": SEEKER_SIZE}


def set_ui_scale(frame_h):
    s = min(max(frame_h / 720.0, 1.0), 2.0)
    ui["scale"] = s
    ui["fs"] = BASE_FS * s
    ui["lh"] = int(round(19 * s))
    ui["pad"] = int(round(8 * s))
    ui["off"] = int(round(12 * s))
    ui["bar"] = int(round(28 * s))
    ui["seeker"] = int(round(SEEKER_SIZE * s))


# ----------------------------- Saat dilimleri --------------------------------
try:
    from zoneinfo import ZoneInfo
    TZ_US = ZoneInfo("America/New_York")
    TZ_TR = ZoneInfo("Europe/Istanbul")
except Exception:
    TZ_US = timezone(timedelta(hours=-4))  # EDT sabit ofset (DST izlenmez)
    TZ_TR = timezone(timedelta(hours=3))   # Turkiye kalici UTC+3

# ----------------------------- Durum ----------------------------------------
# Secim ham ByteTrack ID'si ile tutulur; ekrandaki sirali numara sadece gosterimdir.
state = {
    "selected_raw": None,
    "locked": False,
    "lost_frames": 0,
    "targets": [],        # kamera koordinatlarinda
    "zoom": False,
    "class_idx": 0,
    "view": (0, 0, 1, 1),  # zoom alani (x0, y0, vw, vh) kamera koordinatlarinda
    "disp_size": (0, 0),   # ekranda gosterilen karenin boyutu
}

# Ham ByteTrack ID -> ekranda gosterilen sirali ID
id_map = {}
# Ham ByteTrack ID -> (zaman, cx, cy) gecmisi (iz ve hiz icin)
history = {}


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


def update_selection(targets):
    """Secimi ham ID uzerinden surdur. Kilitli hedef kisa sure kaybolursa bekler."""
    raws = {t["raw"] for t in targets}
    sel_raw = state["selected_raw"]
    if sel_raw is not None and sel_raw in raws:
        state["lost_frames"] = 0
        return
    if state["locked"] and sel_raw is not None:
        state["lost_frames"] += 1
        if state["lost_frames"] <= LOST_GRACE_FRAMES:
            return
    # Kilit yok ya da bekleme suresi doldu: ilk hedefi sec
    state["locked"] = False
    state["lost_frames"] = 0
    state["selected_raw"] = targets[0]["raw"] if targets else None


def update_motion(targets, now):
    """Her hedefin merkezini hesapla ve gecmise ekle; kaybolanlarin gecmisini sil."""
    active = {t["raw"] for t in targets}
    for r in list(history):
        if r not in active:
            del history[r]
    for t in targets:
        x1, y1, x2, y2 = t["box"]
        c = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        t["center"] = c
        history.setdefault(t["raw"], deque(maxlen=TRAIL_LEN)).append((now, c[0], c[1]))


def velocity(raw, now):
    """Son SPEED_WINDOW_S saniyedeki ortalama hiz (px/s). Yetersiz veride None."""
    dq = history.get(raw)
    if not dq or len(dq) < 2:
        return None
    t1, x1, y1 = dq[-1]
    t0, x0, y0 = dq[0]
    for (t, x, y) in dq:
        if t1 - t <= SPEED_WINDOW_S:
            t0, x0, y0 = t, x, y
            break
    dt = t1 - t0
    if dt <= 0:
        return None
    return (x1 - x0) / dt, (y1 - y0) / dt


def focal_px(w):
    """Yatay gorus acisindan piksel cinsinden odak uzakligi."""
    return (w / 2.0) / math.tan(math.radians(CAM_HFOV_DEG) / 2.0)


def target_metrics(t, w, h, now):
    cx, cy = t["center"]
    dx, dy = cx - w / 2.0, cy - h / 2.0
    f = focal_px(w)
    m = {
        "dx": dx, "dy": dy,
        "az": math.degrees(math.atan(dx / f)),
        "el": math.degrees(math.atan(dy / f)),
        "speed": None, "heading": None,
    }
    v = velocity(t["raw"], now)
    if v is not None:
        m["speed"] = math.hypot(v[0], v[1])
        m["heading"] = math.degrees(math.atan2(v[1], v[0]))
    return m


# ----------------------------- Koordinat donusumleri ---------------------------
def cam_point(x, y):
    """Kamera koordinatini ekran koordinatina cevirir (zoom dahil)."""
    x0, y0, vw, vh = state["view"]
    W, H = state["disp_size"]
    return int((x - x0) * W / vw), int((y - y0) * H / vh)


def cam_box(b):
    x1, y1 = cam_point(b[0], b[1])
    x2, y2 = cam_point(b[2], b[3])
    return x1, y1, x2, y2


def compute_view(w, h, sel):
    """Zoom kapaliysa tum kare; aciksa secili hedefin (yoksa merkezin) etrafinda kirp."""
    if not state["zoom"]:
        return (0, 0, w, h)
    cx, cy = sel["center"] if sel is not None else (w / 2.0, h / 2.0)
    vw, vh = int(w / ZOOM_FACTOR), int(h / ZOOM_FACTOR)
    x0 = int(min(max(cx - vw / 2.0, 0), w - vw))
    y0 = int(min(max(cy - vh / 2.0, 0), h - vh))
    return (x0, y0, vw, vh)


def on_mouse(event, x, y, flags, param):
    # Windows'ta OpenCV, normal/tam ekran pencerelerde fare koordinatlarini
    # goruntu uzayina cevirir (highgui window_w32.cpp). Gelen (x, y) ekran karesinin
    # pikselidir; zoom acikken bunu kamera koordinatina geri cevirmek gerekir.
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    x0, y0, vw, vh = state["view"]
    W, H = state["disp_size"]
    if W == 0 or H == 0:
        return
    cx = x0 + x * vw / W
    cy = y0 + y * vh / H
    for t in state["targets"]:
        x1, y1, x2, y2 = t["box"]
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            state["selected_raw"] = t["raw"]
            state["locked"] = False
            state["lost_frames"] = 0
            break


# ----------------------------- Cizim -----------------------------------------
def text_size(text):
    return cv2.getTextSize(text, FONT, ui["fs"], 1)[0]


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
    tw, th = text_size(text)
    y = max(th + 4, y)
    cv2.rectangle(frame, (x, y - th - 4), (x + tw + 6, y + 3), C_PANEL, -1)
    cv2.putText(frame, text, (x + 3, y - 1), FONT, ui["fs"], color, 1, cv2.LINE_AA)


def panel(frame, x, y, lines, title=None, right=False):
    pad, lh, off = ui["pad"], ui["lh"], ui["off"]
    all_lines = ([title] if title else []) + lines
    w = max(text_size(l)[0] for l in all_lines) + 2 * pad
    h = len(all_lines) * lh + 2 * pad
    if right:
        x = frame.shape[1] - w - 10
    sub = frame[y:y + h, x:x + w]
    if sub.size:
        overlay = np.zeros_like(sub)
        overlay[:] = C_PANEL
        frame[y:y + h, x:x + w] = cv2.addWeighted(sub, 0.25, overlay, 0.75, 0)
    cy = y + pad + off
    if title:
        cv2.putText(frame, title, (x + pad, cy), FONT, ui["fs"], C_TITLE, 1, cv2.LINE_AA)
        cy += lh
    for l in lines:
        cv2.putText(frame, l, (x + pad, cy), FONT, ui["fs"], C_TEXT, 1, cv2.LINE_AA)
        cy += lh
    return w, h


def letterbox(img, size):
    """Goruntuyu oranini bozmadan size x size tuvale sigdirir (kenarlara siyah bosluk)."""
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


# ----------------------------- Kamera ----------------------------------------
def camera_backend():
    # Her isletim sistemi icin uygun backend; sabit DSHOW Windows disinda kamerayi acmaz.
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW
    if sys.platform.startswith("linux"):
        return cv2.CAP_V4L2
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def open_source(args):
    if args.source:
        cap = cv2.VideoCapture(args.source)
        if not cap.isOpened():
            raise SystemExit(f"Video acilamadi: {args.source}")
        return cap
    cap = cv2.VideoCapture(args.cam, camera_backend())
    if not cap.isOpened():
        raise SystemExit(f"Kamera acilamadi (index={args.cam})")
    # MJPG: cogu USB kamerada 1280x720 icin ham formattan cok daha hizli
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    return cap


class LatestFrameReader:
    """Kamerayi ayri thread'de okur ve yalnizca en son kareyi tutar (gecikmeyi onler)."""

    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.frame = None
        self.is_new = False
        self.stop_flag = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop_flag:
            ok, f = self.cap.read()
            if not ok:
                break
            with self.lock:
                self.frame = f
                self.is_new = True

    def read(self):
        """Yeni kare varsa dondur, yoksa None."""
        with self.lock:
            if not self.is_new:
                return None
            self.is_new = False
            return self.frame

    def alive(self):
        return self.thread.is_alive() or self.is_new

    def stop(self):
        self.stop_flag = True
        self.thread.join(timeout=1.0)


# ----------------------------- Kayit -----------------------------------------
class Recorder:
    """Ekrandaki goruntuyu MP4'e, hedef verilerini CSV'ye yazar."""

    def __init__(self, size, fps):
        os.makedirs(RECORD_DIR, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.video_path = os.path.join(RECORD_DIR, f"takip_{stamp}.mp4")
        self.csv_path = os.path.join(RECORD_DIR, f"takip_{stamp}.csv")
        self.writer = cv2.VideoWriter(
            self.video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self.writer.isOpened():
            raise RuntimeError(f"Video yazici acilamadi: {self.video_path}")
        self.csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow([
            "timestamp_utc", "frame", "raw_id", "display_id", "class", "conf",
            "x1", "y1", "x2", "y2", "cx", "cy", "dx_px", "dy_px",
            "speed_px_s", "heading_deg",
        ])
        self.frame_idx = 0

    def write(self, disp, targets, now, w, h):
        self.frame_idx += 1
        self.writer.write(disp)
        ts = datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="milliseconds")
        for t in targets:
            m = target_metrics(t, w, h, now)
            x1, y1, x2, y2 = t["box"]
            cx, cy = t["center"]
            self.csv.writerow([
                ts, self.frame_idx, t["raw"], t["id"], t["cls"], round(t["conf"], 3),
                x1, y1, x2, y2, round(cx, 1), round(cy, 1),
                round(m["dx"], 1), round(m["dy"], 1),
                "" if m["speed"] is None else round(m["speed"], 1),
                "" if m["heading"] is None else round(m["heading"], 1),
            ])

    def stop(self):
        self.writer.release()
        self.csv_file.close()


# ----------------------------- Ana dongu -------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="UAV tracker (YOLO + ByteTrack)")
    p.add_argument("--model", default=MODEL_PATH, help="YOLO model (orn. yolov8n.pt)")
    p.add_argument("--imgsz", type=int, default=IMG_SIZE, help="cikarim boyutu (orn. 480 daha hizli)")
    p.add_argument("--conf", type=float, default=CONF_THRES, help="minimum guven esigi")
    p.add_argument("--cam", type=int, default=CAM_INDEX, help="kamera indeksi")
    p.add_argument("--source", default=None, help="kamera yerine video dosyasi")
    p.add_argument("--windowed", action="store_true", help="tam ekran yerine pencere")
    return p.parse_args()


def main():
    args = parse_args()
    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    model = YOLO(args.model)
    model.fuse()  # conv+bn birlestirme: kucuk ama bedava hiz kazanci

    cap = open_source(args)
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    reader = LatestFrameReader(cap)
    recorder = None
    try:
        win = "UAV TRACKER"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        fullscreen = START_FULLSCREEN and not args.windowed
        if fullscreen:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback(win, on_mouse)

        prev_t = time.time()
        fps = 0.0
        inf_ms = 0.0
        frame_no = 0

        while True:
            frame = reader.read()
            if frame is None:
                if not reader.alive():
                    break
                cv2.waitKey(1)
                continue
            frame_no += 1
            h, w = frame.shape[:2]
            set_ui_scale(h)
            clean = frame
            state["disp_size"] = (w, h)

            # ---------------- Tespit + takip (her karede) ----------------
            t_inf = time.time()
            results = model.track(
                frame, persist=True, conf=args.conf, iou=IOU_THRES,
                imgsz=args.imgsz, device=device, half=use_cuda,
                max_det=MAX_DET, tracker=TRACKER_CFG, verbose=False
            )[0]
            inf_ms = 0.9 * inf_ms + 0.1 * (time.time() - t_inf) * 1000.0
            now = time.time()

            allowed = CLASS_PRESETS[state["class_idx"]][1]
            targets = []
            if results.boxes is not None and results.boxes.id is not None:
                ids = results.boxes.id.int().tolist()
                boxes = results.boxes.xyxy.int().tolist()
                confs = results.boxes.conf.tolist()
                clss = results.boxes.cls.int().tolist()
                raw_ids = []
                for i, b, c, k in zip(ids, boxes, confs, clss):
                    name = model.names[k]
                    if allowed and name not in allowed:
                        continue
                    if (b[2] - b[0]) * (b[3] - b[1]) < MIN_BOX_AREA:
                        continue
                    raw_ids.append(i)
                    targets.append({"raw": i, "box": b, "conf": c, "cls": name})
                for t in targets:
                    t["id"] = display_id_for(t["raw"], raw_ids)
                # TAB sirasi kare kare degismesin diye ekran numarasina gore sirala
                targets.sort(key=lambda t: t["id"])
            else:
                id_map.clear()

            update_motion(targets, now)
            state["targets"] = targets
            update_selection(targets)
            sel = next((t for t in targets if t["raw"] == state["selected_raw"]), None)

            # ---------------- Zoom ve ekran karesi ----------------
            view = compute_view(w, h, sel)
            state["view"] = view
            x0, y0, vw, vh = view
            if (vw, vh) != (w, h):
                disp = cv2.resize(clean[y0:y0 + vh, x0:x0 + vw], (w, h),
                                  interpolation=cv2.INTER_LINEAR)
            else:
                disp = clean.copy()

            # ---------------- Cizim ----------------
            draw_grid(disp)

            if sel is not None and state["selected_raw"] in history:
                pts = [cam_point(x, y) for (_, x, y) in history[sel["raw"]]]
                if len(pts) > 1:
                    cv2.polylines(disp, [np.array(pts, dtype=np.int32)], False,
                                  C_SELECT, 1, cv2.LINE_AA)
                sx, sy = cam_point(*sel["center"])
                cv2.line(disp, (w // 2, h // 2), (sx, sy), C_SELECT, 1, cv2.LINE_AA)

            for t in targets:
                bx = cam_box(t["box"])
                is_sel = sel is not None and t["raw"] == sel["raw"]
                if is_sel and state["locked"]:
                    color = C_LOCK
                elif is_sel:
                    color = C_SELECT
                else:
                    color = C_TARGET
                draw_corner_box(disp, bx, color, 2)
                draw_label(disp, f"{t['cls'].upper()} {t['id']}", bx[0], bx[1] - 6, color)
                cx, cy = (bx[0] + bx[2]) // 2, (bx[1] + bx[3]) // 2
                cv2.drawMarker(disp, (cx, cy), color, cv2.MARKER_CROSS, 14, 1)

            # ---------------- Paneller ----------------
            now_utc = datetime.now(timezone.utc)
            t_us = now_utc.astimezone(TZ_US).strftime("%H:%M:%S")
            t_tr = now_utc.astimezone(TZ_TR).strftime("%H:%M:%S")

            _, sel_h = panel(disp, 10, 10, [
                f"Targets : {len(targets)}",
                f"Mode    : {'TRACKING' if state['locked'] else 'SCAN'}",
                f"Filter  : {CLASS_PRESETS[state['class_idx']][0]}",
                f"Zoom    : {'ON' if state['zoom'] else 'OFF'}",
                f"Rec     : {'REC' if recorder else 'OFF'}",
            ], title="TARGET SELECTOR")

            panel(disp, 0, 10, [
                f"US  : {t_us}",
                f"TR  : {t_tr}",
                f"FPS : {fps:4.1f}",
                f"INF : {inf_ms:4.0f} ms",
            ], right=True)

            if sel is not None:
                m = target_metrics(sel, w, h, now)
                x1, y1, x2, y2 = sel["box"]
                bw, bh = x2 - x1, y2 - y1
                cxs, cys = sel["center"]
                speed_s = "--" if m["speed"] is None else f"{m['speed']:.0f} px/s"
                heading_s = "--" if m["heading"] is None else f"{m['heading']:+.0f} deg"
                panel(disp, 10, 10 + sel_h + 8, [
                    f"ID     : {sel['id']}",
                    f"Class  : {sel['cls']}",
                    f"Conf   : {sel['conf'] * 100:3.0f}%",
                    f"Size   : {bw}x{bh} px",
                    f"Pos XY : {int(cxs)},{int(cys)}",
                    f"Offset : {m['dx']:+.0f},{m['dy']:+.0f} px",
                    f"Angle  : az {m['az']:+.1f}  el {m['el']:+.1f} deg",
                    f"Speed  : {speed_s}",
                    f"Heading: {heading_s}",
                    f"Lock   : {'YES' if state['locked'] else 'NO'}",
                ], title="TARGET TRACKING (kamera px)")

                # Seeker: hedefin etrafinda kare kirpma (oran bozulmaz), letterbox ile olceklenir
                pad_px = 24
                side = max(bw, bh) + 2 * pad_px
                sx0, sy0 = int(cxs - side / 2), int(cys - side / 2)
                crop = clean[max(0, sy0):min(h, sy0 + side), max(0, sx0):min(w, sx0 + side)]
                if crop.size:
                    s = ui["seeker"]
                    seeker = letterbox(crop, s)
                    px, py = w - s - 12, h - s - ui["bar"] - 14
                    disp[py:py + s, px:px + s] = seeker
                    border = C_LOCK if state["locked"] else C_SELECT
                    cv2.rectangle(disp, (px, py), (px + s, py + s), border, 2)
                    scx, scy = px + s // 2, py + s // 2
                    cv2.line(disp, (scx - 12, scy), (scx + 12, scy), border, 1)
                    cv2.line(disp, (scx, scy - 12), (scx, scy + 12), border, 1)
                    draw_label(disp, "SEEKER VIEW", px, py - 6, C_TITLE)

            # ---------------- Kayit ----------------
            if recorder is not None:
                recorder.write(disp, targets, now, w, h)

            # ---------------- Durum cubugu ----------------
            locked = state["locked"]
            if locked and sel is None:
                status, status_color = "STATUS: LOST", C_LOCK
            elif locked:
                status, status_color = "STATUS: LOCKED", C_LOCK
            else:
                status, status_color = "STATUS: SEARCHING", C_SELECT
            bar = ui["bar"]
            cv2.rectangle(disp, (0, h - bar), (w, h), C_PANEL, -1)
            cv2.putText(disp, status, (10, h - int(bar * 0.32)), FONT, ui["fs"],
                        status_color, 1, cv2.LINE_AA)
            keys = "[TAB] Next  [L] Lock  [Z] Zoom  [C] Filter  [R] Rec  [F] Full  [Q] Quit"
            kw, _ = text_size(keys)
            cv2.putText(disp, keys, ((w - kw) // 2, h - int(bar * 0.32)), FONT, ui["fs"],
                        C_TEXT, 1, cv2.LINE_AA)

            # ---------------- FPS ----------------
            t_now = time.time()
            dt = t_now - prev_t
            prev_t = t_now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            cv2.imshow(win, disp)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == 9 and targets:  # TAB
                raws = [t["raw"] for t in targets]
                if state["selected_raw"] in raws:
                    nxt = (raws.index(state["selected_raw"]) + 1) % len(raws)
                else:
                    nxt = 0
                state["selected_raw"] = raws[nxt]
                state["locked"] = False
                state["lost_frames"] = 0
            elif key in (ord("l"), ord("L")) and (sel is not None or state["locked"]):
                state["locked"] = not state["locked"]
            elif key in (ord("f"), ord("F")):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    win, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                )
            elif key in (ord("z"), ord("Z")):
                state["zoom"] = not state["zoom"]
            elif key in (ord("c"), ord("C")):
                state["class_idx"] = (state["class_idx"] + 1) % len(CLASS_PRESETS)
                state["locked"] = False
                state["lost_frames"] = 0
            elif key in (ord("r"), ord("R")):
                if recorder is None:
                    try:
                        recorder = Recorder((w, h), fps_src)
                        print(f"Kayit basladi: {recorder.video_path}")
                    except Exception as e:
                        print(f"Kayit baslatilamadi: {e}")
                        recorder = None
                else:
                    recorder.stop()
                    print(f"Kayit durduruldu: {recorder.video_path}")
                    recorder = None
    finally:
        if recorder is not None:
            recorder.stop()
        reader.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
