"""uav_tracker.py icin birim testleri. Kamera ve model gerektirmez.

Calistirma (proje kok klasorunden):
    python -m unittest discover -s tests -v
"""
import csv
import importlib.util
import math
import os
import tempfile
import time
import unittest
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("uav_tracker", ROOT / "uav_tracker.py")
ut = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ut)


def target(raw, id_, box=(0, 0, 10, 10), cls="person"):
    return {"raw": raw, "id": id_, "box": list(box), "cls": cls, "conf": 0.9}


class SelectionTests(unittest.TestCase):
    def setUp(self):
        ut.state.update(selected_raw=None, locked=False, lost_frames=0, targets=[],
                        zoom=False, class_idx=0, view=(0, 0, 1280, 720), disp_size=(1280, 720))
        ut.id_map.clear()
        ut.history.clear()

    def test_auto_select_first_target(self):
        ut.update_selection([target(5, 1), target(9, 2)])
        self.assertEqual(ut.state["selected_raw"], 5)

    def test_locked_target_keeps_raw_id(self):
        ut.state.update(selected_raw=9, locked=True)
        ut.update_selection([target(9, 1)])
        self.assertEqual(ut.state["selected_raw"], 9)
        self.assertTrue(ut.state["locked"])

    def test_lost_within_grace_stays_locked(self):
        ut.state.update(selected_raw=9, locked=True)
        for _ in range(ut.LOST_GRACE_FRAMES):
            ut.update_selection([target(5, 1)])
        self.assertTrue(ut.state["locked"])
        self.assertEqual(ut.state["selected_raw"], 9)

    def test_lost_after_grace_unlocks_and_picks_first(self):
        ut.state.update(selected_raw=9, locked=True)
        for _ in range(ut.LOST_GRACE_FRAMES + 1):
            ut.update_selection([target(5, 1)])
        self.assertFalse(ut.state["locked"])
        self.assertEqual(ut.state["selected_raw"], 5)

    def test_reacquired_within_grace(self):
        ut.state.update(selected_raw=9, locked=True)
        for _ in range(5):
            ut.update_selection([target(5, 1)])
        ut.update_selection([target(9, 2)])
        self.assertTrue(ut.state["locked"])
        self.assertEqual(ut.state["selected_raw"], 9)
        self.assertEqual(ut.state["lost_frames"], 0)

    def test_no_targets_after_grace_clears_selection(self):
        ut.state.update(selected_raw=9, locked=True)
        for _ in range(ut.LOST_GRACE_FRAMES + 1):
            ut.update_selection([])
        self.assertFalse(ut.state["locked"])
        self.assertIsNone(ut.state["selected_raw"])

    def test_mouse_click_selects_by_raw_id(self):
        ut.state["targets"] = [{"raw": 42, "id": 1, "box": [0, 0, 50, 50]}]
        ut.on_mouse(cv2.EVENT_LBUTTONDOWN, 10, 10, 0, None)
        self.assertEqual(ut.state["selected_raw"], 42)
        self.assertFalse(ut.state["locked"])

    def test_display_id_reuses_smallest_free_number(self):
        self.assertEqual(ut.display_id_for(7, [7]), 1)
        self.assertEqual(ut.display_id_for(3, [7, 3]), 2)
        self.assertEqual(ut.display_id_for(7, [7]), 1)


class ZoomAndLayoutTests(unittest.TestCase):
    def setUp(self):
        ut.state.update(zoom=False, view=(0, 0, 1280, 720), disp_size=(1280, 720))

    def test_zoom_off_returns_full_frame(self):
        self.assertEqual(ut.compute_view(1280, 720, None), (0, 0, 1280, 720))

    def test_zoom_centers_on_target_and_clamps(self):
        ut.state["zoom"] = True
        self.assertEqual(ut.compute_view(1280, 720, {"center": (100, 100)}), (0, 0, 640, 360))
        self.assertEqual(ut.compute_view(1280, 720, {"center": (1270, 700)}), (640, 360, 640, 360))

    def test_click_mapping_under_zoom(self):
        ut.state.update(zoom=True, view=(640, 360, 640, 360), disp_size=(1280, 720))
        self.assertEqual(ut.cam_point(640, 360), (0, 0))
        self.assertEqual(ut.cam_point(1280, 720), (1280, 720))

    def test_letterbox_keeps_aspect_with_bars(self):
        img = np.full((400, 100, 3), 255, np.uint8)
        out = ut.letterbox(img, 200)
        self.assertEqual(out.shape, (200, 200, 3))
        self.assertEqual(int(out[100, 0].sum()), 0)      # sol kenar siyah
        self.assertGreater(int(out[100, 100].sum()), 0)  # ortada icerik

    def test_ui_scale_follows_frame_height(self):
        ut.set_ui_scale(1080)
        self.assertAlmostEqual(ut.ui["scale"], 1.5)
        self.assertEqual(ut.ui["lh"], 28)
        ut.set_ui_scale(720)
        self.assertEqual(ut.ui["scale"], 1.0)


class MotionTests(unittest.TestCase):
    def setUp(self):
        ut.history.clear()

    def test_velocity_and_metrics(self):
        t0 = 1000.0
        dq = deque(maxlen=ut.TRAIL_LEN)
        for i in range(5):  # 100 px / 0.25 s = 400 px/s, saga
            dq.append((t0 + i * 0.25, 100 + i * 100.0, 50.0))
        ut.history[1] = dq
        vx, vy = ut.velocity(1, 0)
        self.assertAlmostEqual(vx, 400.0)
        self.assertAlmostEqual(vy, 0.0)
        m = ut.target_metrics({"raw": 1, "center": (740.0, 50.0)}, 1280, 720, 0)
        self.assertAlmostEqual(m["speed"], 400.0)
        self.assertAlmostEqual(m["heading"], 0.0)
        self.assertAlmostEqual(m["dx"], 100.0)
        self.assertGreater(m["az"], 0)

    def test_velocity_none_without_history(self):
        self.assertIsNone(ut.velocity(99, 0))

    def test_focal_length_from_hfov(self):
        self.assertAlmostEqual(ut.focal_px(1280), 640 / math.tan(math.radians(30)))

    def test_history_drops_inactive_ids(self):
        ut.update_motion([target(1, 1, (0, 0, 10, 10))], 1.0)
        ut.update_motion([target(2, 2, (0, 0, 10, 10))], 2.0)
        self.assertNotIn(1, ut.history)
        self.assertIn(2, ut.history)


class RecorderAndReaderTests(unittest.TestCase):
    def test_recorder_writes_video_and_csv(self):
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                rec = ut.Recorder((320, 240), 10.0)
                blank = np.zeros((240, 320, 3), np.uint8)
                tg = [{"raw": 1, "id": 1, "cls": "person", "conf": 0.9,
                       "box": [10, 10, 50, 50], "center": (30.0, 30.0)}]
                for _ in range(3):
                    rec.write(blank, tg, time.time(), 320, 240)
                rec.stop()
                rows = list(csv.reader(open(rec.csv_path, encoding="utf-8")))
                self.assertEqual(rows[0][0], "timestamp_utc")
                self.assertEqual(len(rows), 4)  # baslik + 3 kare
                self.assertGreater(os.path.getsize(rec.video_path), 0)
            finally:
                os.chdir(old)

    def test_reader_returns_newest_frame_and_reports_end(self):
        class FakeCap:
            def __init__(self):
                self.n = 0

            def read(self):
                self.n += 1
                if self.n > 5:
                    return False, None
                return True, np.full((2, 2, 3), self.n, np.uint8)

        r = ut.LatestFrameReader(FakeCap())
        time.sleep(0.2)
        f = r.read()
        self.assertIsNotNone(f)
        self.assertEqual(int(f[0, 0, 0]), 5)
        self.assertIsNone(r.read())
        self.assertFalse(r.alive())


if __name__ == "__main__":
    unittest.main()
