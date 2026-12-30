"""Live ZED view with the ChArUco board (green) and the drift tag (magenta) drawn. c: capture a board view (joints
from /lbr/joint_states + 5 frames; refused if the arm moves), saved as OUT/viewN.npz. q: quit.
Run from hand-eye-calib/hand-eye-calib (in the lab folder) with the live env sourced: live_view.py [OUT] (default runs/views-<date>)."""
import glob
import os
import sys
import threading
import time

import cv2
import draccus
import numpy as np
import rclpy
from sensor_msgs.msg import JointState

from hand_eye_calib.config import CalibConfig
from hand_eye_calib.detect import detect_charuco, detect_tag
from hand_eye_calib.ros_io import Camera

OUT = sys.argv[1] if len(sys.argv) > 1 else time.strftime("runs/views-%Y-%m-%d")
NAMES = [f"lbr_A{i}" for i in range(1, 8)]
WIN = "ZED live (c: capture, q: quit)"
latest = {}

os.makedirs(OUT, exist_ok=True)
rclpy.init()
node = rclpy.create_node("live_view")
node.create_subscription(JointState, "/lbr/joint_states",
                         lambda m: latest.update(q=np.array([dict(zip(m.name, m.position))[n] for n in NAMES])), 10)
threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

cfg = draccus.parse(CalibConfig, config_path="configs/real.yaml", args=[])
cam = Camera(cfg.camera)
K = cam.K
quiet = lambda *a: None  # noqa: E731
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN, 1104, 621)
msg = "c: capture this pose   q: quit"
try:
    while True:
        try:
            rgb = cam._cam.latest(timeout=5.0).left
        except TimeoutError:
            continue
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        res = detect_charuco([rgb], cfg.board, K, cfg.solve, log=quiet)
        if res is None:
            line = "board NOT detected"
        else:
            for p in np.asarray(res.corners_px).reshape(-1, 2):
                cv2.circle(img, (int(p[0]), int(p[1])), 8, (0, 255, 0), 3)
            line = f"board: {len(res.ids)} corners, {np.linalg.norm(res.T_cam_board[:3, 3]):.2f} m, PnP {res.rms_px:.2f} px"
        tag = detect_tag([rgb], cfg.drift)
        if tag is None:
            tline = "drift tag NOT detected"
        else:
            cv2.polylines(img, [tag.astype(np.int32)], True, (255, 0, 255), 4)
            side = np.linalg.norm(np.roll(tag, -1, axis=0) - tag, axis=1)
            tline = f"drift tag: centre {np.round(tag.mean(0)).astype(int).tolist()} px, sides {side.min():.0f}-{side.max():.0f} px"
        for i, s in enumerate((line, tline, msg)):
            cv2.putText(img, s, (30, 70 + 70 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 10)
            cv2.putText(img, s, (30, 70 + 70 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 255), 3)
        cv2.imshow(WIN, img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            q0 = latest.get("q")
            frames = [cam._cam.latest(timeout=5.0).left for _ in range(6)][1:]
            q1 = latest.get("q")
            view = detect_charuco(frames, cfg.board, K, cfg.solve, log=quiet)
            if q0 is None or q1 is None:
                msg = "NOT saved: no joint states (is the live driver running?)"
            elif np.abs(q1 - q0).max() > 1e-4:
                msg = "NOT saved: the arm moved during the capture"
            elif view is None:
                msg = "NOT saved: board not detected in every frame"
            else:
                n = len(glob.glob(os.path.join(OUT, "view*.npz"))) + 1
                path = os.path.join(OUT, f"view{n}.npz")
                while os.path.exists(path):
                    n += 1
                    path = os.path.join(OUT, f"view{n}.npz")
                np.savez(path, q=q0, T_cam_board=view.T_cam_board, rms_px=view.rms_px, n_corners=len(view.ids), K=K)
                msg = f"saved {os.path.basename(path)}: {len(view.ids)} corners, {view.rms_px:.2f} px"
            print(msg, "q_deg", None if q0 is None else np.round(np.degrees(q0), 2).tolist(), flush=True)
finally:
    cam.close()
    cv2.destroyAllWindows()
    rclpy.shutdown()
