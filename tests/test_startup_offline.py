"""startup: reuse the saved calibration when the drift tag has not moved, otherwise recalibrate (fakes, no ROS)."""
import dataclasses

import numpy as np
import pytest

from hand_eye_calib import geometry as g
from hand_eye_calib import load
from hand_eye_calib.calibrate import check_resolution, startup
from hand_eye_calib.config import CalibConfig
from hand_eye_calib.detect import detect_tag
from hand_eye_calib.store import save_run
from render import render_board, render_tag
from test_calibrate_offline import K, SIZE, look_at
from test_store import INTRINSICS, solved  # noqa: F401 (fixture)

CFG = CalibConfig()
D = CFG.drift
T_BASE_TAG = g.make_T(np.eye(3), [0.55, -0.25, 0.0])  # on the table, face up
T_BASE_CAM = look_at([1.2, 0.3, 0.9], [0.55, -0.25, 0.0])  # a camera that sees the table


class TagCamera:
    serial = 36986215

    def __init__(self, T_base_cam=T_BASE_CAM):
        self.T_base_cam, self.closed = T_base_cam, False

    def grab(self, n):
        return [render_tag(D.dictionary, D.tag_id, D.tag_size_m, K, g.inv(self.T_base_cam) @ T_BASE_TAG, SIZE)] * n

    def close(self):
        self.closed = True


def saved_run(tmp_path, solved, corners):  # noqa: F811
    sol, s = solved
    meta = {"serial": TagCamera.serial, "resolution": "HD2K", "intrinsics": INTRINSICS, "tag_corners_px": corners}
    return save_run(tmp_path / "runs", sol, meta, s, [np.full((24, 32, 3), 80, np.uint8)] * 2,
                    CalibConfig(runs_dir=tmp_path / "runs"))


def start(tmp_path, open_camera):
    calls, published, logs = [], [], []
    out = startup(dataclasses.replace(CFG, runs_dir=tmp_path / "runs"), open_camera,
                  lambda camera: calls.append(camera) or "new run", published.append, log=logs.append)
    return out, calls, published, logs


def test_startup_reuses_and_publishes(tmp_path, solved):  # noqa: F811
    cam = TagCamera()
    run = saved_run(tmp_path, solved, detect_tag(cam.grab(3), D))
    out, calls, published, logs = start(tmp_path, lambda: cam)
    assert out == run.resolve() and calls == []
    assert len(published) == 1 and np.array_equal(published[0], load(tmp_path / "runs").T_base_cam)
    assert any("reuse" in line and "camera still" in line for line in logs), logs
    assert cam.closed


def test_startup_calibrates_on_drift(tmp_path, solved):  # noqa: F811
    saved_run(tmp_path, solved, detect_tag(TagCamera().grab(3), D))
    nudged = TagCamera(T_BASE_CAM @ g.from_rvec([0.0, 0.003, 0.0], [0.002, 0.0, 0.0]))  # 2 mm, 0.17 deg
    out, calls, published, logs = start(tmp_path, lambda: nudged)
    assert out == "new run" and calls == [nudged] and published == []
    assert any("recalibrate" in line and "camera moved" in line for line in logs), logs
    assert nudged.closed


def test_startup_without_saved_calibration_calibrates(tmp_path):
    out, calls, _, logs = start(tmp_path, TagCamera)
    assert out == "new run" and len(calls) == 1
    assert any("no saved calibration" in line for line in logs), logs


def test_startup_camera_failure_moves_nothing(tmp_path):
    def broken():
        raise RuntimeError("ZED 36986215 not found")

    with pytest.raises(RuntimeError, match="camera did not open.*nothing moved"):
        start(tmp_path, broken)


# check-resolution: the same still board seen at two resolutions, each with its own rectified intrinsics
K2K = np.array([[1912.746, 0, 1175.594], [0, 1912.746, 603.166], [0, 0, 1]])
K720 = np.array([[1108.8, 0, 640.0], [0, 1108.8, 360.0], [0, 0, 1]])
T_CB = g.from_rvec([0.15, -0.1, 0.05], [-0.06, -0.06, 0.4])  # board 0.4 m ahead, tilted ~10 deg


class BoardCamera:
    def __init__(self, K, size_wh, T_cam_board=T_CB):
        self.K, self.size_wh, self.T, self.closed = K, size_wh, T_cam_board, False

    def grab(self, n):
        return [render_board(CFG.board, self.K, self.T, self.size_wh)] * n

    def close(self):
        self.closed = True


def test_check_resolution_agrees():
    cams = {"HD2K": BoardCamera(K2K, (2208, 1242)), "HD720": BoardCamera(K720, (1280, 720))}
    logs = []
    mm, deg = check_resolution(CFG, cams.__getitem__, log=logs.append)
    assert mm <= 1.0 and deg <= 0.1, (mm, deg)
    assert all(c.closed for c in cams.values())
    assert any("PASS" in line for line in logs), logs


def test_check_resolution_board_not_seen():
    blank = BoardCamera(K2K, (2208, 1242), g.make_T(np.eye(3), [3.0, 0, 0.5]))  # out of view
    with pytest.raises(RuntimeError, match="board not seen at HD2K"):
        check_resolution(CFG, lambda res: blank, log=lambda *a: None)
