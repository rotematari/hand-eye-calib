"""Board and tag detection on rendered images (no camera)."""
import math

import numpy as np
import pytest

from hand_eye_calib import geometry as g
from hand_eye_calib.board import BoardConfig, make_board
from hand_eye_calib.config import DriftConfig, SolveConfig
from hand_eye_calib.detect import detect_charuco, detect_tag, pose_from_corners, tag_pose
from render import project, render_board, render_tag

K = np.array([[1912.746, 0, 1175.594], [0, 1912.746, 603.166], [0, 0, 1]])  # ZED 2i S/N 36986215, HD2K
SIZE = (2208, 1242)
BOARD = BoardConfig()
SOLVE = SolveConfig()


def board_pose(dist, tilt_deg, offset=(0.0, 0.0)):
    """Board centre on the optical axis (plus offset) at dist, tilted about x and y by tilt_deg."""
    T = g.make_T(g.Rotation.from_euler("xy", [tilt_deg, -tilt_deg * 0.6], degrees=True).as_matrix(), np.zeros(3))
    c = np.array([BOARD.squares_x * BOARD.square_m / 2, BOARD.squares_y * BOARD.square_m / 2, 0.0])
    T[:3, 3] = np.array([offset[0], offset[1], dist]) - T[:3, :3] @ c
    return T


def pose_err(Ta, Tb):
    return float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])), g.angle_deg(Ta[:3, :3].T @ Tb[:3, :3])


def test_pose_recovered():
    T = board_pose(0.8, 30.0)
    v = detect_charuco([render_board(BOARD, K, T, SIZE)], BOARD, K, SOLVE)
    assert v is not None and len(v.ids) == BOARD.n_corners
    mm, deg = pose_err(v.T_cam_board, T)
    assert mm * 1000 <= 1.0 and deg <= 0.1, (mm, deg)


def test_averaging_reduces_noise():
    T = board_pose(0.8, 20.0)
    k, size = K.copy(), (640, 480)  # same focal length, a crop around the board: 6 renders stay fast
    k[:2, 2] = (320, 240)
    rng = np.random.default_rng(3)
    frames = [render_board(BOARD, k, T, size, noise=25.0, rng=rng) for _ in range(5)]
    clean = detect_charuco([render_board(BOARD, k, T, size)], BOARD, k, SOLVE)  # noise-free reference (no render bias)
    ref = dict(zip(clean.ids, clean.corners_px))
    single = detect_charuco(frames[:1], BOARD, k, SOLVE)
    avg = detect_charuco(frames, BOARD, k, SOLVE)
    e1 = np.mean([np.linalg.norm(p - ref[i]) for i, p in zip(single.ids, single.corners_px)])
    e5 = np.mean([np.linalg.norm(p - ref[i]) for i, p in zip(avg.ids, avg.corners_px)])
    assert e5 < 0.7 * e1, (e5, e1)  # 1/sqrt(5) = 0.45 for independent noise


def test_few_corners_rejected():
    T = board_pose(0.6, 0.0, offset=(0.33, 0.0))  # most of the board right of the image edge
    log = []
    assert detect_charuco([render_board(BOARD, K, T, SIZE)], BOARD, K, SOLVE, log=log.append) is None
    assert any("corners" in m for m in log), log


def test_flip_ambiguity_rejected():
    """Frontal and far: the two IPPE solutions fit equally well, so the pose is ambiguous."""
    T = board_pose(3.0, 0.0)
    obj = make_board(BOARD).getChessboardCorners()
    ids = np.arange(len(obj))
    px = project(K, T, obj) + np.random.default_rng(1).normal(0, 0.5, (len(obj), 2))
    log = []
    assert pose_from_corners(ids, px, BOARD, K, SOLVE, log=log.append) is None
    assert any("ambiguous" in m for m in log), log


def test_pose_from_corners_exact():
    T = board_pose(0.7, 25.0)
    obj = make_board(BOARD).getChessboardCorners()
    v = pose_from_corners(np.arange(len(obj)), project(K, T, obj), BOARD, K, SOLVE)
    mm, deg = pose_err(v.T_cam_board, T)
    assert mm < 1e-6 and deg < 1e-6 and v.rms_px < 1e-6


def test_tag_corners_and_pose():
    cfg = DriftConfig()
    T = g.make_T(g.Rotation.from_euler("x", 150, degrees=True).as_matrix(), np.array([0.05, 0.1, 1.0]))
    img = render_tag(cfg.dictionary, cfg.tag_id, cfg.tag_size_m, K, T, SIZE)
    corners = detect_tag([img] * 3, cfg)
    s = cfg.tag_size_m / 2
    truth = project(K, T, np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]]))
    assert np.abs(corners - truth).max() <= 0.3, corners - truth
    mm, _ = pose_err(tag_pose(corners, cfg, K), T)
    assert mm * 1000 <= 1.0


def test_tag_missing_in_one_frame_is_none():
    cfg = DriftConfig()
    T = g.make_T(np.diag([1.0, -1.0, -1.0]), np.array([0.0, 0.0, 1.0]))
    img = render_tag(cfg.dictionary, cfg.tag_id, cfg.tag_size_m, K, T, SIZE)
    blank = np.full_like(img, 110)
    assert detect_tag([img, blank], cfg) is None


def test_geometry_round_trips():
    rng = np.random.default_rng(0)
    for _ in range(5):
        T = g.make_T(g.Rotation.random(random_state=rng).as_matrix(), rng.normal(size=3))
        assert np.allclose(g.inv(T) @ T, np.eye(4))
        r, t = g.to_rvec(T)
        assert np.allclose(g.from_rvec(r, t), T)
    assert g.angle_deg(g.Rotation.from_euler("z", 30, degrees=True).as_matrix()) == pytest.approx(30.0)
    calib = type("C", (), dict(fx=1.0, fy=2.0, cx=3.0, cy=4.0))()
    assert np.array_equal(g.K_from(calib), np.array([[1.0, 0, 3.0], [0, 2.0, 4.0], [0, 0, 1]]))
