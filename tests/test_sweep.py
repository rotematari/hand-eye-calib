"""Sweep planning geometry: seed, joint-space targets, spread."""
import functools
import itertools
import math

import lbr_motion.checks as mc
import numpy as np
import pytest

from hand_eye_calib import geometry as g
from hand_eye_calib.board import BoardConfig, make_board
from hand_eye_calib.config import CalibConfig, SweepConfig
from hand_eye_calib.sweep import joint_targets, outside_table, pick_spread, require_poses, seed_cam_base

K = np.array([[1912.746, 0, 1175.594], [0, 1912.746, 603.166], [0, 0, 1]])
SIZE = (2208, 1242)
BOARD = BoardConfig()
CFG = SweepConfig()
MOTION = CalibConfig().motion
T_FB = g.from_rvec(CFG.nominal_T_flange_board[3:], CFG.nominal_T_flange_board[:3])
CHAIN = mc.load_chain()


def look_at(cam, target):
    """Optical frame (z forward, y down) at cam looking at target, in the base frame."""
    z = np.subtract(target, cam) / np.linalg.norm(np.subtract(target, cam))
    down = np.array([0.0, 0.0, -1.0])
    y = down - down @ z * z
    y /= np.linalg.norm(y)
    return g.make_T(np.column_stack([np.cross(y, z), y, z]), cam)


# The real layout (4 Nov): the camera behind the table's far edge, 0.57 m up, looking back at the robot; seeded
# from one live board view. Q_CENTRE presented the board to it (view2, 4 Nov).
T_BASE_CAM = g.from_rvec([-0.1117, 2.3754, -2.0148], [-0.565, 1.488, 0.567])
Q_CENTRE = np.radians([-56.4, -44.09, -4.46, 90.71, -66.47, 72.44, 42.99])


@functools.cache
def targets(T_base_cam_key=None, seed=0):
    T_base_cam = T_BASE_CAM if T_base_cam_key is None else np.array(T_base_cam_key)
    return joint_targets(Q_CENTRE, g.inv(T_base_cam), T_FB, BOARD, K, SIZE, CFG, MOTION, np.random.default_rng(seed))


def board_view(q, T_base_cam=T_BASE_CAM):
    """Corner pixels, distance and tilt of the board seen at q."""
    T_cb = g.inv(T_base_cam) @ mc.fk(CHAIN, q)[7] @ T_FB
    obj = make_board(BOARD).getChessboardCorners()
    p = obj @ T_cb[:3, :3].T + T_cb[:3, 3]
    uv = (p @ K.T)[:, :2] / (p @ K.T)[:, 2:3]
    c = T_cb[:3, :3] @ [BOARD.squares_x * BOARD.square_m / 2, BOARD.squares_y * BOARD.square_m / 2, 0] + T_cb[:3, 3]
    tilt = math.degrees(math.acos(T_cb[:3, 2] @ c / np.linalg.norm(c)))
    return uv, float(np.linalg.norm(c)), tilt


def test_seed_is_exact_without_noise():
    T_bf = g.from_rvec([0.1, -0.2, 0.3], [0.3, 0.1, 0.4])
    T_cb = g.inv(T_BASE_CAM) @ T_bf @ T_FB
    assert np.allclose(seed_cam_base(T_cb, T_bf, T_FB), g.inv(T_BASE_CAM), atol=1e-12)


def test_centre_presents_the_board():
    uv, dist, tilt = board_view(Q_CENTRE)
    assert (uv > 0).all() and (uv[:, 0] < SIZE[0]).all() and (uv[:, 1] < SIZE[1]).all()


def test_targets_visible_in_range_and_safe():
    qs = targets()
    assert len(qs) >= CFG.n_poses
    margin = math.radians(MOTION.margin_deg)
    lower = np.array([lim["lower"] for lim in mc.load_limits()]) + margin
    upper = np.array([lim["upper"] for lim in mc.load_limits()]) - margin
    m, w, h = CFG.image_margin_px, *SIZE
    for q in qs:
        uv, dist, tilt = board_view(q)
        assert (uv[:, 0] >= m).all() and (uv[:, 0] <= w - m).all() and (uv[:, 1] >= m).all() and (uv[:, 1] <= h - m).all()
        assert CFG.dist_min_m <= dist <= CFG.dist_max_m and tilt <= CFG.tilt_max_deg
        assert (q >= lower).all() and (q <= upper).all()
        body = mc.check_body(q[None], CHAIN, envelope=MOTION.envelope, table_clearance_min=MOTION.table_clearance,
                             self_clearance_min=MOTION.self_clearance, link_radius=MOTION.link_radius,
                             tool_radius=MOTION.tool_radius)
        assert body["ok"], body["problems"]


def test_targets_stay_over_the_table():
    """Decided 4 Nov: every part of the arm and tool stays above the table."""
    qs = targets()
    assert len(qs) >= CFG.n_poses
    assert outside_table(np.array(qs), CHAIN, MOTION).max() <= 0.0


def test_camera_off_the_table_side_leaves_no_targets():
    """A camera 1 m out past the table's +x edge: the board would face it only from beyond that edge."""
    off = look_at([1.0, 0.3, 0.6], [0.0, 0.0, 0.35])
    q = np.radians([88.8, 81.8, 86.0, 100.6, -35.0, -40.3, -69.0])  # presents the board to that camera
    assert outside_table(q[None], CHAIN, MOTION)[0] > 0.3
    assert joint_targets(q, g.inv(off), T_FB, BOARD, K, SIZE, CFG, MOTION, np.random.default_rng(0)) == []


def test_pick_spread_covers_rotations():
    qs = targets()
    Ts = [mc.fk(CHAIN, q)[7] for q in qs]
    picked = [Ts[i] for i in pick_spread(Ts, CFG.n_poses)]
    assert len(picked) == CFG.n_poses and len({id(T) for T in picked}) == CFG.n_poses
    widest = max(g.angle_deg(a[:3, :3].T @ b[:3, :3]) for a, b in itertools.combinations(picked, 2))
    assert widest >= 60.0, widest


def test_sweep_too_few_poses_stops():
    far = tuple(map(tuple, look_at([3.0, 0.0, 0.5], [0.0, 0.0, 0.35])))
    n = len(targets(far))
    assert n < CFG.min_poses
    with pytest.raises(RuntimeError, match="min_poses"):
        require_poses(n, CFG)
    require_poses(CFG.min_poses, CFG)
