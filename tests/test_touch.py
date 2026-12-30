"""Touch test: fingertip targets above the drift tag's corners, and the confirm-before-move flow (fakes, no ROS)."""
from types import SimpleNamespace

import lbr_motion.checks as mc
import numpy as np
import pytest

from hand_eye_calib import geometry as g
from hand_eye_calib.config import CalibConfig
from hand_eye_calib.touch import HOVER_M, run_touch_test, touch_targets
from render import project, render_tag
from test_calibrate_offline import K, SIZE, look_at

CFG = CalibConfig(mock=True)
D = CFG.drift
S = D.tag_size_m / 2
TAG_OBJ = np.array([[-S, S, 0], [S, S, 0], [S, -S, 0], [-S, -S, 0]])  # detect_tag / tag_pose corner order
T_BASE_TAG = g.from_rvec([0.0, 0.0, np.radians(30)], [0.55, -0.25, 0.0])  # on the table, face up, turned 30 deg
T_BASE_CAM = look_at([1.2, 0.3, 0.9], [0.55, -0.25, 0.0])  # a camera that sees the table
CALIB = SimpleNamespace(T_base_cam=T_BASE_CAM, resolution="HD2K")


def corners_px(T_base_tag=T_BASE_TAG):
    return project(K, g.inv(T_BASE_CAM) @ T_base_tag, TAG_OBJ)


def test_touch_targets_geometry():
    Ts = touch_targets(corners_px(), CALIB, K, D)
    corners = TAG_OBJ[:3] @ T_BASE_TAG[:3, :3].T + T_BASE_TAG[:3, 3]
    assert len(Ts) == 3
    for T, p in zip(Ts, corners):
        R = T[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1.0)
        tip = T[:3, 3] + R[:, 2] * mc.TCP_FROM_EE
        assert np.allclose(tip, p + [0, 0, HOVER_M], atol=1e-6), (tip, p)
        assert np.allclose(R[:, 2], [0, 0, -1], atol=1e-6)  # gripper z antiparallel to the tag normal


def test_touch_targets_refuse_a_tag_not_on_the_table():
    on_wall = T_BASE_TAG @ g.from_rvec([np.radians(80), 0, 0], [0, 0, 0])
    with pytest.raises(ValueError, match="table"):
        touch_targets(corners_px(on_wall), CALIB, K, D)


class FakeMover:
    def __init__(self):
        self.q, self.executed = np.zeros(7), []

    def setup_scene(self):
        pass

    def current_q(self):
        return self.q.copy()

    def ik(self, T, seed_q, timeout_s=0.5):
        return np.full(7, float(len(self.executed)) + 0.1)

    def plan(self, goal_q, start_q=None):
        return SimpleNamespace(Q=np.stack([self.q, goal_q]))

    def display(self, approved):
        pass

    def execute(self, a):
        self.q = a.Q[-1]
        self.executed.append(self.q)


class TagCamera:
    K, size_wh = K, SIZE

    def grab(self, n):
        return [render_tag(D.dictionary, D.tag_id, D.tag_size_m, K, g.inv(T_BASE_CAM) @ T_BASE_TAG, SIZE)] * n


def test_touch_test_visits_three_corners():
    mover, waits, logs = FakeMover(), [], []
    run_touch_test(CFG, mover, TagCamera(), CALIB, lambda p: True, waits.append, log=logs.append)
    assert len(mover.executed) == 3 and len(waits) == 3
    assert sum("predicted corner" in line for line in logs) == 3, logs


def test_touch_test_declined_moves_nothing():
    mover = FakeMover()
    with pytest.raises(RuntimeError, match="declined"):
        run_touch_test(CFG, mover, TagCamera(), CALIB, lambda p: False, lambda p: None, log=lambda *a: None)
    assert mover.executed == []


def test_touch_test_refuses_another_resolution():
    with pytest.raises(RuntimeError, match="resolution"):
        run_touch_test(CFG, FakeMover(), TagCamera(), SimpleNamespace(T_base_cam=T_BASE_CAM, resolution="HD720"),
                       lambda p: True, lambda p: None, log=lambda *a: None)


def _ik(T, chain, seeds):
    from scipy.optimize import least_squares

    def residual(q):
        F = mc.fk(chain, q)[7]
        return np.concatenate([F[:3, 3] - T[:3, 3], 0.2 * (F[:3, :3] - T[:3, :3]).ravel()])

    lims = mc.load_limits()
    lo, hi = [l["lower"] for l in lims], [l["upper"] for l in lims]
    for seed in seeds:
        r = least_squares(residual, seed, bounds=(lo, hi))
        if np.abs(r.fun).max() < 1e-6:
            return r.x
    raise AssertionError("no IK for the hover pose")


def test_hover_passes_the_planner_body_checks():
    """The hover must clear the table by the planner's margin, with plan validation's step inflation."""
    chain, m = mc.load_chain(), CalibConfig().motion
    T_base_tag = g.make_T(np.eye(3), [-0.35, 0.35, 0.0])  # glued on the modelled tabletop (z = 0)
    T_base_cam = look_at([0.4, 0.6, 1.0], [-0.35, 0.35, 0.0])
    px = project(K, g.inv(T_base_cam) @ T_base_tag, TAG_OBJ)
    seeds = [np.radians(s) for s in ([110, 40, 0, -80, 0, 60, 0], [120, 50, 0, -70, 0, 60, 0], [100, 30, 0, -90, 0, 60, 30])]
    for T in touch_targets(px, SimpleNamespace(T_base_cam=T_base_cam), K, D):
        q = _ik(T, chain, seeds)
        body = mc.check_body(q[None], chain, envelope=m.envelope, base_height=m.base_height,
                             table_clearance_min=m.table_clearance, self_clearance_min=m.self_clearance,
                             link_radius=m.link_radius, tool_radius=m.tool_radius, joint_step_bound=mc.MAX_JOINT_STEP)
        assert body["ok"], body["problems"]
